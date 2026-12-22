// Solve an endgame with pawns on the GPU (KPK ... KRPKR).
//
//   cuda_pawn_sweep <material> [samples]
//
// The kernels and the slice-by-slice method are in tb_pawn_sweep_device.hpp. This
// file uploads the child tables, runs the slices in order and checks the result:
//   * up to 4 men: bit-exact against the CPU solver (MaterialTables), unless
//     CHESS_TB_VERIFY=0. For KPKP that check keeps the GPU idle for 2 minutes.
//   * always: writes <MATERIAL>_dump.csv for python/verify_tablebase.py --csv
//     (Lichess).
//
// Child tables are read from CHESS_TB_DIR, and a missing one is an error (KRPKR
// needs 11; cloud/slurm/tb_graph.py lists them). Without CHESS_TB_DIR, children of
// up to 4 men are solved on the CPU first, which is enough for 4-man materials.
// CHESS_TB_OUT saves the solved table.
//
// Built only where a CUDA compiler exists.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "position.hpp"
#include "slider.hpp"
#include "tb_disk.hpp"
#include "tb_material.hpp"
#include "tb_pawn_sweep_setup.hpp"
#include "tb_solve.hpp"
#include "types.hpp"

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",               \
                         cudaGetErrorName(err_), __FILE__, __LINE__,           \
                         cudaGetErrorString(err_));                            \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

__global__ void k_boundary(uint64_t slice, tb::DevicePawnSweep P, int16_t* v, int16_t* outside) {
    const uint64_t k = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < P.slice_size) tb::pawn_boundary(slice, k, P, v + k, outside + k);
}

__global__ void k_iterate(uint64_t slice, tb::DevicePawnSweep P, const int16_t* __restrict__ v_old,
                          int16_t* __restrict__ v_new, const int16_t* __restrict__ outside,
                          int* changed) {
    const uint64_t k = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= P.slice_size) return;
    v_new[k] = tb::pawn_iterate(slice, k, P, v_old, outside);
    if (v_new[k] != v_old[k]) atomicOr(changed, 1);
}

static std::vector<void*> g_frees;
static size_t             g_bytes = 0;

template <class T>
static T* device_alloc(size_t count) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, count * sizeof(T)));
    g_frees.push_back(d);
    g_bytes += count * sizeof(T);
    return d;
}

template <class T>
static T* upload(const T* host, size_t count) {
    T* d = device_alloc<T>(count);
    CUDA_CHECK(cudaMemcpy(d, host, count * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static tb::DevicePawnTable upload_pawn_table(const tb::DevicePawnTable& h, const tb::PawnIndex& idx) {
    const size_t slices = idx.num_slices(), raw = idx.num_raw_pawns();
    return {upload(h.king_id, 4096),    upload(h.king_pair, tb::kLegalKingPairs),
            upload(h.pawn_id, raw),     upload(h.pawn_fold, raw),
            upload(h.pawn_squares, slices), upload(h.pawn_self, slices)};
}

int main(int argc, char** argv) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { std::fprintf(stderr, "No CUDA device.\n"); return 2; }
    slider::init();

    const int samples = argc > 2 ? std::max(1, std::atoi(argv[2])) : 40;
    std::vector<tb::Piece> extras;
    std::string name;
    if (!tb::parse_material(argc > 1 ? argv[1] : "KPK", extras, name, /*max_extras=*/3, /*allow_pawns=*/true) ||
        !tb::has_pawns(extras)) {
        std::fprintf(stderr, "usage: cuda_pawn_sweep <material with a pawn> [samples]   e.g. KPK, KRPKR\n");
        return 2;
    }

    // --- Host setup ---------------------------------------------------------
    const auto h0 = std::chrono::steady_clock::now();
    const char* dir = std::getenv("CHESS_TB_DIR");
    tb::MaterialTables cpu;
    const auto setup = tb::build_pawn_sweep(extras, tb::default_child_loader(cpu, dir ? dir : ""));
    if (!setup) return 2;
    const tb::PawnIndex& idx = setup->index;
    const size_t N = idx.size(), S = idx.slice_size();
    std::printf("%s: %zu indices, %zu slices of %zu, %zu child tables  (host setup %.1f s)\n", name.c_str(), N,
                idx.num_slices(), S, setup->children.size(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count());

    // --- Upload: start from the host view, replace every pointer -------------
    std::vector<tb::DeviceChildTable> views;
    tb::DevicePawnSweep P = setup->view(nullptr, views);
    for (size_t i = 0; i < views.size(); ++i) {
        const tb::PawnSweepSetup::Child& c = setup->children[i];
        if (views[i].kind == tb::CHILD_DRAW) continue;
        views[i].value = upload(c.value.data(), c.value.size());
        if (c.pawn) views[i].pawn_table = upload_pawn_table(views[i].pawn_table, *c.pawn);
    }
    P.children = upload(views.data(), views.size());
    P.table    = upload_pawn_table(P.table, idx);
    P.kings.id         = upload(P.kings.id, 4096);
    P.kings.transform  = upload(P.kings.transform, 4096);
    P.kings.canon_pair = upload(P.kings.canon_pair, static_cast<size_t>(P.kings.num_canonical));
    P.sliders.rook         = upload(P.sliders.rook, 64);
    P.sliders.bishop       = upload(P.sliders.bishop, 64);
    P.sliders.rook_table   = upload(P.sliders.rook_table, static_cast<size_t>(P.sliders.rook_table_size));
    P.sliders.bishop_table = upload(P.sliders.bishop_table, static_cast<size_t>(P.sliders.bishop_table_size));

    int16_t* d_value   = device_alloc<int16_t>(N);
    int16_t* v_old     = device_alloc<int16_t>(S);
    int16_t* v_new     = device_alloc<int16_t>(S);
    int16_t* d_outside = device_alloc<int16_t>(S);
    int*     d_changed = device_alloc<int>(1);
    CUDA_CHECK(cudaMemset(d_value, 0, N * sizeof(int16_t)));
    P.value = d_value;

    // --- Solve ----------------------------------------------------------------
    // Block 128 matches cuda_sweep_check: a starting value, to be tuned on the card.
    const unsigned block = 128;
    const unsigned grid  = static_cast<unsigned>((S + block - 1) / block);
    std::vector<int16_t> got(N), outside(S);
    uint64_t wins = 0, losses = 0, draws = 0, first_legal = N, deep_win = N, deep_loss = N;
    int      max_win = -1, max_loss = -1;
    long     passes = 0;
    double   boundary_s = 0, iterate_s = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    for (const size_t slice : setup->order) {
        const auto t0 = now();
        k_boundary<<<grid, block>>>(slice, P, v_old, d_outside);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto t1 = now();
        for (int slice_passes = 0;;) {
            CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(int)));
            k_iterate<<<grid, block>>>(slice, P, v_old, v_new, d_outside, d_changed);
            CUDA_CHECK(cudaGetLastError());
            int changed = 0;
            CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
            std::swap(v_old, v_new);
            ++passes;
            if (!changed) break;
            if (++slice_passes > tb::MATE) { std::fprintf(stderr, "did not converge\n"); return 2; }
        }
        // The finished slice joins the full table, where later slices read it.
        CUDA_CHECK(cudaMemcpy(d_value + slice * S, v_old, S * sizeof(int16_t), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto t2 = now();
        boundary_s += sec(t0, t1);
        iterate_s  += sec(t1, t2);

        // Statistics on the host (not timed). `outside` says which positions are legal.
        int16_t* v = got.data() + slice * S;
        CUDA_CHECK(cudaMemcpy(v, v_old, S * sizeof(int16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(outside.data(), d_outside, S * sizeof(int16_t), cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < S; ++k) {
            if (outside[k] == tb::kOutIllegal) continue;
            const uint64_t i = slice * S + k;
            first_legal = std::min(first_legal, i);
            if (v[k] > 0)      { ++wins;   if (tb::win_dtm(v[k]) > max_win)   { max_win  = tb::win_dtm(v[k]);  deep_win  = i; } }
            else if (v[k] < 0) { ++losses; if (tb::loss_dtm(v[k]) > max_loss) { max_loss = tb::loss_dtm(v[k]); deep_loss = i; } }
            else               { ++draws; }
        }
    }
    for (void* p : g_frees) cudaFree(p);

    std::printf("Solved in %.2f s: boundary %.2f s, %ld passes %.2f s\n", boundary_s + iterate_s, boundary_s,
                passes, iterate_s);
    std::printf("  iterate throughput: %.1f Mpos/s   GPU memory: %.2f GB\n",
                static_cast<double>(S) * static_cast<double>(passes) / iterate_s / 1e6,
                static_cast<double>(g_bytes) / 1e9);
    std::printf("  W=%llu L=%llu D=%llu (legal positions)   deepest win %d plies = mate-in-%d\n",
                (unsigned long long)wins, (unsigned long long)losses, (unsigned long long)draws, max_win,
                (max_win + 1) / 2);

    // --- Check ------------------------------------------------------------------
    const char* verify = std::getenv("CHESS_TB_VERIFY");
    if (idx.men() <= 4 && !(verify && std::string(verify) == "0")) {
        const std::vector<int16_t>& want = cpu.pawn_table(extras).table.value;
        size_t bad = 0;
        for (size_t i = 0; i < N; ++i) bad += got[i] != want[i];
        if (bad) { std::printf("FAIL: %zu / %zu differ from the CPU solver\n", bad, N); return 1; }
        std::printf("PASS: identical to the CPU solver on all %zu indices\n", N);
    }
    if (first_legal < N) {
        const std::string csv_path = name + "_dump.csv";
        std::ofstream csv(csv_path);
        auto emit = [&](uint64_t i) {
            Position pos;
            while (!tb::live_position(idx, i, pos)) i = (i + 1) % N;
            const int16_t v = got[i];
            csv << to_fen(pos) << ',' << (v > 0 ? "win" : v < 0 ? "loss" : "draw") << ','
                << (v > 0 ? tb::win_dtm(v) : v < 0 ? -tb::loss_dtm(v) : 0) << '\n';
        };
        for (int k = 0; k < samples; ++k)
            emit(static_cast<uint64_t>(k) * N / static_cast<uint64_t>(samples) + static_cast<uint64_t>(k & 1));
        if (deep_win < N)  emit(deep_win);
        if (deep_loss < N) emit(deep_loss);
        std::printf("  verify: python python/verify_tablebase.py --csv %s\n", csv_path.c_str());
    }

    if (const char* out = std::getenv("CHESS_TB_OUT"); out && *out) {
        if (!tb::write_table(out, idx, got)) return 1;
        std::printf("  saved %s to %s\n", name.c_str(), out);
    }
    return 0;
}
