#include "tb_sweep_setup.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <utility>

#include "slider.hpp"
#include "tb_index.hpp"
#include "tb_material.hpp"
#include "tb_solve.hpp"

namespace tb {

// Comb-keyed capture-exit sub-table, built FAST: solve the sub-material with the
// dense materialized solver (solve_sweep — its forward graph is affordable at
// <=4 men, ~seconds) then remap the dense DTM onto comb keys.
//
// WHY not solve_sweep_comb here: that memoryless comb solver regenerates every
// move each pass (the GPU-shape CPU baseline), so it is ~100x slower — ~10 min
// per 4-man sub. This is the fallback for a sub-table that is not on disk, so the
// GPU waits while it runs. Since the sweep only READS these sub-tables as fixed capture boundaries, any solver
// that yields the correct comb-keyed DTM is interchangeable — pick the fast one.
//
// WHY it is bit-identical to solve_sweep_comb: comb-sweep value == dense-sweep
// value for every legal position is already gated exhaustively
// (test_tb_comb_solve). DTM is position-intrinsic, so keying the dense result by
// comb index reproduces solve_sweep_comb exactly. A sub of an <=5-man material is
// <=4-man, so the dense Index (which requires <=4 men) always applies. Illegal
// comb indices stay pinned 0 and are never probed (a legal capture lands on a
// legal position, which encodes to a legal comb index).
std::vector<int16_t> solve_sub_comb(const std::vector<Piece>& rem) {
    Index dense(rem);
    Table dt = solve_sweep(dense);   // dense-keyed DTM (material-DAG handled)

    CombIndex comb(rem);
    std::vector<int16_t> value(comb.size(), 0);
    int   sq[CombIndex::kMaxMen];
    Color stm;
    for (std::size_t i = 0; i < comb.size(); ++i) {
        comb.decode(i, sq, &stm);
        if (!Index::legal(rem, sq, stm)) continue;  // illegal comb index -> stays 0
        value[i] = dt.value[dense.encode_squares(sq, stm)];
    }
    return value;
}

std::optional<SweepSetup> build_sweep_setup(const CombIndex& idx, const TableLoader& load) {
    const std::vector<Piece>& extras = idx.extras();

    SweepSetup s;
    s.N = idx.size();
    idx.fill_device(s.kt, s.mat);

    // One sub-table per group: the material with one of that group's pieces gone.
    s.subs.resize(static_cast<std::size_t>(s.mat.num_groups));
    for (int g = 0; g < s.mat.num_groups; ++g) {
        const Color     gc = static_cast<Color>(s.mat.groups[g].color);
        const PieceType gt = static_cast<PieceType>(s.mat.groups[g].type);

        std::vector<Piece> rem;
        bool removed = false;
        for (const Piece& p : extras) {
            if (!removed && p.color == gc && p.type == gt) { removed = true; continue; }
            rem.push_back(p);
        }

        SweepSetup::HostSub& sub = s.subs[static_cast<std::size_t>(g)];
        if (rem.empty()) {
            sub.draw = 1;  // capture reaches bare KK
            continue;
        }
        if (!load) sub.value = solve_sub_comb(rem);
        else if (!load(rem, sub.value)) return std::nullopt;

        const CombIndex sub_idx(rem);
        if (sub.value.size() != sub_idx.size()) {
            std::fprintf(stderr, "%s: table has %zu entries, expected %zu\n",
                         material_name_canonical(rem).c_str(), sub.value.size(), sub_idx.size());
            return std::nullopt;
        }
        DeviceKingTable unused;  // the king table is the same for every material
        sub_idx.fill_device(unused, sub.mat);
    }
    return s;
}

std::vector<uint8_t> classify_on_host(const SweepSetup& s) {
    slider::init();
    slider::DeviceSliders sliders;
    slider::get_device_sliders(sliders);
    std::vector<uint8_t> state(s.N);

    constexpr std::size_t kChunk = 1u << 15;
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = std::clamp(std::thread::hardware_concurrency(), 1u, 8u); t > 0; --t)
        pool.emplace_back([&] {
            for (std::size_t b; (b = next.fetch_add(kChunk)) < s.N;)
                for (std::size_t i = b; i < std::min(b + kChunk, s.N); ++i)
                    state[i] = sweep_classify(i, s.kt, s.mat, sliders);
        });
    for (std::thread& t : pool) t.join();
    return state;
}

std::vector<int16_t> sweep_host_reference(const CombIndex& idx, int* passes_out) {
    slider::init();
    slider::DeviceSliders sliders;
    slider::get_device_sliders(sliders);

    const SweepSetup s = *build_sweep_setup(idx);
    const std::vector<uint8_t> state = classify_on_host(s);
    std::vector<DeviceSub> subs(static_cast<std::size_t>(s.mat.num_groups));
    s.device_subs(subs.data());

    // Jacobi ping-pong to a fixpoint — the exact shape the GPU driver runs.
    std::vector<int16_t> v_old(s.N);
    for (std::size_t i = 0; i < s.N; ++i) v_old[i] = sweep_start_value(state[i]);
    std::vector<int16_t> v_new = v_old;
    bool changed = true;
    int  passes  = 0;
    while (changed) {
        changed = false;
        for (std::size_t i = 0; i < s.N; ++i) {
            if (state[i] == SW_SOLVE) {
                const int16_t nv =
                    sweep_update(i, v_old.data(), s.kt, s.mat, sliders, subs.data());
                v_new[i] = nv;
                if (nv != v_old[i]) changed = true;
            } else {
                v_new[i] = v_old[i];
            }
        }
        std::swap(v_old, v_new);
        if (++passes > MATE) break;  // safety; converges long before this
    }
    if (passes_out) *passes_out = passes;
    return v_old;
}

}  // namespace tb
