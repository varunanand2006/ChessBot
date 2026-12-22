// Phase 3 gate (host half) — the DEVICE-shaped retrograde sweep
// (tb_sweep_device.hpp + tb_sweep_setup.hpp) converges to the SAME table as the
// authoritative solve_sweep_comb.
//
// sweep_on_host runs the device update (CH_HD) Jacobi-style on the HOST to
// a fixpoint. Its value[] must equal solve_sweep_comb's value[] at EVERY index —
// a full local Phase 3 gate with no GPU. The device half (cuda/sweep_check.cu)
// then runs the same update in a kernel and diffs against solve_sweep_comb.
//
// This is a real cross-check, not a tautology: the reference sweep uses a
// different algorithm shape than the oracle — Jacobi ping-pong vs in-place
// Gauss-Seidel, the device movegen/make-unmake, and CombIndex-layout capture
// sub-tables vs the oracle's dense Index sub-tables. Agreement on the fixpoint is
// strong evidence the port is correct.
//
// `dup` checks identical pieces (KRRK, KBBK) with a single pass: load the dense
// solver's table and require sweep_update to reproduce EVERY value. That is as
// strong as re-solving, because the DTM table is the update's only fixpoint: a
// won/lost value must be backed by a child exactly one ply nearer mate, so a
// wrong value cannot support itself around a cycle.
//
// Classification (sweep_classify) is also compared directly with the host's own
// legality test and move generator, which share no code with it.
//
// KRK/KQK run by default (3-man, seconds). KQKR (4-man) is `slow`/manual: the
// host Jacobi sweep over 3.49M positions is minutes — that slowness is exactly
// why the real KQKR run happens on the GPU (cuda/sweep_check.cu).

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "movegen.hpp"
#include "slider.hpp"
#include "slider_device.hpp"
#include "tb_index.hpp"
#include "tb_comb_index.hpp"
#include "tb_solve.hpp"
#include "tb_sweep_setup.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* m) { std::printf("[FAIL] %s\n", m); ++g_failures; }

void gate(std::vector<tb::Piece> extras, const char* name) {
    tb::CombIndex idx(extras);

    // Oracle.
    tb::Table oracle = tb::solve_sweep_comb(idx);

    // Device-shaped sweep on the host.
    int passes = 0;
    std::vector<int16_t> got = tb::sweep_on_host(*tb::build_sweep_setup(idx), default_threads(), &passes);

    if (got.size() != oracle.value.size()) { fail("size mismatch"); return; }

    std::size_t diffs = 0, first = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
        if (got[i] != oracle.value[i]) { if (!diffs) first = i; ++diffs; }

    if (diffs) {
        std::printf("  %s: %zu / %zu values differ (first at index %zu: got=%d oracle=%d)\n",
                    name, diffs, got.size(), first, got[first], oracle.value[first]);
        fail("device-shaped sweep != solve_sweep_comb");
        return;
    }
    std::printf("[ OK ] %-7s  size=%zu  passes(jacobi)=%d  == solve_sweep_comb\n",
                name, got.size(), passes);
}

// sweep_classify against Index::legal + movegen, at every `step`-th index.
void gate_classify(std::vector<tb::Piece> extras, const char* name, std::size_t step) {
    const tb::CombIndex idx(extras);
    slider::DeviceSliders sliders;
    slider::get_device_sliders(sliders);
    tb::DeviceKingTable kt;
    tb::DeviceMaterial  mat;
    idx.fill_device(kt, mat);

    std::size_t seen[4] = {}, diffs = 0;
    int sq[tb::CombIndex::kMaxMen];
    Color stm;
    for (std::size_t i = 0; i < idx.size(); i += step) {
        idx.decode(i, sq, &stm);
        uint8_t want = tb::SW_ILLEGAL;
        if (tb::Index::legal(extras, sq, stm)) {
            Position pos = idx.make_position(sq, stm, /*with_zobrist=*/false);
            MoveList ml;
            movegen::generate_legal(pos, ml);
            want = ml.size() ? tb::SW_SOLVE : movegen::in_check(pos) ? tb::SW_MATE : tb::SW_STALE;
        }
        ++seen[want];
        diffs += tb::sweep_classify(i, kt, mat, sliders) != want;
    }
    if (diffs) { std::printf("  %s: %zu positions classified wrongly\n", name, diffs); fail("classification"); return; }
    std::printf("[ OK ] %-7s  classified: illegal=%zu live=%zu mate=%zu stalemate=%zu\n", name,
                seen[tb::SW_ILLEGAL], seen[tb::SW_SOLVE], seen[tb::SW_MATE], seen[tb::SW_STALE]);
}

// One-pass fixpoint check of the device update against the dense solver.
void gate_fixpoint(std::vector<tb::Piece> extras, const char* name) {
    tb::CombIndex idx(extras);
    tb::Index     dense(extras);
    const tb::Table dt = tb::solve_sweep(dense);

    slider::DeviceSliders sliders;
    slider::get_device_sliders(sliders);
    const tb::SweepSetup s = *tb::build_sweep_setup(idx);
    const std::vector<uint8_t> state = tb::classify_on_host(s);
    std::vector<tb::DeviceSub> subs(static_cast<std::size_t>(s.mat.num_groups));
    s.device_subs(subs.data());

    std::vector<int16_t> v(s.N);
    for (std::size_t i = 0; i < s.N; ++i)
        v[i] = state[i] != tb::SW_SOLVE ? tb::sweep_start_value(state[i]) : dt.value[dense.encode(idx.decode_pos(i))];

    std::size_t live = 0, diffs = 0;
    for (std::size_t i = 0; i < s.N; ++i) {
        if (state[i] != tb::SW_SOLVE) continue;
        ++live;
        if (tb::sweep_update(i, v.data(), s.kt, s.mat, sliders, subs.data()) != v[i]) ++diffs;
    }
    if (diffs) {
        std::printf("  %s: %zu / %zu values not reproduced\n", name, diffs, live);
        fail("dense table is not a fixpoint of the device update");
        return;
    }
    std::printf("[ OK ] %-7s  live=%zu  dense table is a fixpoint of the device update\n", name, live);
}

}  // namespace

int main(int argc, char** argv) {
    slider::init();  // solve_sweep_comb -> Index::legal -> slider attacks need it
    const bool slow = (argc > 1 && std::string(argv[1]) == "slow");

    using PT = PieceType;
    const Color W = Color::White, B = Color::Black;

    gate({{W, PT::Rook}},  "KRK");   // mate-in-16 theory
    gate({{W, PT::Queen}}, "KQK");   // mate-in-10 theory

    gate_classify({{W, PT::Queen}, {B, PT::Rook}},                    "KQKR",  1);
    gate_classify({{W, PT::Knight}, {W, PT::Knight}},                 "KNNK",  1);
    gate_classify({{W, PT::Queen}, {W, PT::Rook}, {B, PT::Rook}},     "KQRKR", 499);
    gate_classify({{W, PT::Bishop}, {W, PT::Bishop}, {B, PT::Knight}}, "KBBKN", 499);

    if (slow) {
        // 4-man: minutes on the host (the reason the real run is on the GPU).
        gate({{W, PT::Queen}, {B, PT::Rook}}, "KQKR");  // mate-in-35
    }

    if (argc > 1 && std::string(argv[1]) == "dup") {
        gate_fixpoint({{W, PT::Rook}, {W, PT::Rook}},     "KRRK");
        gate_fixpoint({{W, PT::Bishop}, {W, PT::Bishop}}, "KBBK");
    }

    if (g_failures == 0) {
        std::printf("Device-shaped sweep matches solve_sweep_comb.\n");
        return 0;
    }
    std::printf("\n%d sweep device check(s) failed.\n", g_failures);
    return 1;
}
