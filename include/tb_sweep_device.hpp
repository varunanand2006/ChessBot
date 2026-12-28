// Device-side retrograde sweep — the GPU port of solve_sweep_comb's per-node
// update (src/tb_solve_comb.cpp). This header holds the CH_HD update function
// that IS the kernel body: for one live position it decodes the index, generates
// legal moves, and takes best = max over moves of age(-child), looking child
// values up in the same-material value array or in a capture-exit sub-table.
//
// Faithful to the CPU oracle, with two deliberate, gate-verified choices:
//   1. Sub-tables use the CombIndex layout (comb_encode), not the dense Index.
//      DTM is position-intrinsic and comb==dense is proven (test_tb_comb_solve),
//      so this returns identical child values without porting the dense indexer.
//   2. The driver iterates Jacobi (ping-pong buffers) rather than the CPU's
//      in-place Gauss-Seidel. Both converge to the same unique DTM fixpoint; only
//      the pass COUNT differs, and the gate compares the fixpoint.
// Captures are detected by a group's bitboard holding fewer than G.count pieces,
// which covers identical pieces (KRRK) as well as distinct ones.
//
// Because it is CH_HD, test_tb_sweep_device runs the whole sweep on the HOST with
// these functions and diffs the fixpoint against solve_sweep_comb — a local
// gate with no GPU. cuda/sweep_check.cu runs the same update in a kernel.

#pragma once

#include <cstdint>

#include "cuda_compat.hpp"
#include "movegen_device.hpp"
#include "position.hpp"
#include "slider_device.hpp"
#include "tb_comb_index_device.hpp"
#include "tb_solve.hpp"   // tb::MATE (constexpr; device-usable)
#include "types.hpp"

namespace tb {

// Per-position liveness/terminal class, filled once by sweep_classify (mirrors the
// ST_* enum in solve_sweep_comb). sweep_update runs only on SW_SOLVE nodes.
enum : uint8_t { SW_ILLEGAL = 0, SW_SOLVE = 1, SW_MATE = 2, SW_STALE = 3 };

// A capture-exit sub-table for one piece group (the material with that group's
// piece removed), in CombIndex layout. draw=1 means the capture reaches bare KK.
struct DeviceSub {
    int            draw;    // 1 => exit to bare KK (child value 0)
    const int16_t* value;   // comb-keyed sub-table values (null iff draw)
    DeviceMaterial mat;     // sub material descriptor (for the sub encode)
};

// age(): move a mate score one ply further from mate. Local CH_HD copy of
// tb::age (which is host-only inline); identical definition + mate convention.
CH_HD inline int sweep_age(int x) { return x > 0 ? x - 1 : (x < 0 ? x + 1 : 0); }

// Build a Position (bitboards + side to move only) from decoded squares. Value-
// initialization gives empty boards, NO_CASTLING, ep=None, clocks 0 — exactly a
// cleared tablebase board, matching CombIndex::make_position(with_zobrist=false).
CH_HD inline Position sweep_make_position(const int* squares, Color stm,
                                          const DeviceMaterial& mat) {
    Position p{};
    const Bitboard wk = square_bb(static_cast<Square>(squares[0]));
    const Bitboard bk = square_bb(static_cast<Square>(squares[1]));
    p.by_type[type_index(PieceType::King)] |= wk | bk;
    p.by_color[color_index(Color::White)]  |= wk;
    p.by_color[color_index(Color::Black)]  |= bk;
    for (int g = 0; g < mat.num_groups; ++g) {
        const DeviceGroup& G = mat.groups[g];
        for (int j = 0; j < G.count; ++j) {
            const Bitboard b = square_bb(static_cast<Square>(squares[2 + G.slots[j]]));
            p.by_type[G.type]   |= b;
            p.by_color[G.color] |= b;
        }
    }
    p.side_to_move = stm;
    return p;
}

// Encode a Position of `mat`'s material into its comb index: each group's squares
// are the set bits of its bitboard, peeled low to high. Mirrors
// CombIndex::encode(Position). For a single-piece group the loop runs once.
// Precondition: every group's bitboard holds exactly G.count pieces.
CH_HD inline uint64_t sweep_encode_position(const Position& p,
                                            const DeviceKingTable& kt,
                                            const DeviceMaterial& mat) {
    int sq[kDevMaxMen];
    sq[0] = ctz_dev(p.by_type[type_index(PieceType::King)] & p.by_color[color_index(Color::White)]);
    sq[1] = ctz_dev(p.by_type[type_index(PieceType::King)] & p.by_color[color_index(Color::Black)]);
    for (int g = 0; g < mat.num_groups; ++g) {
        const DeviceGroup& G = mat.groups[g];
        Bitboard bb = p.by_type[G.type] & p.by_color[G.color];
        for (int j = 0; j < G.count; ++j, bb &= bb - 1) sq[2 + G.slots[j]] = ctz_dev(bb);
    }
    return comb_encode(sq, (p.side_to_move == Color::Black) ? 1 : 0, kt, mat);
}

// Class of index i, run once per position before the first pass.
//
// WHY on the GPU: on one CPU thread this took 185 s for a 5-man table (209.7 M
// positions), while the solve itself took 7-85 s, so the GPU mostly sat waiting.
// It is the same work as part of one pass: decode, generate, test king safety. It
// also means `state` and the starting values are never built on the host and
// copied over.
//
// Two of Index::legal's checks are not needed: comb_decode always puts the pieces
// on different squares and only produces king pairs that are not adjacent.
CH_HD inline uint8_t sweep_classify(uint64_t i, const DeviceKingTable& kt,
                                    const DeviceMaterial& mat,
                                    const slider::DeviceSliders& S) {
    int sq[kDevMaxMen];
    int bit;
    comb_decode(i, sq, &bit, kt, mat);
    Position pos = sweep_make_position(sq, bit ? Color::Black : Color::White, mat);
    const Color us = pos.side_to_move, them = ~us;
    if (movegen_dev::is_attacked(pos, movegen_dev::king_square(pos, them), us, S)) return SW_ILLEGAL;

    MoveList pseudo;
    movegen_dev::generate_pseudo_legal(pos, pseudo, S);
    for (int k = 0; k < pseudo.size(); ++k) {
        StateInfo st;
        movegen_dev::make_move(pos, pseudo[k], st);
        const bool legal = !movegen_dev::is_attacked(pos, movegen_dev::king_square(pos, us), them, S);
        movegen_dev::unmake_move(pos, pseudo[k], st);
        if (legal) return SW_SOLVE;  // one legal move settles it
    }
    return movegen_dev::is_attacked(pos, movegen_dev::king_square(pos, us), them, S) ? SW_MATE : SW_STALE;
}

// Value before the first pass: checkmates are final, everything else starts at 0.
CH_HD inline int16_t sweep_start_value(uint8_t state) {
    return state == SW_MATE ? static_cast<int16_t>(-MATE) : static_cast<int16_t>(0);
}

// The per-node retrograde update. Precondition: state[i] == SW_SOLVE. Returns the
// node's new value = max over legal moves of age(-child). subs has one entry per
// group (subs[g] = material minus group g's piece).
//
// `v_old` is __restrict__ because the child lookups (v_old[encode(child)]) are a
// scattered gather. The promise holds: within a pass v_old is a separate buffer
// from v_new, state and subs. It allows nvcc to read through the read-only data
// cache (LDG); the gain has not been measured on its own.
CH_HD inline int16_t sweep_update(uint64_t i, const int16_t* __restrict__ v_old,
                                  const DeviceKingTable& kt,
                                  const DeviceMaterial& mat,
                                  const slider::DeviceSliders& S,
                                  const DeviceSub* subs) {
    int sq[kDevMaxMen];
    int bit;
    comb_decode(i, sq, &bit, kt, mat);
    Position pos = sweep_make_position(sq, bit ? Color::Black : Color::White, mat);

    // Test king safety and read the child value in one make/unmake per move. Calling
    // generate_legal first would make every legal move twice and need a second
    // MoveList (~512 B of stack per thread). Measured gain: 1.05x (#1 in
    // cuda/PROFILING.md).
    MoveList pseudo;
    movegen_dev::generate_pseudo_legal(pos, pseudo, S);
    const Color us   = pos.side_to_move;
    const Color them = ~us;

    int best = -(MATE + 1);
    for (int k = 0; k < pseudo.size(); ++k) {
        const Move m = pseudo[k];
        StateInfo st;
        movegen_dev::make_move(pos, m, st);

        if (!movegen_dev::is_attacked(pos, movegen_dev::king_square(pos, us), them, S)) {
            // Legal move. Which group did it capture from? The one now holding
            // fewer than G.count pieces.
            int captured = -1;
            for (int g = 0; g < mat.num_groups; ++g) {
                const DeviceGroup& G = mat.groups[g];
                if (dev_popcount(pos.by_type[G.type] & pos.by_color[G.color]) < G.count) {
                    captured = g;
                    break;
                }
            }

            int child;
            if (captured < 0) {
                child = v_old[sweep_encode_position(pos, kt, mat)];
            } else {
                const DeviceSub& s = subs[captured];
                // Hoist to a restrict local so the sub-table probe (also a
                // scattered gather) gets the read-only-cache (LDG) treatment.
                const int16_t* __restrict__ sv = s.value;
                child = s.draw ? 0 : sv[sweep_encode_position(pos, kt, s.mat)];
            }

            const int cand = sweep_age(-child);
            if (cand > best) best = cand;
        }

        movegen_dev::unmake_move(pos, m, st);
    }
    return static_cast<int16_t>(best);
}

}  // namespace tb
