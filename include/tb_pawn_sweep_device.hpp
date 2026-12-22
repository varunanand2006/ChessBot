// GPU kernel bodies for solving a pawn material (KPK, KRPKR, ...).
//
// One slice (pawn configuration) is solved at a time, most advanced pawns first;
// tb_pawn_index_device.hpp explains why that order works. Each slice takes two
// kernels:
//
//   1. pawn_boundary, once per position. Classifies the position and folds every
//      move that LEAVES the slice (pawn moves, captures, promotions) into one
//      number, `outside`. Those children are already final, so this never has to
//      be repeated.
//   2. pawn_iterate, once per position per pass. Only quiet king and piece moves
//      stay in the slice, so only they are regenerated, and every child is read
//      from the slice buffer.
//
// WHY split: the pawnless kernel (sweep_update) redoes every move on every pass,
// including pawn-style bookkeeping and sub-table lookups that cannot change. Here
// pass cost drops to quiet moves plus a cheap in-slice index, and the large
// sub-tables are only touched in the boundary kernel. The price is 2 bytes per
// slice position for `outside`.
//
// GPU MEMORY: the material's whole table (2 bytes per position), the child
// tables, and 6 bytes per position of ONE slice. For KRPKR a slice is 26.4 M of
// 634.6 M positions, against 5 bytes for every position in the pawnless driver.
//
// All CH_HD: test_tb_pawn_sweep runs the same code on the host.

#pragma once

#include <cstdint>

#include "attacks.hpp"
#include "bitboard_device.hpp"
#include "cuda_compat.hpp"
#include "movegen_device.hpp"
#include "position.hpp"
#include "slider_device.hpp"
#include "tb_comb_index_device.hpp"
#include "tb_pawn_index_device.hpp"
#include "tb_solve.hpp"         // tb::MATE
#include "tb_sweep_device.hpp"  // sweep_age, sweep_encode_position

namespace tb {

// `outside` values that are not a move value. kOutNone is below every score;
// the other two pin the position, so pawn_iterate skips it.
inline constexpr int16_t kOutNone     = -(MATE + 1);
inline constexpr int16_t kOutTerminal = 32766;  // checkmate or stalemate
inline constexpr int16_t kOutIllegal  = 32767;  // unused slot or illegal position

// A solved table that a capture or promotion can lead to.
enum : int { CHILD_DRAW = 0, CHILD_COMB = 1, CHILD_PAWN = 2 };
struct DeviceChildTable {
    int                kind;   // CHILD_DRAW = bare kings
    const int16_t*     value;
    DeviceMaterial     comb;   // CHILD_COMB: pawnless, CombIndex layout
    DevicePawnMaterial pawn;   // CHILD_PAWN: PawnIndex layout
    DevicePawnTable    pawn_table;
};

// Everything the two kernels read. Passed to the kernel by value.
struct DevicePawnSweep {
    DevicePawnMaterial      mat;
    DevicePawnTable         table;
    DeviceKingTable         kings;     // for CHILD_COMB tables
    slider::DeviceSliders   sliders;
    const int16_t*          value;     // this material; finished slices are final
    const DeviceChildTable* children;
    int8_t                  child_id[2][6][5];  // [mover][captured, 5=none][promoted, 0=none]
    uint64_t                slice_size;
};

CH_HD inline Position pawn_make_position(const int* sq, int stm_bit, const DevicePawnMaterial& M) {
    Position p{};
    const Bitboard wk = 1ull << sq[0], bk = 1ull << sq[1];
    p.by_type[type_index(PieceType::King)] = wk | bk;
    p.by_color[0] = wk;
    p.by_color[1] = bk;
    for (int i = 0; i < M.num_pawns[0] + M.num_pawns[1]; ++i) {
        const Bitboard b = 1ull << sq[2 + M.pawn_slots[i]];
        p.by_type[type_index(PieceType::Pawn)] |= b;
        p.by_color[i < M.num_pawns[0] ? 0 : 1] |= b;
    }
    for (int g = 0; g < M.num_groups; ++g)
        for (int j = 0; j < M.groups[g].count; ++j) {
            const Bitboard b = 1ull << sq[2 + M.groups[g].slots[j]];
            p.by_type[M.groups[g].type]   |= b;
            p.by_color[M.groups[g].color] |= b;
        }
    p.side_to_move = stm_bit ? Color::Black : Color::White;
    return p;
}

// Full index of a board of material M (pawns anywhere).
CH_HD inline uint64_t pawn_encode_position(const Position& p, const DevicePawnTable& T,
                                           const DevicePawnMaterial& M) {
    int sq[kDevMaxMen];
    const Bitboard kings = p.by_type[type_index(PieceType::King)];
    sq[0] = ctz_dev(kings & p.by_color[0]);
    sq[1] = ctz_dev(kings & p.by_color[1]);
    int slot = 0;
    for (int c = 0; c < 2; ++c) {
        Bitboard bb = p.by_type[type_index(PieceType::Pawn)] & p.by_color[c];
        for (int i = 0; i < M.num_pawns[c]; ++i, bb &= bb - 1) sq[2 + M.pawn_slots[slot++]] = ctz_dev(bb);
    }
    for (int g = 0; g < M.num_groups; ++g) {
        const DeviceGroup& G = M.groups[g];
        Bitboard bb = p.by_type[G.type] & p.by_color[G.color];
        for (int j = 0; j < G.count; ++j, bb &= bb - 1) sq[2 + G.slots[j]] = ctz_dev(bb);
    }
    return pawn_encode(sq, p.side_to_move == Color::Black ? 1 : 0, T, M);
}

// Offset within the slice after a quiet king/piece move. The pawns have not moved
// from their canonical squares, so ranking and folding them again is skipped. The
// one case left is a self-mirrored configuration whose white king crossed to
// files e-h: mirror the board, which puts the pawns back on the same squares.
CH_HD inline uint64_t pawn_slice_offset(const Position& p, bool self_mirrored,
                                        const DevicePawnTable& T, const DevicePawnMaterial& M) {
    const Bitboard kings = p.by_type[type_index(PieceType::King)];
    int wk = ctz_dev(kings & p.by_color[0]);
    int bk = ctz_dev(kings & p.by_color[1]);
    const int x = (self_mirrored && (wk & 7) >= 4) ? 7 : 0;
    wk ^= x;
    bk ^= x;
    uint64_t index   = static_cast<uint64_t>(T.king_id[wk * 64 + bk]);
    uint64_t free_sq = ~(p.by_type[type_index(PieceType::Pawn)] | (1ull << wk) | (1ull << bk));
    for (int g = 0; g < M.num_groups; ++g) {
        const DeviceGroup& G = M.groups[g];
        int gs[kDevMaxGroup], c[kDevMaxGroup];
        Bitboard bb = p.by_type[G.type] & p.by_color[G.color];
        for (int j = 0; j < G.count; ++j, bb &= bb - 1) gs[j] = ctz_dev(bb) ^ x;
        sort_squares(gs, G.count);
        for (int j = 0; j < G.count; ++j) c[j] = dev_popcount(free_sq & ((1ull << gs[j]) - 1u));
        for (int j = 0; j < G.count; ++j) free_sq &= ~(1ull << gs[j]);
        index = index * G.radix + combo::rank_combination(c, G.count);
    }
    return index * 2u + (p.side_to_move == Color::Black ? 1u : 0u);
}

// Stored value of `p`, reached when `mover` made a capture and/or promotion.
CH_HD inline int pawn_child_value(const Position& p, int mover, int captured, int promoted,
                                  const DevicePawnSweep& P) {
    const DeviceChildTable& t = P.children[P.child_id[mover][captured][promoted]];
    if (t.kind == CHILD_DRAW) return 0;
    if (t.kind == CHILD_COMB) return t.value[sweep_encode_position(p, P.kings, t.comb)];
    return t.value[pawn_encode_position(p, t.pawn_table, t.pawn)];
}

// Value of `p` right after a double push. `stored` ignores en passant; this adds
// the captures it allows. Same rule as MaterialTables::with_en_passant.
CH_HD inline int pawn_en_passant(Position& p, int stored, const DevicePawnSweep& P) {
    const Color  us = p.side_to_move, them = ~us;
    const Square ep = p.ep_square;
    Bitboard from = attacks::pawn(them, ep) & movegen_dev::pieces(p, us, PieceType::Pawn);
    int best = kOutNone;
    while (from) {
        const Move m = make_move(pop_lsb_dev(from), ep, MoveFlag::EnPassant);
        StateInfo st;
        movegen_dev::make_move(p, m, st);
        if (!movegen_dev::is_attacked(p, movegen_dev::king_square(p, us), them, P.sliders)) {
            const int v = sweep_age(-pawn_child_value(p, color_index(us), type_index(PieceType::Pawn), 0, P));
            if (v > best) best = v;
        }
        movegen_dev::unmake_move(p, m, st);
    }
    if (best == kOutNone) return stored;
    if (best >= stored) return best;
    if (stored != 0) return stored;
    // Stored draw, but en passant loses. If the draw was a stalemate, en passant is
    // the only move and must be played. Rare enough to generate moves for.
    p.ep_square = Square::None;
    MoveList ml;
    movegen_dev::generate_legal(p, ml, P.sliders);
    p.ep_square = ep;
    return ml.size() == 0 ? best : 0;
}

// Kernel 1. Sets the starting value and `outside` for position `offset`.
CH_HD inline void pawn_boundary(uint64_t slice, uint64_t offset, const DevicePawnSweep& P,
                                int16_t* v, int16_t* outside) {
    using namespace movegen_dev;
    *v = 0;
    *outside = kOutIllegal;
    int sq[kDevMaxMen], stm;
    if (!pawn_decode(slice * P.slice_size + offset, sq, &stm, P.table, P.mat)) return;
    Position pos = pawn_make_position(sq, stm, P.mat);
    const Color us = pos.side_to_move, them = ~us;
    if (is_attacked(pos, king_square(pos, them), us, P.sliders)) return;

    MoveList pseudo;
    generate_pseudo_legal(pos, pseudo, P.sliders);
    const Bitboard pawns = pos.by_type[type_index(PieceType::Pawn)];
    bool any = false;
    int  best = kOutNone;
    for (int i = 0; i < pseudo.size(); ++i) {
        const Move m         = pseudo[i];
        const bool pawn_move = (pawns & square_bb(move_from(m))) != 0;
        StateInfo st;
        movegen_dev::make_move(pos, m, st);
        if (!is_attacked(pos, king_square(pos, us), them, P.sliders)) {
            any = true;
            const int promo = is_promotion(m) ? type_index(promotion_type(m)) : 0;
            int child = 0;
            bool leaves = true;
            if (promo != 0 || is_capture(m)) {
                const int cap = is_capture(m) ? type_index(st.captured) : 5;
                child = pawn_child_value(pos, color_index(us), cap, promo, P);
            } else if (pawn_move) {
                child = P.value[pawn_encode_position(pos, P.table, P.mat)];
                if (pos.ep_square != Square::None) child = pawn_en_passant(pos, child, P);
            } else {
                leaves = false;  // stays in the slice: pawn_iterate's job
            }
            if (leaves) {
                const int cand = sweep_age(-child);
                if (cand > best) best = cand;
            }
        }
        movegen_dev::unmake_move(pos, m, st);
    }
    if (any) {
        *outside = static_cast<int16_t>(best);
    } else {
        *outside = kOutTerminal;
        if (is_attacked(pos, king_square(pos, us), them, P.sliders)) *v = static_cast<int16_t>(-MATE);
    }
}

// Kernel 2. New value of position `offset` from last pass's slice values.
CH_HD inline int16_t pawn_iterate(uint64_t slice, uint64_t offset, const DevicePawnSweep& P,
                                  const int16_t* __restrict__ v_old,
                                  const int16_t* __restrict__ outside) {
    using namespace movegen_dev;
    int best = outside[offset];
    if (best >= kOutTerminal) return v_old[offset];

    int sq[kDevMaxMen], stm;
    pawn_decode(slice * P.slice_size + offset, sq, &stm, P.table, P.mat);
    Position pos = pawn_make_position(sq, stm, P.mat);
    const Color us = pos.side_to_move, them = ~us;
    const bool  self_mirrored = P.table.pawn_self[slice] != 0;

    MoveList list;
    list.clear();
    gen_pieces(pos, us, list, P.sliders);
    for (int i = 0; i < list.size(); ++i) {
        const Move m = list[i];
        if (is_capture(m)) continue;
        StateInfo st;
        movegen_dev::make_move(pos, m, st);
        if (!is_attacked(pos, king_square(pos, us), them, P.sliders)) {
            const int cand = sweep_age(-v_old[pawn_slice_offset(pos, self_mirrored, P.table, P.mat)]);
            if (cand > best) best = cand;
        }
        movegen_dev::unmake_move(pos, m, st);
    }
    return static_cast<int16_t>(best);
}

}  // namespace tb
