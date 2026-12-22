// Device-callable index math for materials WITH pawns.
//
// Pawnless materials fold 8 ways (D4). A pawn only moves up the board, so the
// rank mirror and both diagonals change the game; only the file mirror (a<->h)
// survives. That is the 2-fold symmetry here, and it is one XOR (s ^ 7).
//
// LAYOUT (mixed radix, most significant digit first):
//
//   index = pawn_id                       // canonical pawn configuration
//   index = index * 3612 + king_pair_id   // every legal (wk,bk) pair
//   index = index * C(R,|G|) + rank(G)    // each non-pawn group, as in CombIndex
//   index = index * 2 + side_to_move
//
// WHY pawns are the top digit rather than the kings (as in CombIndex): pawn
// moves are irreversible. With pawns on top, each pawn configuration is one
// contiguous slice, and a slice depends only on itself plus slices whose pawns
// are further advanced. A solver can therefore finish and drop slices one by one
// instead of holding the whole table on the GPU. Anchoring on the kings would
// give the same table size but scatter each configuration over the whole array.
//
// EXACT FOLD: the board has no middle file, so no king is fixed by the mirror and
// every position has exactly one mirror image. Almost every pawn configuration
// picks the transform by itself; one that is its own mirror (e.g. white pawns
// a2+h2) leaves it open, and then the white king is put on files a-d. So each
// position has exactly ONE index, with no on-axis over-count like KingTable's.
//
// HOLES: a slot is unused if a king stands on a pawn, or if it is the mirrored
// half of a self-mirrored configuration. pawn_decode returns false for those.
// The kings-on-pawns waste is about 3% for one pawn. Avoiding it would make the
// king radix depend on the pawns, so decode would need a search per position
// instead of a plain div/mod.
//
// EN PASSANT is not part of the index. It matters only on the ply right after a
// double push, so the solver can look one move deeper there. Storing it would
// add extra slots to every table with pawns on both sides.
//
// There is one implementation, used by host and device (CombIndex has two that
// are diffed). Its check is test_tb_pawn_index, which enumerates placements
// without using this code.

#pragma once

#include <cstdint>

#include "combinatorial.hpp"
#include "cuda_compat.hpp"
#include "tb_comb_index_device.hpp"  // DeviceGroup, dev_popcount, dev_nth_set

namespace tb {

inline constexpr int kLegalKingPairs = 3612;  // ordered, distinct, non-adjacent
inline constexpr int kMaxPawns       = 4;     // bounds the pawn table (1.2 M raw)

// How to bring a raw pawn configuration into its canonical frame.
enum : uint8_t { PAWN_KEEP = 0, PAWN_MIRROR = 1, PAWN_BY_KING = 2 };

// Lookup tables, uploaded once per material.
struct DevicePawnTable {
    const int16_t*  king_id;       // wk*64+bk -> [0,3612), or -1 if illegal
    const uint16_t* king_pair;     // inverse: id -> wk*64+bk
    const int32_t*  pawn_id;       // raw pawn rank -> canonical id
    const uint8_t*  pawn_fold;     // raw pawn rank -> PAWN_*
    const uint32_t* pawn_squares;  // canonical id -> squares, one byte per pawn
    const uint8_t*  pawn_self;     // canonical id -> 1 if it is its own mirror
};

struct DevicePawnMaterial {
    int         men;
    int         num_pawns[2];            // white, black
    int         pawn_slots[kMaxPawns];   // extras slots: white pawns, then black
    uint64_t    black_radix;             // C(48 - white pawns, black pawns)
    int         num_groups;              // non-pawn groups only
    DeviceGroup groups[kDevMaxGroup];
};

CH_HD constexpr int mirror_file(int s) { return s ^ 7; }

CH_HD inline void sort_squares(int* a, int n) {
    for (int i = 1; i < n; ++i) {
        const int v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; --j; }
        a[j + 1] = v;
    }
}

// Rank a pawn configuration before folding. `sq` holds nw white squares then nb
// black ones, each run ascending. Pawns stand on ranks 2-7 (squares 8..55), so
// white is a subset of 48 squares and black a subset of the 48-nw left over.
CH_HD inline uint64_t raw_pawn_rank(const int* sq, int nw, int nb, uint64_t black_radix) {
    int c[kMaxPawns];
    uint64_t left = 0x00FFFFFFFFFFFF00ull;
    for (int i = 0; i < nw; ++i) { c[i] = sq[i] - 8; left &= ~(1ull << sq[i]); }
    const uint64_t w = combo::rank_combination(c, nw);
    for (int i = 0; i < nb; ++i) c[i] = dev_popcount(left & ((1ull << sq[nw + i]) - 1u));
    return w * black_radix + combo::rank_combination(c, nb);
}

// squares (slot order [wk, bk, extra0, ...]) -> index. Requires a legal
// placement: kings not adjacent, all squares distinct, pawns on ranks 2-7.
CH_HD inline uint64_t pawn_encode(const int* squares, int stm_bit,
                                  const DevicePawnTable& T, const DevicePawnMaterial& M) {
    const int nw = M.num_pawns[0], nb = M.num_pawns[1];
    int p[kMaxPawns];
    for (int i = 0; i < nw + nb; ++i) p[i] = squares[2 + M.pawn_slots[i]];
    sort_squares(p, nw);
    sort_squares(p + nw, nb);
    const uint64_t raw = raw_pawn_rank(p, nw, nb, M.black_radix);

    const uint8_t fold = T.pawn_fold[raw];
    const bool    flip = fold == PAWN_MIRROR ||
                         (fold == PAWN_BY_KING && (squares[0] & 7) >= 4);
    const int     x    = flip ? 7 : 0;  // XOR mask: mirrors every square or none

    const int wk = squares[0] ^ x, bk = squares[1] ^ x;
    uint64_t index = static_cast<uint64_t>(T.pawn_id[raw]) * kLegalKingPairs +
                     static_cast<uint64_t>(T.king_id[wk * 64 + bk]);

    uint64_t free_sq = ~((1ull << wk) | (1ull << bk));
    for (int i = 0; i < nw + nb; ++i) free_sq &= ~(1ull << (p[i] ^ x));

    for (int gi = 0; gi < M.num_groups; ++gi) {
        const DeviceGroup& G = M.groups[gi];
        int gs[kDevMaxGroup], c[kDevMaxGroup];
        for (int j = 0; j < G.count; ++j) gs[j] = squares[2 + G.slots[j]] ^ x;
        sort_squares(gs, G.count);
        for (int j = 0; j < G.count; ++j) c[j] = dev_popcount(free_sq & ((1ull << gs[j]) - 1u));
        for (int j = 0; j < G.count; ++j) free_sq &= ~(1ull << gs[j]);
        index = index * G.radix + combo::rank_combination(c, G.count);
    }
    return index * 2u + static_cast<uint64_t>(stm_bit ? 1 : 0);
}

// index -> squares + side to move. Returns false for a hole (see above); the
// squares are still filled in, but may overlap.
CH_HD inline bool pawn_decode(uint64_t index, int* squares, int* stm_bit,
                              const DevicePawnTable& T, const DevicePawnMaterial& M) {
    *stm_bit = static_cast<int>(index & 1u);
    index >>= 1;

    uint64_t r[kDevMaxGroup];
    for (int gi = M.num_groups; gi-- > 0;) {
        r[gi] = index % M.groups[gi].radix;
        index /= M.groups[gi].radix;
    }
    const uint16_t kp = T.king_pair[index % kLegalKingPairs];
    const uint64_t pawn = index / kLegalKingPairs;
    squares[0] = kp >> 6;
    squares[1] = kp & 63;

    const uint64_t kings = (1ull << squares[0]) | (1ull << squares[1]);
    uint64_t pawns = 0;
    const uint32_t packed = T.pawn_squares[pawn];
    for (int i = 0; i < M.num_pawns[0] + M.num_pawns[1]; ++i) {
        const int s = static_cast<int>((packed >> (8 * i)) & 63u);
        squares[2 + M.pawn_slots[i]] = s;
        pawns |= 1ull << s;
    }

    uint64_t free_sq = ~(kings | pawns);
    for (int gi = 0; gi < M.num_groups; ++gi) {
        const DeviceGroup& G = M.groups[gi];
        int c[kDevMaxGroup];
        combo::unrank_combination(r[gi], G.count, c);
        // Look every square up in the same free set, then remove them together.
        for (int j = 0; j < G.count; ++j) squares[2 + G.slots[j]] = dev_nth_set(free_sq, c[j]);
        for (int j = 0; j < G.count; ++j) free_sq &= ~(1ull << squares[2 + G.slots[j]]);
    }

    if (kings & pawns) return false;
    return !(T.pawn_self[pawn] && (squares[0] & 7) >= 4);
}

}  // namespace tb
