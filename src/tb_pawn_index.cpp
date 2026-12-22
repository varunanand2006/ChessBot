#include "tb_pawn_index.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "attacks.hpp"
#include "bitboard.hpp"

namespace tb {

PawnIndex::PawnIndex(std::vector<Piece> extras) : extras_(std::move(extras)) {
    mat_.men = 2 + static_cast<int>(extras_.size());

    // Pawn slots: white first, then black.
    int pawns = 0;
    for (int c = 0; c < 2; ++c)
        for (std::size_t e = 0; e < extras_.size(); ++e) {
            if (extras_[e].type != PieceType::Pawn || color_index(extras_[e].color) != c) continue;
            if (pawns < kMaxPawns) mat_.pawn_slots[pawns] = static_cast<int>(e);
            ++pawns;
            ++mat_.num_pawns[c];
        }
    if (mat_.men > kDevMaxMen || pawns < 1 || pawns > kMaxPawns) {
        std::fprintf(stderr, "PawnIndex: need 1-%d pawns and at most %d men (got %d and %d)\n",
                     kMaxPawns, kDevMaxMen, pawns, mat_.men);
        std::abort();
    }
    const int nw = mat_.num_pawns[0], nb = mat_.num_pawns[1];
    mat_.black_radix = combo::binom(48 - nw, nb);

    // Non-pawn groups in fixed (color, type) order, so the index does not depend
    // on the order the caller listed the pieces.
    int remaining = 62 - pawns;
    uint64_t placements = 1;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < NUM_PIECE_TYPES; ++t) {
            if (static_cast<PieceType>(t) == PieceType::Pawn) continue;
            DeviceGroup g{};
            for (std::size_t e = 0; e < extras_.size(); ++e)
                if (color_index(extras_[e].color) == c && type_index(extras_[e].type) == t)
                    g.slots[g.count++] = static_cast<int>(e);
            if (g.count == 0) continue;
            g.color = c;
            g.type  = t;
            g.R     = remaining;
            g.radix = combo::binom(remaining, g.count);
            remaining -= g.count;
            placements *= g.radix;
            mat_.groups[mat_.num_groups++] = g;
        }

    king_id_.assign(4096, -1);
    for (int wk = 0; wk < 64; ++wk)
        for (int bk = 0; bk < 64; ++bk) {
            if (wk == bk) continue;
            if (attacks::king(static_cast<Square>(wk)) & square_bb(static_cast<Square>(bk))) continue;
            king_id_[static_cast<std::size_t>(wk * 64 + bk)] = static_cast<int16_t>(king_pair_.size());
            king_pair_.push_back(static_cast<uint16_t>(wk * 64 + bk));
        }
    if (king_pair_.size() != static_cast<std::size_t>(kLegalKingPairs)) std::abort();

    // Fold the pawn configurations. The lower raw rank of a mirror pair is the
    // canonical one, so its id already exists when the higher one is reached.
    const uint64_t raw_count = combo::binom(48, nw) * mat_.black_radix;
    pawn_id_.resize(raw_count);
    pawn_fold_.resize(raw_count);
    for (uint64_t raw = 0; raw < raw_count; ++raw) {
        int c[kMaxPawns], p[kMaxPawns], m[kMaxPawns];
        uint64_t left = 0x00FFFFFFFFFFFF00ull;
        combo::unrank_combination(raw / mat_.black_radix, nw, c);
        for (int i = 0; i < nw; ++i) { p[i] = c[i] + 8; left &= ~(1ull << p[i]); }
        combo::unrank_combination(raw % mat_.black_radix, nb, c);
        for (int i = 0; i < nb; ++i) p[nw + i] = dev_nth_set(left, c[i]);

        for (int i = 0; i < pawns; ++i) m[i] = mirror_file(p[i]);
        sort_squares(m, nw);
        sort_squares(m + nw, nb);
        const uint64_t mirrored = raw_pawn_rank(m, nw, nb, mat_.black_radix);

        if (mirrored < raw) {
            pawn_id_[raw]   = pawn_id_[mirrored];
            pawn_fold_[raw] = PAWN_MIRROR;
            continue;
        }
        const bool self = mirrored == raw;
        pawn_id_[raw]   = static_cast<int32_t>(pawn_squares_.size());
        pawn_fold_[raw] = self ? PAWN_BY_KING : PAWN_KEEP;
        uint32_t packed = 0;
        for (int i = 0; i < pawns; ++i) packed |= static_cast<uint32_t>(p[i]) << (8 * i);
        pawn_squares_.push_back(packed);
        pawn_self_.push_back(self ? 1 : 0);
    }

    size_ = pawn_squares_.size() * static_cast<std::size_t>(kLegalKingPairs) *
            static_cast<std::size_t>(placements) * 2u;
}

DevicePawnTable PawnIndex::table() const {
    return {king_id_.data(),   king_pair_.data(),    pawn_id_.data(),
            pawn_fold_.data(), pawn_squares_.data(), pawn_self_.data()};
}

std::size_t PawnIndex::encode(const int* squares, Color stm) const {
    return static_cast<std::size_t>(pawn_encode(squares, color_index(stm), table(), mat_));
}

bool PawnIndex::decode(std::size_t index, int* squares, Color* stm) const {
    int bit;
    const bool ok = pawn_decode(index, squares, &bit, table(), mat_);
    *stm = bit ? Color::Black : Color::White;
    return ok;
}

std::size_t PawnIndex::encode(const Position& pos) const {
    int sq[kDevMaxMen];
    const Bitboard kings = pos.by_type[type_index(PieceType::King)];
    sq[0] = sq_index(lsb(kings & pos.by_color[0]));
    sq[1] = sq_index(lsb(kings & pos.by_color[1]));
    for (std::size_t e = 0; e < extras_.size(); ++e) {
        Bitboard bb = pos.by_type[type_index(extras_[e].type)] &
                      pos.by_color[color_index(extras_[e].color)];
        // Identical pieces share a bitboard: skip squares already assigned.
        for (std::size_t k = 0; k < e; ++k)
            if (same_piece(extras_[k], extras_[e])) bb &= ~square_bb(static_cast<Square>(sq[2 + k]));
        sq[2 + e] = sq_index(lsb(bb));
    }
    return encode(sq, pos.side_to_move);
}

bool PawnIndex::decode_pos(std::size_t index, Position& pos) const {
    int sq[kDevMaxMen];
    Color stm;
    if (!decode(index, sq, &stm)) return false;
    pos.clear();
    const Bitboard wk = square_bb(static_cast<Square>(sq[0]));
    const Bitboard bk = square_bb(static_cast<Square>(sq[1]));
    pos.by_type[type_index(PieceType::King)] = wk | bk;
    pos.by_color[0] = wk;
    pos.by_color[1] = bk;
    for (std::size_t e = 0; e < extras_.size(); ++e) {
        const Bitboard b = square_bb(static_cast<Square>(sq[2 + e]));
        pos.by_type[type_index(extras_[e].type)]    |= b;
        pos.by_color[color_index(extras_[e].color)] |= b;
    }
    pos.side_to_move = stm;
    pos.zobrist = compute_zobrist(pos);
    return true;
}

}  // namespace tb
