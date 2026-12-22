// Host owner of the pawn index: builds the lookup tables for one material and
// wraps the shared encode/decode. Layout and rationale: tb_pawn_index_device.hpp.
//
// Use this when the material has a pawn and CombIndex when it has none.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "position.hpp"
#include "tb_index.hpp"  // tb::Piece
#include "tb_pawn_index_device.hpp"
#include "types.hpp"

namespace tb {

inline bool has_pawns(const std::vector<Piece>& extras) {
    for (const Piece& p : extras) if (p.type == PieceType::Pawn) return true;
    return false;
}

class PawnIndex {
public:
    // 2 kings + `extras`, at least one a pawn (at most kMaxPawns). Identical
    // pieces are allowed.
    explicit PawnIndex(std::vector<Piece> extras);

    std::size_t size() const { return size_; }
    int         men() const { return mat_.men; }
    const std::vector<Piece>& extras() const { return extras_; }

    // One slice = one pawn configuration = slice_size() consecutive indices.
    std::size_t num_slices() const { return pawn_squares_.size(); }
    std::size_t slice_size() const { return size_ / num_slices(); }

    std::size_t num_raw_pawns() const { return pawn_id_.size(); }  // for uploads

    // Slot order [wk, bk, extra0, ...], as in CombIndex. decode returns false for
    // a hole: an index that no legal placement maps to.
    std::size_t encode(const int* squares, Color stm) const;
    bool        decode(std::size_t index, int* squares, Color* stm) const;

    // Board versions. encode ignores pos.ep_square (see the device header).
    std::size_t encode(const Position& pos) const;
    bool        decode_pos(std::size_t index, Position& pos) const;

    // Views for the solver / GPU upload. The table view points into this object.
    DevicePawnTable           table() const;
    const DevicePawnMaterial& material() const { return mat_; }

private:
    std::vector<Piece>    extras_;
    DevicePawnMaterial    mat_{};
    std::vector<int16_t>  king_id_;
    std::vector<uint16_t> king_pair_;
    std::vector<int32_t>  pawn_id_;
    std::vector<uint8_t>  pawn_fold_;
    std::vector<uint32_t> pawn_squares_;
    std::vector<uint8_t>  pawn_self_;
    std::size_t           size_ = 0;
};

}  // namespace tb
