// Host-side capture detection shared by the CPU tablebase solvers.
//
// Separate from tb_index.hpp because this needs bitboard.hpp (std::popcount),
// and tb_index.hpp is also compiled by nvcc's device pass, which keeps <bit> out
// (see bitboard_device.hpp). The device twin is inline in sweep_update.

#pragma once

#include <cstddef>
#include <vector>

#include "bitboard.hpp"
#include "position.hpp"
#include "tb_index.hpp"  // tb::Piece

namespace tb {

// counts[e] = how many extras share extras[e]'s (color,type): the population of
// that bitboard before any capture. Computed once per material.
inline std::vector<int> piece_counts(const std::vector<Piece>& extras) {
    std::vector<int> counts(extras.size(), 0);
    for (std::size_t a = 0; a < extras.size(); ++a)
        for (const Piece& b : extras) counts[a] += same_piece(extras[a], b);
    return counts;
}

// Which extra did the move leading to `pos` capture? -1 if none. A capture
// removes exactly one extra, so its bitboard holds one piece fewer than the
// material says. Counting (rather than testing for an empty bitboard) is what
// makes KRRK work: taking one rook leaves the other, so nothing goes empty.
// Returns the FIRST matching slot, so identical pieces share one sub-table.
inline int captured_extra(const Position& pos, const std::vector<Piece>& extras,
                          const std::vector<int>& counts) {
    for (std::size_t e = 0; e < extras.size(); ++e) {
        const Bitboard bb = pos.by_type[type_index(extras[e].type)] &
                            pos.by_color[color_index(extras[e].color)];
        if (popcount(bb) < counts[e]) return static_cast<int>(e);
    }
    return -1;
}

}  // namespace tb
