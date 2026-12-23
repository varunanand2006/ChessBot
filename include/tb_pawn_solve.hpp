// DTM solver for materials with pawns (CPU).
//
// Differences from the pawnless solvers:
//   * A move can leave the table by promotion as well as by capture: KPK leads to
//     KQK, KRK, KBK and KNK. Which table a child belongs to is read off its piece
//     counts, so captures, promotions and capture-promotions need no special
//     cases.
//   * The table is solved one pawn configuration (slice) at a time, most advanced
//     pawns first. A pawn move only leads to a further advanced slice, which is
//     already final. That leaves king and piece moves to iterate on, so only the
//     slices being worked on need their move graph in memory. Slices whose pawns
//     are equally advanced cannot reach each other, so they run in parallel.
//
// EN PASSANT is not stored (see tb_pawn_index_device.hpp). When a double push
// allows it, the position after the push is worth the better of its stored value
// and the en-passant captures, and those lead to tables that are already solved.
//
// Values use the encoding in tb_solve.hpp.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "movegen.hpp"
#include "position.hpp"
#include "tb_index.hpp"
#include "tb_pawn_index.hpp"
#include "tb_solve.hpp"

namespace tb {

// A material one move away: `mover` captured `captured` (a type index, or
// kNoCapture) and/or promoted to `promo` (a type index, or 0 for none).
constexpr int kNoCapture = 5;
struct ChildMaterial {
    int                mover, captured, promo;
    std::vector<Piece> extras;
};
std::vector<ChildMaterial> child_materials(const std::vector<Piece>& extras);

// Piece counts packed 4 bits per (color, type), 0 for bare kings. Independent of
// piece order, so every route into a material finds the same table.
uint64_t           material_key(const Position& pos);
std::vector<Piece> extras_of(const Position& pos);

// Value of `pos` including en passant, given `stored`, its value if en passant did
// not exist. `stored_value` looks up the position after a capture.
template <class Lookup>
int16_t with_en_passant(Position& pos, int16_t stored, Lookup&& stored_value) {
    if (pos.ep_square == Square::None) return stored;
    MoveList ml;
    movegen::generate_legal(pos, ml);
    int best = -(MATE + 1), ep_moves = 0;
    for (const Move m : ml) {
        if (move_flag(m) != MoveFlag::EnPassant) continue;
        ++ep_moves;
        StateInfo st;
        make_move(pos, m, st);
        best = std::max(best, age(-stored_value(pos)));
        unmake_move(pos, m, st);
    }
    if (ep_moves == 0) return stored;
    // Only move available: a stored stalemate (0) or mate no longer applies.
    if (ep_moves == ml.size()) return static_cast<int16_t>(best);
    return static_cast<int16_t>(std::max<int>(best, stored));
}

// Solved tables, keyed by material, up to 4 men (the pawnless ones come from the
// dense solver). Each is solved the first time it is needed.
class MaterialTables {
public:
    // Exact value of a legal position, including any en-passant capture that
    // pos.ep_square allows.
    int16_t value(const Position& pos);

    // The table for a material with pawns, plus the index that addresses it.
    // Values at unused or illegal indices are 0 and are not counted in the stats.
    struct PawnTable {
        PawnIndex index;
        Table     table;  // passes = most passes any one slice took
    };
    const PawnTable& pawn_table(const std::vector<Piece>& extras);

private:
    struct DenseTable {
        Index index;
        Table table;
    };
    struct Entry {  // exactly one is set; neither means bare kings (a draw)
        std::unique_ptr<DenseTable> dense;
        std::unique_ptr<PawnTable>  pawn;
    };
    const Entry& entry(const std::vector<Piece>& extras);
    void         solve(PawnTable& t);
    void         solve_slice(PawnTable& t, std::size_t slice, Table& stats);
    int16_t      stored_value(const Position& pos);  // ignores en passant

    std::unordered_map<uint64_t, Entry> tables_;
};

// All slices, most advanced pawns first: every pawn move leads to an earlier one.
std::vector<std::size_t> solving_order(const PawnIndex& idx);

// Decode index i into a legal position. False if i is a hole or the side not to
// move is in check.
bool live_position(const PawnIndex& idx, std::size_t i, Position& pos);

}  // namespace tb
