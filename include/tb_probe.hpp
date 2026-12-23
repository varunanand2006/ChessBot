// Tablebase probing for the search (Phase 4 hookup).
//
// At a search leaf whose material is small enough to have a generated table,
// the exact endgame result replaces the heuristic evaluation. This module is
// the adapter: given a Position, decide whether it is a supported material and,
// if so, return the exact win/draw/loss + distance-to-mate.
//
// Result is SIDE-TO-MOVE relative (like the tablebase itself). The search
// converts it to its own White-relative mate-score scale — this module stays
// independent of the search's scoring constants.
//
// Any material with a saved table works, pawns and en passant included. Without a
// file, pawnless tables up to 4 men and KPK are solved in RAM on first use, which
// takes seconds. Anything else, and any position where castling is still possible,
// returns found=false and the search falls back to the heuristic eval.
//
// Results are mate distances that ignore the 50-move rule, so a long win can still
// end as a draw on the board. Probing is OFF in the search by default — see
// search::set_use_tablebase — so ordinary games/tests never pay the build cost.

#pragma once

#include <string>

#include "position.hpp"

namespace tb {

struct ProbeResult {
    bool found = false;  // material supported AND position present in a table
    int  wdl   = 0;      // side-to-move relative: +1 win, 0 draw, -1 loss
    int  dtm   = 0;      // plies to mate (deliver if win / be mated if loss); 0 if draw
};

// Directory searched for persisted `<MATERIAL>.tb` files (canonical name, e.g.
// "KQKR.tb"). Empty (the default) disables disk probing. When set, probe() uses
// an on-disk table if one exists for the position's material, in these or the
// opposite colours (KRKQ uses KQKR.tb). Files are mapped, not read, so their size
// costs neither memory nor time; they must not be changed while in use. Calling
// this again closes them.
void set_table_dir(const std::string& dir);

// Probe `pos`. Tables stay available for the life of the process.
ProbeResult probe(const Position& pos);

}  // namespace tb
