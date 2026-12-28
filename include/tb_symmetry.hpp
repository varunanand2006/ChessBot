// The 8 symmetries of a pawnless board (the group D4), as square permutations.
// tb::Index folds whole positions by them and tb::KingTable folds king pairs. The
// tests keep their own copy of the formulas, so a mistake here cannot hide.

#pragma once

#include "cuda_compat.hpp"  // CH_HD

namespace tb {

// Image of square s in [0,64) under transform g in [0,8). Computed, not looked up:
// device code cannot index a host array, and a device table would need uploading and
// binding to save about 4 ALU operations per call.
CH_HD constexpr int transform_square(int g, int s) {
    const int f = s & 7, r = s >> 3;
    switch (g) {
        case 0:  return r * 8 + f;              // identity
        case 1:  return r * 8 + (7 - f);        // file mirror
        case 2:  return (7 - r) * 8 + f;        // rank mirror
        case 3:  return (7 - r) * 8 + (7 - f);  // 180° rotation
        case 4:  return f * 8 + r;              // main diagonal
        case 5:  return (7 - f) * 8 + (7 - r);  // anti-diagonal
        case 6:  return (7 - f) * 8 + r;        // 90°
        default: return f * 8 + (7 - r);        // 270° (g == 7)
    }
}

}  // namespace tb
