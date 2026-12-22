// Host side of the pawn sweep: gathers the tables a material leads to, packages
// them for the kernels (tb_pawn_sweep_device.hpp), and can run the whole solve on
// CPU threads with the same kernel code.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "tb_comb_index.hpp"
#include "tb_pawn_index.hpp"
#include "tb_pawn_solve.hpp"
#include "tb_pawn_sweep_device.hpp"

namespace tb {

struct PawnSweepSetup {
    PawnIndex index;

    struct Child {
        std::vector<Piece>         extras;
        std::unique_ptr<CombIndex> comb;  // pawnless children
        std::unique_ptr<PawnIndex> pawn;  // children that still have a pawn
        std::vector<int16_t>       value;
    };
    std::vector<Child> children;
    KingTable          kings;
    int8_t             child_id[2][6][5];

    // Slices in solving order.
    std::vector<std::size_t> order;

    // Kernel arguments with host pointers. `value` is the material's own table and
    // `views` receives one entry per child; both must outlive the result.
    DevicePawnSweep view(const int16_t* value, std::vector<DeviceChildTable>& views) const;
};

// Fills `value` for a child material, laid out by CombIndex (pawnless) or
// PawnIndex. Returns false if the table is not available.
using ChildLoader = std::function<bool(const std::vector<Piece>&, std::vector<int16_t>& value)>;

// Solves children of up to 4 men on the CPU and reads larger ones from
// `<dir>/<MATERIAL>.tb`.
ChildLoader default_child_loader(MaterialTables& tables, std::string dir);

// Null if a child table is missing; the reason is printed to stderr.
std::unique_ptr<PawnSweepSetup> build_pawn_sweep(const std::vector<Piece>& extras,
                                                 const ChildLoader& load);

// Run the whole solve on CPU threads. Illegal positions get value 0. Slices listed
// after the first `max_slices` in `order` are left unsolved.
std::vector<int16_t> pawn_sweep_host(const PawnSweepSetup& s, int threads,
                                     std::size_t max_slices = SIZE_MAX);

}  // namespace tb
