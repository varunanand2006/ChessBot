// Host side of the pawn sweep: gathers the tables a material leads to, packages
// them for the kernels (tb_pawn_sweep_device.hpp), and can run the whole solve on
// CPU threads with the same kernel code.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tb_comb_index.hpp"
#include "tb_pawn_index.hpp"
#include "tb_pawn_solve.hpp"
#include "tb_pawn_sweep_device.hpp"
#include "tb_sweep_setup.hpp"  // TableLoader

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

// Reads tables from `<dir>/<MATERIAL>.tb`; a missing one is an error, because
// solving it on the spot would hide a broken job order and leave the GPU waiting.
// With an empty `dir`, tables of up to 4 men are solved on the CPU instead.
TableLoader default_child_loader(MaterialTables& tables, std::string dir);

// Null if a child table is missing; the reason is printed to stderr.
std::unique_ptr<PawnSweepSetup> build_pawn_sweep(const std::vector<Piece>& extras,
                                                 const TableLoader& load);

// Run the whole solve on CPU threads. Illegal positions get value 0. Slices listed
// after the first `max_slices` in `order` are left unsolved.
std::vector<int16_t> pawn_sweep_host(const PawnSweepSetup& s, int threads,
                                     std::size_t max_slices = SIZE_MAX);

}  // namespace tb
