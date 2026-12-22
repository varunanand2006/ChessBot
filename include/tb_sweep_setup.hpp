// Host-side setup for the device retrograde sweep (Phase 3).
//
// The kernels (tb_sweep_device.hpp) classify the positions and run every pass. The
// host only gathers what they read: the index description and one solved table per
// possible capture, normally loaded from disk because an earlier job made it.
//
// build_sweep_setup() produces that package. sweep_on_host() additionally
// runs the FULL sweep on the host using the CH_HD device functions (Jacobi to a
// fixpoint) — the local Phase 3 gate: its result is diffed against
// solve_sweep_comb with no GPU involved.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "parallel_for.hpp"  // default_threads
#include "tb_comb_index.hpp"
#include "tb_sweep_device.hpp"

namespace tb {

struct SweepSetup {
    std::size_t          N = 0;
    DeviceKingTable      kt{};      // aliases the CombIndex's KingTable storage
    DeviceMaterial       mat{};

    // One capture-exit sub-table per main group. Owns the value storage; the
    // material descriptor is a self-contained POD copy. sub encode uses the MAIN
    // king table (the 462-config table is universal across materials).
    struct HostSub {
        int                  draw = 0;
        std::vector<int16_t> value;
        DeviceMaterial       mat{};
    };
    std::vector<HostSub> subs;      // indexed by group

    // Fill a DeviceSub[num_groups] viewing this setup's sub storage.
    void device_subs(DeviceSub* out) const {
        for (int g = 0; g < mat.num_groups; ++g) {
            out[g].draw  = subs[static_cast<std::size_t>(g)].draw;
            out[g].value = subs[static_cast<std::size_t>(g)].draw
                               ? nullptr : subs[static_cast<std::size_t>(g)].value.data();
            out[g].mat   = subs[static_cast<std::size_t>(g)].mat;
        }
    }
};

// A solved pawnless table (<= 4 men) in CombIndex layout. Fast: solves densely,
// then reorders.
std::vector<int16_t> solve_sub_comb(const std::vector<Piece>& extras);

// Fills `value` with the solved table for a material, laid out by CombIndex
// (pawnless) or PawnIndex. Returns false if the table is not available.
using TableLoader = std::function<bool(const std::vector<Piece>&, std::vector<int16_t>& value)>;

// Gather the capture sub-tables. Without a loader they are solved on the CPU.
// Empty if one is missing or has the wrong size; the reason goes to stderr.
std::optional<SweepSetup> build_sweep_setup(const CombIndex& idx, const TableLoader& load = {});

// sweep_classify for every index, on CPU threads. For the host-side checks: the
// GPU program runs it as a kernel.
std::vector<uint8_t> classify_on_host(const SweepSetup& s, int threads = default_threads());

// The whole solve with the kernel code, on CPU threads (Jacobi ping-pong to a
// fixpoint). Returns value[] aligned with the index; *passes_out gets the iteration
// count if non-null. Used by the tests and by `chess tbsave`.
std::vector<int16_t> sweep_on_host(const SweepSetup& s, int threads = default_threads(),
                                   int* passes_out = nullptr);

}  // namespace tb
