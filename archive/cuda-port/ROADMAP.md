# CUDA Port Roadmap — GPU retrograde tablebase sweep

> **Archived.** This is the log kept during the GPU port in August 2026, and its "next"
> and "pending" are from then. Everything in it was finished, and pawns, identical pieces
> and saved tables came later. For the current state see
> [`docs/DESIGN.md`](../../docs/DESIGN.md) and
> [`cuda/PROFILING.md`](../../cuda/PROFILING.md).

**Goal:** run the endgame-tablebase retrograde sweep on the GPU. The kernel is the
CPU `solve_sweep_comb` inner loop, parallelized one thread per position, iterated
to convergence. Target metric = achieved memory bandwidth (Nsight Compute),
since it's a bandwidth-bound dense sweep.

**Guiding rule:** the CPU `CombIndex` + `solve_sweep_comb` is a bit-exact
oracle. Every device step is diffed against it before moving on — never trust a
device result that doesn't match the host.

---

## Phases (each has a gate that must pass before the next)

**Phase 0 — Scaffold** *(local, no GPU)* — built (local half done; on-box gate pending a GPU)
Create `/cuda`, add guarded CUDA to CMake (CPU-only build still works with no
toolkit), a `CH_HD` macro (`__host__ __device__` under nvcc, empty otherwise) so
shared headers compile for both, a hello-kernel + a device↔host equality harness.
**Gate:** builds and runs on the rented box.

- Files: `include/cuda_compat.hpp` (CH_HD macro), `cuda/hello.cu` (hello kernel +
  device↔host bit-exact equality harness over a CH_HD `mix64`), `cuda/CMakeLists.txt`,
  and the guarded `check_language(CUDA)` block at the bottom of the top-level
  `CMakeLists.txt`.
- **Local half verified:** with no CUDA toolkit, cmake prints "No CUDA compiler
  found; skipping cuda/" and the CPU build + all 19 fast tests pass unchanged.
  The `cuda/` targets only exist when nvcc is present, so the laptop build is
  byte-for-byte what it was.
- **On the rented box (the actual Phase 0 gate):**
  ```bash
  cmake -B build                       # now prints "CUDA compiler found ... arch(s): 89"
  cmake --build build --target cuda_hello
  ./build/cuda/cuda_hello              # prints device + peak GB/s, then PASS
  ctest --test-dir build -R cuda_hello # same, as the gate
  ncu --set full ./build/cuda/cuda_hello   # confirms profiling counters (ERR_NVGPUCTRPERM => bad host)
  ```
  Exit 0 / "PASS: host == device on all 1048576 values (CH_HD verified)" is the
  gate. The default is architecture 89 (RTX 4090); see `PROFILING.md` for the 5090.

**Phase 1 — Index primitives** — 1a done (local); 1b written (on-box gate); 1c next
Port `combinatorial` (binom → shrunk `__constant__`, rank/unrank as `CH_HD`), D4
transforms, king table → device arrays.
**Gate:** device decode/encode == host `CombIndex` on a batch of indices.

- **1a — annotate primitives** (done, locally gated). `combinatorial.hpp`
  (`binom`/`rank_combination`/`unrank_combination`) and `tb_symmetry.hpp`
  (`transform_square`) now carry `CH_HD`. Since `CH_HD` is empty on the host,
  the CPU build + all 17 fast tests pass unchanged — the local gate for "the
  annotation didn't perturb host code."
- **1b — device primitives harness** (written; gate runs on the box).
  `cuda/index_check.cu` runs `binom` (whole 0..64 triangle), `rank`/`unrank`
  round-trip over a grid of (n,k), and the D4 table on the device, diffing
  bit-exact against the host. ctest `cuda_index_check`. Compiles only where nvcc
  exists. Binom table + D4 stay constexpr namespace arrays for now; the
  `__constant__` shrink (checklist item 2) is a Phase 4 perf change, not needed
  for correctness.
- **1c — device CombIndex** (done local; device half on the box). The device
  port artifact is `include/tb_comb_index_device.hpp`: POD `DeviceKingTable` /
  `DeviceMaterial` + CH_HD `comb_encode`/`comb_decode`, a line-for-line mirror of
  `CombIndex::encode`/`decode` with no std::vector / no position.hpp (lean device
  TU). `CombIndex::fill_device()` builds the descriptors from the KingTable's raw
  arrays (new `id_data()`/`transform_data()`/`canon_pair_data()` accessors).
  - **Local gate (no GPU), passing:** `tests/test_tb_comb_index_device.cpp` runs
    the CH_HD mirror on the host and diffs it against `CombIndex` in both
    directions. Exhaustive: KRK/KQK full + all 3,494,568 KQKR + all
    1,747,284 KRRK (duplicate pieces) match exactly (`slow`, ~8s). ctest
    `tb_comb_index_device` (fast: full 3-man + sampled 4-man).
  - **Device gate (on the box):** `cuda/comb_index_check.cu` uploads the
    descriptors, runs the same functions in a kernel over the whole space, diffs
    device output vs host `CombIndex`. ctest `cuda_comb_index_check`. So
    host-mirror==CombIndex is proven on CPU and device==host-mirror is the only
    thing the GPU must confirm.
  - Kept the `int empty[64]` form (mirror host exactly for a clean diff); the
    bitmask+popcount rewrite (checklist item 1) is deferred to Phase 4.

**Phase 2 — Move generation + make/unmake** — done local; device half on the box
Magic sliders + attack tables → `__constant__`; `Position`/`MoveList` device-side.
This is the largest, most divergent piece.
**Gate:** device legal-move sets == host (device perft-style check).

- **2a — sliders** (done). `include/slider_device.hpp`: POD `DeviceMagic`/
  `DeviceSliders` + CH_HD `rook/bishop/queen_attacks_dev` (multiply-shift, the
  reason we chose magics over PEXT). Magic SEARCH stays on host;
  `slider::get_device_sliders()` exports the built tables for upload. Device gate
  `cuda/slider_check.cu` (device attacks == host over random occupancies).
- **2b/2c — movegen + make/unmake** (done local). `include/movegen_device.hpp`:
  CH_HD mirror of movegen.cpp + position.cpp make/unmake, over `Position` +
  `DeviceSliders`. Two deliberate diffs: no Zobrist (sweep reads only
  bitboards) and free helpers instead of capturing lambdas. Needed CH_HD on the
  small constexpr helpers in `types.hpp`/`move.hpp`/`attacks.hpp` + a device bit
  header `include/bitboard_device.hpp` (`__popcll`/`__ffsll` under `__CUDA_ARCH__`,
  `std::` on host). All empty on host → CPU build + 17 fast tests unchanged.
  - **Local gate (no GPU), passing:** `tests/test_movegen_device.cpp` runs the
    CH_HD generator on the host and diffs its legal set against
    `movegen::generate_legal` at every node of the standard perft trees
    (startpos/Kiwipete/pos3/4/5 — castling, en passant, promotions) + a pawnless
    KRKR endgame: 980,664 nodes, zero divergence (`slow`; fast tier 37,504).
    ctest `movegen_device`.
  - **Device gate (on the box):** `cuda/movegen_check.cu` runs the same generator
    in a kernel over CombIndex-decoded positions (KRK/KQK full, KQKR sampled) and
    diffs an order-independent move-set signature vs host. ctest
    `cuda_movegen_check`.
- **Deferred to Phase 4 (perf, not correctness):** attack/magic tables →
  `__constant__`; `int empty[64]`→bitmask; block size / register pressure of the
  make→king-safety→unmake filter (the flagged divergence risk) — all Nsight-driven.

**Phase 3 — The sweep kernel** — done, validated on RTX 4090: KQKR all 3,494,568 positions bit-exact vs `solve_sweep_comb`, mate-in-35
Classify kernel (pass 0) + update kernel (one pass) + host driver loop with a
global convergence flag; ping-pong `int16[N]` value buffers.
**Gate:** final device table is bit-exact to `solve_sweep_comb` — KQKR, all
2,467,122 positions, mate-in-35.

- **Design realized:** classification (pass 0) + capture sub-tables are solved
  once on the host (`tb_sweep_setup.{hpp,cpp}`, mirroring solve_sweep_comb's pass
  0 + sub build) and uploaded; the device runs only the per-node update
  (`include/tb_sweep_device.hpp`, the CH_HD `sweep_update` = the kernel body).
  Ping-pong Jacobi (not the CPU's in-place Gauss-Seidel) — same unique DTM
  fixpoint, different pass count; global `changed` flag drives host convergence.
  Capture sub-tables use the CombIndex layout (reuse `comb_encode`), not the
  dense Index — DTM is identical (test_tb_comb_solve), so no dense-indexer port.
- **Local gate (no GPU), passing for 3-man:** `tests/test_tb_sweep_device.cpp`
  runs the device update Jacobi-to-fixpoint on the host (`sweep_on_host`)
  and diffs vs `solve_sweep_comb` at every index — KRK (57,288, 33 passes) and
  KQK (57,288, 21 passes) exact. ctest `tb_sweep_device`. This is a real
  cross-check: Jacobi vs Gauss-Seidel, device movegen, comb-layout subs.
  - **KQKR (4-man, the capture-value path) is `slow`/manual** — host Jacobi over
    3.49M positions is ~tens of minutes (the reason the real run is the GPU);
    validated separately. KRK/KQK captures only exit to draws, so KQKR is what
    exercises non-draw capture sub-tables.
- **Device gate + the kernel itself:** `cuda/sweep_check.cu` — the ping-pong
  sweep kernel (one thread/position) + host convergence loop, diffed bit-exact vs
  `solve_sweep_comb`. Default KQKR (all 2,467,122, mate-in-35); KRK/KQK for a
  smoke run. Prints passes + wall time. ctest `cuda_sweep_check KRK` (fast); KQKR
  run explicitly on the box. This is the kernel Phase 4 profiles.

**Phase 4 — Profile + optimize** — done on RTX 4090: 17.2× kernel speedup, KQKR 9,872 → 575 ms, all steps bit-exact. Full numbers in `PROFILING.md`.
Applied + measured (each re-gated bit-exact): (1) fuse legality filter → 1.05×;
(3) O(1) small-k device binom → 3.23× cumulative; (2) `int empty[64]` → `uint64_t`
bitmask → 17.2× cumulative (5.3× from this alone — the biggest lever, opposite
of the static-analysis priority order). ≈1,096× vs the CPU memoryless baseline
(~630 s). nsys: kernel is 100% of GPU time, still compute-bound on movegen (value
BW ~2 GB/s of 1,008 peak). The true `dram__throughput` % was not captured —
RunPod locks `ncu` counters (`ERR_NVGPUCTRPERM`); needs a counter-enabled host.
Remaining lever: a frontier work-list (skip settled nodes; every pass currently
recomputes all live nodes). `int empty[64]`→bitmask done; work-list is future.

- **What was prepped locally** (Phase 4 has no host-verifiable half — it's
  measurement): `cuda/sweep_check.cu` now reports the target metric itself
  (value-buffer bandwidth as a lower bound + % of the card's theoretical peak,
  positions/sec, ms/pass). `cuda/profile.sh` runs the harness self-report +
  targeted `ncu` metrics (dram %, occupancy, warp efficiency, regs/thread) + a
  full `ncu --set full` report. `cuda/PROFILING.md` is the decision loop: read
  Nsight → pick the matching candidate → apply → re-gate (bit-exact) → re-measure.
- **Candidate order (static analysis, confirm with Nsight):** (1) fuse the
  legality filter into the sweep to drop the redundant 2nd MoveList (~1 KB/thread
  is the biggest footprint — bigger than empty[64]); (2) `int empty[64]` →
  bitmask+popcount; (3) small tables → `__constant__`, large magic tables →
  global `__restrict__`/`__ldg`; (4) live-node work-list for divergence; (5) L2
  for the irreducible child-read gather. Each is host-oracle-gateable via the
  existing `test_*_device` gates before it ever runs on the GPU.
- **Gate:** GPU KQKR wall time + achieved DRAM bandwidth (% peak) vs the CPU
  baseline (~10.5 min single-thread memoryless). Absolute numbers only.

**Phase 5 — Scale — done (2026-08-07/08, RTX 4090)**
Solved all 28 distinct-piece pawnless 5-man materials to completion —
209,674,080 comb positions each, 28/28 verified vs the Lichess (Gaviota DTM) API
(896/896 sample positions, zero mismatches). Depth mate-in-5 to mate-in-107 (KBN
vs KN); total GPU solve 873 s. The full memoryless CPU oracle (~15–20 h per
material) is skipped at 5-man in favour of the bit-exact ≤4-man device gates (same
kernels) + an external sample oracle; capture sub-tables build in seconds via
`solve_sub_comb` (dense solve + comb-key remap). Full per-material table:
PROFILING.md. Next: persist a GPU 5-man to disk + a `tb_probe` loader so the engine
can actually use it; identical-piece materials are supported in
`sweep_update` (count-based capture detection, host-gated) but not yet run on a GPU.

---

## Device design (fixed decisions)

- **One thread per position**, ping-pong buffers (read old → write new, swap each
  pass) — clean Jacobi iteration, no races.
- **Convergence:** global `changed` atomic flag, read by host each pass.
- **Read-only device data** (`__constant__`/global): D4 (512 B), shrunk binom
  (~4 KB), king table (4096 + 4096 + 462), magic + attack tables, per-material
  group layout, and **host-solved capture sub-table values** (the dense solver
  stays on the host; the kernel only probes uploaded results).
- **Main risk:** `generate_legal`'s make→king-safety→unmake per move is heavy and
  divergent (variable move counts, `Position` register pressure). Nsight decides
  whether to compact live nodes / simplify the legality test.

## Workflow (laptop is Intel = no local CUDA run)

`edit .cu locally → git push → ssh rented box → git pull → cmake+nvcc build →
run → ncu --set full → commit Nsight report → terminate instance.`
First thing on the box: `ncu` a hello-kernel to confirm profiling-counter access.
Budget **~5–12 GPU-hours ≈ $3–10**.
