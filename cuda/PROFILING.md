# GPU performance: results and profiling

What the sweep kernel achieves on real hardware, how it got there, and how to profile it.
Every change had to keep the result bit-exact against the CPU solver
(`cuda_sweep_check`). Numbers such as #2 refer to the plan written
beforehand: [`profiling-plan.md`](../archive/cuda-port/profiling-plan.md).

## Results — measured on an RTX 4090 (sm_89, CUDA 12.8), 2026-08-07

Solving KQKR (all 3,494,568 comb positions, to mate-in-35), 65 Jacobi passes,
each optimization re-gated bit-exact vs `solve_sweep_comb`:

| Kernel (cumulative) | Time | ms/pass | Mpos/s | vs naive |
|---|---:|---:|---:|---:|
| naive port | 9,872 ms | 151.9 | 23.0 | 1.0× |
| + fuse legality filter into the sweep (#1) | 9,416 ms | 144.9 | 24.1 | 1.05× |
| + O(1) small-k device binom (#3, arithmetic) | 3,057 ms | 47.0 | 74.3 | 3.23× |
| + free-square bitmask, no `empty[64]` (#2) | 575 ms | 8.85 | 394.8 | 17.2× |

- vs CPU: ≈1,096× faster than the same memoryless sweep on CPU (~630 s single-
  thread), and ~9.4× faster than the CPU's materialized solver (~5.4 s) at
  near-zero memory. (CPU is single-thread on a different host — impl-to-impl, not
  same-silicon.) KRK end-to-end: 53.9 → 7.1 ms.
- The priority order was wrong: candidate #1 (the predicted "biggest occupancy
  win" by static analysis) gave only 1.05×, while candidate #2 (`empty[64]`→bitmask,
  ranked minor) gave 5.3×. That change removed both a 256 B/thread stack array and the
  O(ne) coord scans; without hardware counters their shares can't be separated.

### RTX 5090 (CUDA 12.8, RunPod), 2026-12-23

`cloud/gpu_test.sh KRPKR`: 20 tables on one card. 19 are byte-identical to known
tables; KRPKR had none to compare with, and 42 of 42 sampled positions match Lichess.
"Job" is the whole process: loading smaller tables, solving, writing the file.

| Table | Positions | Passes | 4090 solve | 5090 solve | 5090 job |
|---|---:|---:|---:|---:|---:|
| KQKR | 3,494,568 | 65 | 575 ms | 347 ms | 0.9 s |
| KQRKR | 209,674,080 | 37 | 22.6 s | 14.6 s | 16.1 s |
| KRNKR | 209,674,080 | 66 | 34.5 s | 21.5 s | 23.9 s |
| KRBKR | 209,674,080 | 118 | 64.7 s | 40.6 s | 42.9 s |
| KRRKR | 104,837,040 | 59 | - | 10.6 s | 11.6 s |
| KRPKR | 634,556,160 | 1,258 (over 24 slices) | - | 33.4 s | 39.4 s |

- Classifying a 209.7 M position table takes 57-64 ms on the 5090. On one CPU thread of
  the dev PC it took 185 s for KQRKR, and it was most of each job.
- **Do not compile the sweep natively for architecture 100 or 120 with nvcc 12.8.** KRK
  crashed on an out-of-range read: after a king move `by_color` was updated and `by_type`
  was not. It is probably a compiler bug: the same code is correct with the optimizer
  turned down (`-Xcicc -O1`) or through the compute_89 front end, but the cause is not
  proven. KQKR, same card, all bit-exact:

  | Build | KQKR |
  |---|---:|
  | `-gencode arch=compute_89,code=sm_120` (used by `gpu_test.sh`) | 347 ms |
  | architecture 89, translated by the driver (CMake default) | 348 ms |
  | architecture 120 with `-Xcicc -O1` | 940 ms |

### Phase 5 — the optimized sweep at full 5-man scale, all 28 distinct materials (2026-08-07/08)

The same kernel run on the real target: every distinct-piece pawnless 5-man
material — 28 in all, 209,674,080 comb positions each, on the RTX 4090. Each was
solved then checked against the Lichess (Gaviota DTM) API. 28/28 materials pass,
896/896 sample positions match, zero mismatches. Depth mate-in-5 to mate-in-107.

| material | mate-in | passes | solve (s) | Lichess |
|---|---:|---:|---:|:---:|
| KBN vs KN | 107 | 154 | 68.6 | 32/32 |
| KRB vs KQ | 70 | 91 | 60.8 | 32/32 |
| KRN vs KQ | 69 | 97 | 63.9 | 32/32 |
| KQR vs KQ | 67 | 123 | 84.8 | 32/32 |
| KRB vs KR | 65 | 118 | 64.7 | 32/32 |
| KBN vs KQ | 53 | 91 | 59.7 | 32/32 |
| KQN vs KQ | 41 | 71 | 46.1 | 32/32 |
| KQN vs KR | 41 | 55 | 33.1 | 32/32 |
| KRN vs KR | 41 | 66 | 34.5 | 32/32 |
| KBN vs KR | 41 | 26 | 13.4 | 32/32 |
| KQR vs KN | 40 | 19 | 11.7 | 32/32 |
| KQB vs KR | 40 | 41 | 25.2 | 32/32 |
| KRB vs KN | 40 | 53 | 28.9 | 32/32 |
| KBN vs KB | 39 | 36 | 16.9 | 32/32 |
| KRN vs KN | 37 | 61 | 29.9 | 32/32 |
| KQR vs KR | 34 | 37 | 22.6 | 32/32 |
| KQB vs KQ | 33 | 61 | 40.6 | 32/32 |
| KRN vs KB | 31 | 55 | 28.7 | 32/32 |
| KRB vs KB | 30 | 55 | 29.0 | 32/32 |
| KRBN vs K | 29 | 23 | 12.7 | 32/32 |
| KQR vs KB | 29 | 21 | 12.9 | 32/32 |
| KQB vs KN | 21 | 23 | 13.7 | 32/32 |
| KQN vs KN | 21 | 27 | 15.0 | 32/32 |
| KQB vs KB | 17 | 25 | 14.6 | 32/32 |
| KQN vs KB | 17 | 29 | 16.9 | 32/32 |
| KQBN vs K | 7 | 15 | 9.8 | 32/32 |
| KQRB vs K | 5 | 11 | 7.3 | 32/32 |
| KQRN vs K | 5 | 11 | 7.2 | 32/32 |

- **"solve (s)" is GPU kernel time, not job time.** Each job took about 8-10
  minutes, because one CPU thread classified all 209.7 M positions before the first
  pass (185 s for KQRKR on a desktop CPU, longer on the rented box). The kernel
  `k_classify` now does that step and captures are read from disk, so a whole KQRKR job
  takes 16.1 s on an RTX 5090 (table above).
- Total GPU solve time 873 s (~14.5 min) for all 28. Solve time tracks mate
  depth (Jacobi pass count), not table size — every material is the same
  209,674,080 positions. Deepest is KBN vs KN mate-in-107 (213 plies), among the
  deepest pawnless 5-man endings known; matched to Gaviota exactly.
- **Validated vs the Lichess (Gaviota DTM) API:** category + signed DTM on a
  30-position spread + each table's two deepest mates. The full memoryless CPU
  oracle (~15–20 h per material) is not run; correctness rests on the bit-exact
  ≤4-man device gates (same kernels, larger N) + this external sample oracle.
- Per-material throughput ≈ 315–395 Mpos/s (holds at 60× the KQKR positions). Host
  setup, before it moved to the GPU: ~96 s/material (classify 209M + three ≤4-man capture sub-tables via the
  dense-solve-then-remap `solve_sub_comb`, not the ~10-min-each memoryless solver).
  Device footprint ≈ 1.07 GB (two 419 MB int16 buffers + 209 MB state).

### nsys breakdown (no HW counters needed — this part works on RunPod)

- `k_sweep_pass` = 100% of GPU time (577.9 ms / 65 launches, 8.89 ms/pass,
  ±2%). `cudaLaunchKernel` 2.7 ms total, `cudaMemset` 0.11 ms, GPU memcpy 1.8 ms,
  so per-pass host/launch/copy/sync overhead is ~0.5%. "Check convergence every
  K passes" would save ~nothing; the kernel is the cost.
- Uniform 8.89 ms/pass even late in convergence ⇒ every pass recomputes all
  `SW_SOLVE` nodes regardless of whether they've settled. The remaining
  algorithmic lever is a frontier work-list (re-process only nodes whose
  successors changed) — a redesign, not a tweak. `tb_work_bench` counts what it could
  save at most: 7.3× fewer updates on KQKR, 15.6× on KBNK, 21.8× on KRKN.
- The streamed buffers use only ≈ 2 GB/s of the 1,008 GB/s peak (0.2%). That is a lower
  bound: it leaves out the scattered child lookups, sub-table reads and attack tables.
  Large gains from cheaper arithmetic and a smaller stack suggest the kernel is limited
  by compute, but memory latency is not ruled out without hardware counters.

### The one metric we couldn't capture

The true `dram__throughput` % — the metric this work originally targeted — needs Nsight
Compute counters. RunPod runs pods as non-privileged containers, so `ncu`
returns `ERR_NVGPUCTRPERM` (counter access needs host-level CAP_SYS_ADMIN /
the `NVreg_RestrictProfilingToAdminUsers=0` driver flag, unfixable from inside).
nsys tracing works; the counter-based per-warp/occupancy/bandwidth numbers need a
counter-enabled host (bare-metal or a provider that grants it). On such a host,
`cuda/profile.sh` measures them and the next section says how to read them.

## How to read an Nsight profile

| Nsight signal | Meaning | Action |
|---|---|---|
| `dram__throughput` high (>70% peak) | already bandwidth-bound, near peak | done — report it; little left to win |
| `dram__throughput` low + `sm__throughput` low | latency/occupancy bound | raise occupancy: less memory and fewer registers per thread |
| `sm__throughput` high, `dram` low | compute-bound (unexpected here) | cut per-thread work |
| `warps_active` low + high `registers_per_thread` | register pressure caps occupancy | shrink the per-thread footprint |
| `thread_inst..ratio` << 1.0 | warp divergence | work only on positions that can still change |

## Considered and rejected

- **Zero-copy (mapped) memory for the `changed` flag.** Tempting — it removes the
  per-pass `cudaMemset` + 4-byte `cudaMemcpy`. Rejected because it conflicts with
  the `atomicOr(changed, 1)` convergence write: mapping the flag into host memory
  turns every changing thread's atomic into an atomic *over PCIe to system
  memory*, so on early/busy passes we'd pay thousands-to-millions of PCIe atomic
  transactions per pass — an unbounded cost — to save one tiny bounded copy. The
  synchronous wait is unchanged either way (`cudaDeviceSynchronize()` still
  required before reading the flag), and the flag is entirely off the target
  `dram__throughput` metric (that's per-kernel device bandwidth). If per-pass host
  overhead ever *did* matter, the right fix is the opposite direction — keep the
  flag in fast device memory and check convergence only every K passes (amortize
  the sync), not push the hot atomic across the bus.

## Profiling on a rented GPU

```bash
cmake -B build && cmake --build build --target cuda_sweep_check
cuda/profile.sh KQKR                 # own numbers, Nsight metrics, full report
./build/cuda/cuda_sweep_check KQKR   # after a change: must still PASS
```

Record absolute numbers (GB/s, ms, Mpos/s), not percentage speedups.
