# Command reference

The full set of build, test, benchmark, and CLI commands. The quick-start subset
is in the top-level [`../README.md`](../README.md); this is the exhaustive list.

## Build

```bash
# Configure + build (Release is the default build type: -O3 -march=native)
cmake -B build
cmake --build build

# Debug build (UBSan trap mode + assertions — see docs/DESIGN.md, Toolchain)
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug
```

The CUDA targets build only when a CUDA compiler is present, so the engine and
all host-side tests build and run without a GPU.

## Test

```bash
# Fast test suite (excludes the ~28s deep perft)
ctest --test-dir build -E perft_deep

# Everything, including deep perft
ctest --test-dir build
```

## Benchmarks

```bash
./build/benchmarks/bench.exe 3          # move-generation NPS (best-of-N; N defaults to 1)
./build/benchmarks/search_bench.exe     # search throughput (aggregate NPS over a position set)
./build/benchmarks/tb_bench.exe         # tablebase generation baseline (positions/sec, WDL/DTM stats)
./build/benchmarks/tb_probe_bench.exe   # TB-probing node-count reduction (heuristic vs TB-probing search)
```

## Engine CLI (`chess.exe`)

```bash
# Perft / divide debugging
./build/chess.exe perft  6
./build/chess.exe divide 5 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

# Search: best move for a position (prints per-depth line + nodes/NPS)
./build/chess.exe search 6                              # startpos, depth 6
./build/chess.exe search 5 "4k3/8/8/8/3q4/8/8/3RK3 w - - 0 1"

# Play a game vs the engine (you are White). Optional depth + FEN.
./build/chess.exe play 4

# Tablebase: inspect a 3-man endgame (WDL + deepest-mate FEN)
./build/chess.exe tb R          # KRK; also Q, B, N
./build/chess.exe tb KQKR       # 4-man; also KRKN, etc.

# Dump sample TB positions as CSV (fen,category,signed_dtm) for verification
./build/chess.exe tbdump KQKR 25

# Pawns work in tb and tbdump, up to 4 men (KPKP takes ~2 minutes)
./build/chess.exe tb KPK

# Load a saved .tb (e.g. a GPU-generated 5-man table): stats + deepest-mate FENs
# (the deepest win for each side to move), plus a probe if a FEN is given
./build/chess.exe tbload tables/KBNKN.tb
./build/chess.exe tbload tables/KBNKN.tb "<FEN>"
```

## Use saved tables in the engine

```bash
# Works for search, play, api and the web UI. Files are mapped into memory, so only
# the parts that are used get loaded. KRKQ positions use KQKR.tb.
CHESS_TB_DIR=tables ./build/chess.exe search 6 "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"

# Check 3000 random positions of every table in a folder: each must be worth the
# best of its moves. Moves that lead to a missing table are skipped and counted.
./build/tests/test_tb_probe.exe tables 3000
```

## Pawn endgames on the GPU (needs CUDA)

```bash
cmake --build build --target cuda_sweep_check cuda_pawn_sweep

# Self-check: KPK on the GPU must equal the CPU solver
./build/cuda/cuda_pawn_sweep KPK

# Both programs read smaller tables from CHESS_TB_DIR and save to CHESS_TB_OUT.
# CHESS_TB_VERIFY=0 skips the CPU check of tables up to 4 men.
CHESS_TB_DIR=tables CHESS_TB_OUT=tables/KQKR.tb ./build/cuda/cuda_sweep_check KQKR

# KRPKR needs 11 smaller tables in CHESS_TB_DIR. List them in a valid order:
python cloud/slurm/tb_graph.py KRPKR
CHESS_TB_DIR=tables CHESS_TB_OUT=tables/KRPKR.tb ./build/cuda/cuda_pawn_sweep KRPKR
python python/verify_tablebase.py --csv KRPKR_dump.csv
```

## Many tables with Slurm

See [cloud/slurm/README.md](../cloud/slurm/README.md).

## Tablebase tests

```bash
./build/tests/test_combinatorial.exe        # rank/unrank number system
./build/tests/test_tb_king_table.exe        # 462 canonical king-pair table
./build/tests/test_tb_comb_index.exe        # comb encode/decode (fast 3-man)
./build/tests/test_tb_comb_index.exe slow   # + 4-man, duplicate pieces, 5-man
./build/tests/test_tb_comb_solve.exe        # memoryless sweep == dense (3-man)
./build/tests/test_tb_comb_solve.exe slow   # MANUAL: 4-man KQKR, ~10 min
```

## CUDA

```bash
# Build the CUDA targets (requires nvcc) and run the on-GPU gates
cmake --build build
# Profiling harness (needs a GPU; DRAM counters need a counter-enabled host)
./cuda/profile.sh
```

See [`../cuda/ROADMAP.md`](../cuda/ROADMAP.md) for the phase-by-phase gates and
[`../cuda/PROFILING.md`](../cuda/PROFILING.md) for the optimization log.

## External verification (needs network + curl)

```bash
# Verify generated tables against the Lichess (Gaviota DTM) tablebase API
python python/verify_tablebase.py 25 KQK KRK KQKR
```

The script shells out to `curl` because Python's SSL trust store is misconfigured
in the development environment.

## Regenerating the evaluation tables

```bash
# One-off: regenerate src/eval_tables.inc from the Python Texel constants
python python/gen_eval_tables.py > src/eval_tables.inc
```

## Cloud (multi-GPU generation)

See [`../cloud/README.md`](../cloud/README.md) for the Terraform + Docker +
fan-out pipeline that generates all 28 tables on rented GPUs and streams them to
S3.
