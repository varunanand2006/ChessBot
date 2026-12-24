# Command reference

The full set of build, test, benchmark, and CLI commands. The quick-start subset
is in the top-level [`../README.md`](../README.md); this is the exhaustive list.

## Build

```bash
# Configure + build (Release is the default build type: -O3 -march=native)
cmake -B build
cmake --build build

# Build for another CPU than this one, as the container image does (default: native)
cmake -B build-portable -DCHESS_MARCH=x86-64-v3

# Debug build (UBSan trap mode + assertions — see docs/DESIGN.md, Toolchain)
cmake -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug
```

The CUDA targets build only when a CUDA compiler is present, so the engine and
all host-side tests build and run without a GPU. They are compiled for the RTX 40 series;
newer cards run that too, older ones need e.g. `-DCMAKE_CUDA_ARCHITECTURES=86`. Do not
set 100 or higher with CUDA 12.8 (see [`../cuda/PROFILING.md`](../cuda/PROFILING.md)).

## Test

```bash
# Fast tests only
ctest --test-dir build -LE deep

# Everything, 8 at a time (about 3 minutes)
ctest --test-dir build -j 8
```

## Benchmarks

```bash
./build/benchmarks/bench.exe 3          # move-generation NPS (best-of-N; N defaults to 1)
./build/benchmarks/search_bench.exe     # search throughput (aggregate NPS over a position set)
./build/benchmarks/tb_bench.exe         # tablebase generation baseline (positions/sec, WDL/DTM stats)
./build/benchmarks/tb_work_bench.exe    # share of each sweep pass that was needed (--csv FILE, --check, materials)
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

# Tablebase: solve a small endgame and show it (WDL + deepest-mate FEN)
./build/chess.exe tb R          # KRK; also Q, B, N
./build/chess.exe tb KQKR       # 4-man; also KRKN, etc.

# Dump sample TB positions as CSV (fen,category,signed_dtm) for verification
./build/chess.exe tbdump KQKR 25

# Pawns work in tb and tbdump, up to 4 men (KPKP takes ~2 minutes)
./build/chess.exe tb KPK

# Solve an endgame on the CPU and save it. Practical up to 4 men; with pawns, too.
# Reads smaller tables from CHESS_TB_DIR if that is set, otherwise solves them first.
./build/chess.exe tbsave KQKR tables/KQKR.tb

# Load a saved .tb (e.g. a GPU-generated 5-man table): stats + deepest-mate FENs
# (the deepest win for each side to move), plus a probe if a FEN is given
./build/chess.exe tbload tables/KBNKN.tb
./build/chess.exe tbload tables/KBNKN.tb "<FEN>"
```

### The line protocol behind the web UI

`chess api` reads one request per line and answers each with one line of JSON. It keeps
no game: every request carries the whole position.

| Request | Answer |
|---|---|
| `legal <FEN>` | `stm`, `check`, `status` (`normal`, `checkmate`, `stalemate`), `eval_cp` (White's view), `tb` (`wdl` and `dtm` for the side to move, or null), and every legal move with the position after it |
| `go <depth> <FEN>` | `bestmove`, `cp` (White's view), `mate` (in moves, 0 if none), `nodes`, `depth` |
| `quit` | ends the program |

Every answer has `ok`; if it is false, `error` says why.

```bash
echo "go 5 4k3/8/8/8/3q4/8/8/3RK3 w - - 0 1" | ./build/chess.exe api
```

## Settings

Environment variables:

| Variable | Read by | Meaning |
|---|---|---|
| `CHESS_TB_DIR` | `chess`, GPU programs | Folder with saved `.tb` files. Turns on tablebase use in `search`, `play` and `api`; for the solvers it is where smaller tables come from. |
| `CHESS_TB_OUT` | GPU programs | File to save the solved table to |
| `CHESS_TB_VERIFY` | GPU programs | `0` skips the CPU check of tables up to 4 men |
| `CHESS_TB_THREADS` | `chess tbsave` | Number of CPU threads (default: all, at most 8) |
| `CHESS` | `web/server.py` | Path to the `chess` program (default: the one in `build/`) |
| `PORT` | `web/server.py` | Port of the web UI (default 8000) |

The cluster's own settings (`TB_...`) are listed in `cloud/slurm/tb_start.py`, and the
ones you are likely to change are variables in `cloud/terraform-slurm/variables.tf`.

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
python tools/verify_tablebase.py --csv KRPKR_dump.csv
```

## Many tables with Slurm

See [`../cloud/slurm/README.md`](../cloud/slurm/README.md).

## Tablebase tests

Most tests check small tables by default and take an argument for more: `slow` for 4
men, `dup` for identical pieces. Except where marked MANUAL, `ctest` runs these too.

```bash
./build/tests/test_tb_index.exe             # dense index; also slow, dup
./build/tests/test_tb_solve.exe             # the two dense solvers agree; also slow, dup
./build/tests/test_combinatorial.exe        # rank/unrank number system
./build/tests/test_tb_king_table.exe        # 462 canonical king-pair table
./build/tests/test_tb_comb_index.exe        # comb encode/decode (fast 3-man)
./build/tests/test_tb_comb_index.exe slow   # + 4-man, duplicate pieces, 5-man
./build/tests/test_tb_comb_solve.exe        # memoryless sweep == dense (3-man)
./build/tests/test_tb_comb_solve.exe dup    # the same with identical pieces
./build/tests/test_tb_comb_solve.exe slow   # MANUAL: 4-man KQKR, ~10 min
./build/tests/test_tb_disk.exe              # saving, loading, damaged files
./build/tests/test_tb_probe.exe             # probing from the search

# Pawns
./build/tests/test_tb_pawn_index.exe        # every KPK position has one index; also slow
./build/tests/test_tb_pawn_solve.exe        # KPK == an independent solver
./build/tests/test_tb_pawn_sweep.exe        # the GPU code, run on the CPU: KPK
./build/tests/test_tb_pawn_sweep.exe KPKR   # one 4-man table; also KPPK, KPKP

# The rest of the GPU code, run on the CPU
./build/tests/test_movegen_device.exe       # move generation; also slow
./build/tests/test_tb_comb_index_device.exe # index; also slow
./build/tests/test_tb_sweep_device.exe      # KRK and KQK; also dup
./build/tests/test_tb_sweep_device.exe slow # MANUAL: KQKR, tens of minutes
```

## CUDA

```bash
# Build the CUDA targets (requires nvcc) and run the checks on the GPU
cmake --build build
ctest --test-dir build -R '^cuda_'
# The same on a rented GPU, plus timings: see cloud/README.md
bash cloud/gpu_test.sh
# Profiling harness (needs a GPU; DRAM counters need a counter-enabled host)
./cuda/profile.sh
```

See [`../cuda/PROFILING.md`](../cuda/PROFILING.md) for the results and the optimization log.

## External verification (needs network + curl)

```bash
# Verify generated tables against the Lichess (Gaviota DTM) tablebase API
python tools/verify_tablebase.py 25 KQK KRK KQKR
```

The script shells out to `curl` because Python's SSL trust store is misconfigured
in the development environment.

## Regenerating the evaluation tables

```bash
# One-off: regenerate src/eval_tables.inc from the Python Texel constants
python archive/python-engine/gen_eval_tables.py > src/eval_tables.inc
```
