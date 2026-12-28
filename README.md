# Chess endgame solver (CUDA) and engine (C++)

A GPU solver that has computed perfect play for **every chess endgame with up to 5
pieces**, and the C++20 chess engine that uses the results. That is 145 tables covering
26.2 billion legal positions, with zero mismatches against the CPU solver or Lichess.

| | |
|---|---|
| **Kernel tuning** | 9,872 ms to 575 ms on the same RTX 4090, bit-exact after every step |
| **Throughput** | 538 million positions/s on an RTX 5090 (KQR vs. KR) |
| **Scale** | 125 tables in 12 minutes on four RTX 5090s, for about $1 of GPU time |
| **Checked** | 35 tables byte-identical to the CPU solver's; 1,748 of 1,748 samples from the other 110 match Lichess |
| **Infrastructure** | A Slurm cluster that rents GPUs when jobs are ready and returns them when idle |

Built with C++20, CUDA, CMake, Slurm, Terraform, Docker and S3.

[GPU solver](#endgame-tablebases-on-the-gpu) ·
[Open question](#open-question-most-of-the-sweep-is-unnecessary) ·
[Engine](#how-the-engine-plays) ·
[Play against it](#play-against-it) ·
[Build and test](#build-test-benchmark) ·
[Endgame findings](FINDINGS.md)

## Endgame tablebases on the GPU

A tablebase is a solved database of every position in a given material (say, rook
and bishop vs. rook): for each one it stores the game-theoretic result and how
many moves the mate takes under perfect play. They're built by **retrograde
analysis** — start from checkmates and work backwards, repeatedly, until every
position's value stops changing.

That backwards sweep is a great GPU workload: the same simple update applied to
hundreds of millions of positions in parallel, iterated to convergence. This
project builds it up in verified stages.

**Indexing.** Every position maps to a dense integer and back. A naive scheme
would need `64⁵` slots and explode at 5 pieces, so the index uses the
**combinatorial number system** plus an 8-fold board-symmetry table — squeezing
a 5-piece material without pawns down to at most ~210 million indices. Pawns only
move one way, which leaves just the left-right mirror, so those tables reach ~635
million.

**Solving.** One GPU thread per position runs the retrograde update; the whole
table is swept over and over (a Jacobi iteration) until it converges. A CPU
solver computes the tables up to 4 pieces independently and the two are diffed
position-by-position, so the GPU results are trusted before they're ever run at
full scale.

**Pawns.** A capture or promotion leads to another table, with fewer pieces or fewer
pawns, so the tables form a dependency graph and that one is solved first. Within one
table, pawns never move back. The solver therefore works through one pawn arrangement
at a time, most advanced first, and every pawn move leads to something already final.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/kernel-speedup-dark.svg">
  <img src="docs/charts/kernel-speedup-light.svg" alt="Kernel time after each optimization: 9,872 ms, 9,416 ms, 3,057 ms, 575 ms" width="100%">
</picture>

**Optimization, measured on real hardware.** On an RTX 4090 the sweep kernel was
tuned from a naive port at 9,872 ms down to 575 ms on the 4-piece benchmark — a
**17.2× speedup**, each step re-checked for bit-exact correctness. The biggest
single win (5.3×) came from replacing a 256-byte per-thread scratch array with a
single 64-bit bitmask, which also turned linear scans into single popcounts. The
plan written beforehand had ranked that change as minor. Full numbers and the
profiling notes are in
[`cuda/PROFILING.md`](cuda/PROFILING.md).

**Scaling out.** The same dependency graph becomes the Slurm job graph: 145 jobs and
795 links between them. Tables that the most later work depends on go first, and each
starts as soon as its own inputs are ready.

```mermaid
flowchart LR
    T[Terraform] --> C[Slurm controller<br/>145 jobs in dependency order]
    C -->|rents and returns| W[RTX 5090 workers<br/>solve one table each]
    W <-->|smaller tables in,<br/>finished tables out| S[(S3)]
    S --> E[Chess engine]
    S --> V[Checked against the CPU solver<br/>and Lichess]
```

Finished tables are skipped and lost jobs run again. Local tests killed workers and the
controller mid-run, and all 35 tables still came out byte-identical. In the largest run,
the four GPUs were busy 87% of the time.

How it works, what it costs and what stops a forgotten machine:
[`cloud/slurm/README.md`](cloud/slurm/README.md).

| | |
|---|---|
| Tables | 145: every material up to 5 pieces, 61 of them with pawns |
| Positions | 33.6 billion indexed, 26.2 billion legal |
| Largest run | 125 tables in 12 min 6 s on four RTX 5090s |
| Total GPU time | 43 min of RTX 5090 for all 145, transfers included |
| GPU throughput | 538 million positions/s on an RTX 5090, 343 million on an RTX 4090 (KQR vs. KR) |
| GPU vs. CPU | ~9.4× faster than this project's fastest CPU solver, which stores every move and would need tens of GB at 5 pieces; ~1,096× faster than the CPU version of the same low-memory method. Both CPU runs use one thread, on a different machine (RTX 4090, KQ vs. KR) |
| Deepest mate | mate in 127 (KPP vs. KP); mate in 107 without pawns (KBN vs. KN). Both match Lichess |
| Verification | 35 tables byte-identical to the CPU solver's; 1,748/1,748 samples from the other 110 match Lichess |

## Open question: most of the sweep is unnecessary

The solver rechecks every position on every pass, but a position can only change if one
of its moves leads to a position that just changed. Counting those shows how little of
the work is needed:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/work-per-pass-dark.svg">
  <img src="docs/charts/work-per-pass-light.svg" alt="Share of positions that needed rechecking on each pass, for three endgames" width="100%">
</picture>

*Blue is the share of positions that needed rechecking; grey is work done anyway.*

| Endgame | Updates done vs. needed | Values unchanged in an average pass | Lookups that would leave a GPU, on 4 GPUs |
|---|---:|---:|---:|
| KBN vs. K | 15.6× | 98.7% | 14.4% |
| KQ vs. KR | 7.3× | 97.6% | 8.0% |
| KR vs. KN | 21.8× | 99.4% | 12.1% |

These are upper limits. Tracking only the changes (a *frontier*) needs reverse moves,
duplicate removal and scattered memory access, and none of that cost is measured yet.
The next step is to compare sweep, frontier and a hybrid that switches between them,
then split one table across several GPUs and send only the changed values.

Reproduce it in a few seconds, without a GPU:

```bash
./build/benchmarks/tb_work_bench.exe --csv docs/charts/work_per_pass.csv
python tools/plot_work.py
```

## How the engine plays

- ~2000 ELO: material + Texel-tuned piece-square evaluation, iterative-deepening
  alpha-beta search with a transposition table and quiescence.
- Move generator verified by **perft** to exact node counts on the standard
  position set (startpos to depth 6 = 119,060,324 nodes; Kiwipete to depth 5 =
  193,690,690), matching the published reference values.
- ~21 million nodes/sec in move generation, ~3.5 million nodes/sec in full
  alpha-beta search (single thread, `-O3 -march=native`). Reported as absolute
  numbers throughout, never as percentage speedups.

The board is represented with bitboards (one 64-bit word per piece type and
color) for fast move generation; the interesting decisions are in *search* and
*evaluation*, so those are what this section covers.

**Search — how it picks a move.** The engine models the game with **minimax**:
White maximizes a score, Black minimizes it, exploring move sequences to a fixed
depth and evaluating the leaves. On top of that:

- **Alpha-beta pruning** discards branches that provably can't affect the result,
  which (with good move ordering) roughly doubles the depth reachable in a given
  time budget without changing the answer.
- **Move ordering** (most-valuable-victim / least-valuable-attacker for captures,
  plus the best move from the transposition table) tries strong moves first, so
  alpha-beta prunes as early as possible.
- **Quiescence search** extends past the depth limit through capture sequences
  until the position is quiet, which removes the "horizon effect" where the engine
  stops mid-trade and mis-scores the position.
- A **transposition table** keyed by an incrementally-updated **Zobrist hash**
  remembers positions already searched, so a position reached by a different move
  order isn't re-searched from scratch. The same hashes detect threefold
  repetition.
- **Iterative deepening** searches depth 1, then 2, and so on. Each pass seeds the
  next one's move ordering, so searching to depth *N* this way is faster than
  jumping straight to *N*.

**Evaluation — how it scores a position.** Material count plus **piece-square
tables** that reward good squares (knights in the center, rooks on the seventh rank, a
castled king in the middlegame but a central king in the endgame). The table
values were **Texel-tuned**: fit to hundreds of thousands of real positions by
gradient descent rather than set by hand. The full tuning pipeline lives on the
Python side ([`archive/python-engine/README.md`](archive/python-engine/README.md)).

**Endgame tablebases — perfect play, no search.** When the position is one of the
generated tablebases, the engine skips the heuristic entirely and looks up the
exact result — win/draw/loss and distance-to-mate. This both plays perfectly and
prunes hard: in a K+R-vs-K endgame it settles the position in ~170 nodes where the
heuristic search visits ~2 million.

## Play against it

```bash
cmake -B build && cmake --build build     # one-time build (GCC/MinGW + Ninja)
python web/server.py                       # serves the web UI at :8000
```

Open **http://localhost:8000** and play (you are White). The browser UI has a
click-to-move board, a live evaluation bar you can hide, undo/redo, a move list,
a strength slider that sets the engine's search depth, and a FEN box to load any
position and play either side (or watch engine vs engine) — all served by one C++
process behind a ~120-line standard-library Python bridge.

<p align="center"><img src="docs/web-ui.png" alt="Web UI: board, evaluation bar, strength slider and move list" width="720"></p>

To make the engine play **perfect endgames**, point it at a directory of
generated `.tb` tablebase files, with or without pawns — it then probes them instead
of guessing:

```bash
CHESS_TB_DIR=/path/to/tables python web/server.py
```

The UI then shows the exact tablebase result ("White mates in 35") and how many
nodes the engine searched for each move. `chess tbload <MATERIAL>.tb` prints each
table's deepest-mate positions as FENs, ready to paste into the UI.

Prefer the terminal? `./build/chess.exe play 4` plays a game in the console at
depth 4.

## Build, test, benchmark

Toolchain: GCC (MinGW-w64 UCRT) + CMake ≥ 3.20 + Ninja. Release is the default
(`-O3 -march=native`). The CUDA targets build only when a CUDA compiler is
present, so the engine builds and all host-side tests run without a GPU.

```bash
cmake -B build
cmake --build build

# Fast test suite (drop -LE deep for everything, including the deep perft)
ctest --test-dir build -LE deep

# Benchmarks: move-gen NPS, search NPS, tablebase generation
./build/benchmarks/bench.exe 3
./build/benchmarks/search_bench.exe
./build/benchmarks/tb_bench.exe
./build/benchmarks/tb_work_bench.exe       # how much of each pass was needed

# Try the engine directly
./build/chess.exe search 6                 # best move for the start position
./build/chess.exe tb KQKR                  # inspect a generated tablebase
./build/chess.exe play 4                   # play a game in the terminal
```

The correctness story is that the GPU code is a `__host__ __device__` port of the
verified CPU code: every device stage is diffed against the CPU oracle on the host
(no GPU needed) before it's trusted on hardware.
[`docs/COMMANDS.md`](docs/COMMANDS.md) has the exhaustive command list;
[`docs/DESIGN.md`](docs/DESIGN.md) explains how each part is checked.

## Repo layout

```
include/     C++ engine headers (board, movegen, search, eval, tablebase, indexing)
src/         engine sources + the CLI (chess.exe)
tests/       perft + unit + host-side GPU-port gates (CTest, dependency-free)
benchmarks/  timing harnesses (move-gen NPS, search NPS, tablebase generation)
cuda/        CUDA kernels, their GPU checks and the profiling notes
cloud/       Slurm cluster, Terraform and Docker for generating tables on rented GPUs
web/         browser UI (index.html) + a stdlib Python bridge to the engine
tools/       checks tables against the Lichess tablebase; draws the charts above
archive/     the original Python engine, its Texel tuning, and the first cloud setup
```

## Further reading

- [`FINDINGS.md`](FINDINGS.md) — performance numbers and endgame results from the tablebases
- [`docs/demo/visuals.html`](docs/demo/visuals.html) — four figures about the first 28 tables: a live retrograde-analysis animation, the kernel optimization steps, the pipeline, and solve time at scale (PNG exports alongside)
- [`cuda/PROFILING.md`](cuda/PROFILING.md) — GPU optimization log and profiling
- [`cloud/slurm/README.md`](cloud/slurm/README.md) — the Slurm cluster: setup, recovery and results
- [`cloud/README.md`](cloud/README.md) — everything in `cloud/`, and how to test the solvers on one GPU
- [`archive/README.md`](archive/README.md) — the original Python engine, feature by feature, and other earlier parts
- [`docs/DESIGN.md`](docs/DESIGN.md) — architecture and the design-decision rationale
- [`docs/COMMANDS.md`](docs/COMMANDS.md) — the complete command reference
