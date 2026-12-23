#!/usr/bin/env bash
# Test and time the GPU solvers on a rented GPU. Run it from the repo:
#
#   bash cloud/gpu_test.sh          # up to KRPKR: 20 tables
#   bash cloud/gpu_test.sh KRPK     # a shorter run, nothing above 4 pieces
#
# 1. builds everything with the machine's CUDA compiler
# 2. runs the GPU checks (device against CPU)
# 3. times KQKR, the number to compare with the RTX 4090's 575 ms
# 4. solves the target and every table under it, timing each whole job and comparing
#    the file with a known good one (cloud/known_tables.sha256)
#
# Everything worth keeping goes to gpu_results.tgz. Tables that are already finished
# are skipped, so after a failure it can simply be run again.
set -uo pipefail

TARGET="${1:-KRPKR}"
cd "$(dirname "$0")/.."
REPO="$PWD"
OUT="$REPO/gpu_results"
TABLES="$REPO/gpu_tables"
BUILD="$REPO/build-gpu"
LIMIT=1800  # seconds for any one step, so a hang can't run up the bill
export PATH="/usr/local/cuda/bin:$PATH"
mkdir -p "$OUT" "$TABLES"
exec > >(tee -a "$OUT/log.txt") 2>&1

started=$(date +%s)
step() { printf '\n=== %s  (%d min in)\n' "$1" $((($(date +%s) - started) / 60)); }
pack() { tar -czf "$REPO/gpu_results.tgz" -C "$REPO" gpu_results; }
stop() { echo "STOPPED: $1"; pack; echo "Copy gpu_results.tgz off this machine, then stop the pod."; exit 1; }

step "Machine"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || stop "no NVIDIA GPU here"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
command -v nvcc >/dev/null || stop "no CUDA compiler here; use an image that includes it"
nvcc --version | grep release
# A 5090 is architecture 120, which CUDA before 12.8 cannot compile for.
nvcc --list-gpu-arch | grep -qx "compute_$arch" || stop "this CUDA is too old for this GPU (needs compute_$arch)"

step "Build"
if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null || ! command -v python3 >/dev/null; then
    apt-get update -qq && apt-get install -y -qq cmake ninja-build g++ python3 >/dev/null ||
        stop "could not install the build tools"
fi
# Before the slow steps, so that a mistyped name costs nothing.
order=$(python3 cloud/slurm/tb_graph.py "$TARGET" | cut -d' ' -f1) && [ -n "$order" ] || stop "no such table: $TARGET"
# From architecture 100 up, nvcc 12.8 builds a sweep that goes wrong: a king move updates
# by_color but not by_type, and KRK crashes (seen on a 5090; probably a compiler bug, see
# cuda/PROFILING.md). Going through the older compute_89 front end gives correct code that
# is still native to the new GPU, at no cost: KQKR takes 347 ms. Turning the compiler's
# optimizer down also works but takes 940 ms.
if [ "$arch" -ge 100 ]; then
    target=(-DCMAKE_CUDA_ARCHITECTURES=OFF "-DCMAKE_CUDA_FLAGS=-gencode arch=compute_89,code=sm_$arch")
else
    target=(-DCMAKE_CUDA_ARCHITECTURES="$arch")
fi
cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release "${target[@]}" \
    >"$OUT/build.txt" 2>&1 || { tail -20 "$OUT/build.txt"; stop "configure failed"; }
# -k 0: carry on past the first error, to see all of them in one paid session.
cmake --build "$BUILD" -- -k 0 >>"$OUT/build.txt" 2>&1 ||
    { grep -E "error|FAILED" "$OUT/build.txt" | head -40; stop "build failed"; }
echo "built for architecture $arch"

step "GPU checks"
timeout $LIMIT ctest --test-dir "$BUILD" -R '^cuda_' --output-on-failure || stop "a GPU check failed"

step "KQKR (RTX 4090: 575 ms)"
cd "$OUT"  # the solvers write their sample positions to the current folder
SWEEP="$BUILD/cuda/cuda_sweep_check"
PAWN="$BUILD/cuda/cuda_pawn_sweep"
timeout $LIMIT "$SWEEP" KQKR | grep -E "PASS|FAIL|deepest" || stop "KQKR failed"
for _ in 1 2 3; do CHESS_TB_VERIFY=0 timeout $LIMIT "$SWEEP" KQKR | grep Converged; done

step "$TARGET and the tables under it"
echo "table,job_seconds,matches_known_table" >timings.csv.new
[ -f timings.csv ] || mv timings.csv.new timings.csv
rm -f timings.csv.new
for table in $order; do
    file="$TABLES/$table.tb"
    if [ -f "$file" ]; then echo "$table: already done"; continue; fi
    case "$table" in *P*) solver="$PAWN" ;; *) solver="$SWEEP" ;; esac

    t0=$(date +%s.%N)
    CHESS_TB_DIR="$TABLES" CHESS_TB_OUT="$file.part" CHESS_TB_VERIFY=0 \
        timeout $LIMIT "$solver" "$table" >"$table.txt" 2>&1 || { tail -5 "$table.txt"; stop "$table failed"; }
    seconds=$(python3 -c "import sys, time; print(f'{time.time() - float(sys.argv[1]):.1f}')" "$t0")

    known=$(awk -v f="$table.tb" '$2 == f { print $1 }' "$REPO/cloud/known_tables.sha256")
    if [ -z "$known" ]; then match="nothing to compare"
    elif [ "$known" = "$(sha256sum <"$file.part" | cut -d' ' -f1)" ]; then match="yes"
    else stop "$table differs from the known table, so anything built on it would be wrong too"; fi
    mv "$file.part" "$file"
    echo "$table,$seconds,$match" >>timings.csv
    printf '%-6s %7s s   same as known table: %s\n' "$table" "$seconds" "$match"
done
grep -hE "Host setup|host setup|classified|Converged|Solved|throughput|deepest" "$TARGET.txt"

step "Finished"
pack
echo "ALL GOOD"
echo "Copy gpu_results.tgz off this machine, then stop the pod."
