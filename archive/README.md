# archive/ — earlier parts of the project

Nothing here is needed to build, test or run the engine. It is kept because the rest of
the project grew out of it.

| Folder | What it is | Replaced by |
|---|---|---|
| [`python-engine/`](python-engine/README.md) | The original Python chess engine and the PyTorch Texel tuning that produced the evaluation tables | `src/` |
| [`pre-slurm/`](pre-slurm/README.md) | The first cloud setup for the tablebases, which solved 28 tables in August 2026 | [`cloud/slurm/`](../cloud/slurm/README.md) |
| [`cuda-port/`](cuda-port/) | The step-by-step log of the GPU port, and the optimization plan written before profiling | [`docs/DESIGN.md`](../docs/DESIGN.md), [`cuda/PROFILING.md`](../cuda/PROFILING.md) |

One thing is still used now and then: `python-engine/gen_eval_tables.py` writes
`src/eval_tables.inc` from the tuned values in `constants.py`.

## Tags

These point at old states of the whole repo.

| Tag | What it is |
|---|---|
| `archive/pre-slurm` | The code as it was when the first cloud setup worked |
| `archive/no-optimizations` | Early Python engine (March 2026), from the `NoOptimizations` branch |
| `archive/special-moves` | Early Python engine with castling, en passant and promotion, from the `special_moves` branch |
