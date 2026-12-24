# cloud/ — making the tables on rented GPUs

The tables are solved on rented RTX 5090s and stored in S3. Download a `.tb` file, point
`CHESS_TB_DIR` at its folder, and the engine uses it for perfect play. All 145 tables up
to 5 pieces are done.

| Path | What it is |
|---|---|
| [`slurm/`](slurm/README.md) | Runs each table as a Slurm job, on RTX 5090s that are rented when needed and returned when idle. Start here. |
| `terraform-slurm/` | What the cluster needs in the cloud: the bucket, a key that can only use that bucket, and the controller pod. |
| `gpu_test.sh` | Tests and times the solvers on one rented GPU (below). |
| `known_tables.sha256` | Checksums of 64 verified tables. The cluster and `gpu_test.sh` compare new files with them. |

The first cloud setup, without Slurm, is in
[`../archive/pre-slurm/`](../archive/pre-slurm/README.md).

`terraform-slurm/tf.sh` runs Terraform inside a container. On the development PC the
antivirus inspects encrypted connections, which breaks Terraform when it runs directly on
Windows. If `cloud/win-roots.pem` exists (the PC's exported root certificates, not in
git), the container trusts those too.

## Test the solvers on one rented GPU

`gpu_test.sh` builds the code, runs the GPU checks, times KQKR, then solves KRPKR and
the 19 tables under it. It times each job and compares 19 of the 20 files with known
good ones (`known_tables.sha256`). KRPKR has none yet, so Lichess checks it afterwards.

1. Push your commits: the machine downloads the code from GitHub.
2. On RunPod, start one RTX 5090 pod with the image
   `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` and a 30 GB container disk. A
   5090 needs CUDA 12.8 or newer, which this image has.
3. In the pod's terminal:

   ```bash
   git clone https://github.com/varunanand2006/ChessBot.git && cd ChessBot
   bash cloud/gpu_test.sh
   ```

4. Copy `gpu_results.tgz` back (`scp`, or download it in JupyterLab), then **stop and
   delete the pod**. The tables themselves are not in it.
5. At home, check KRPKR's sampled positions against Lichess:

   ```bash
   tar -xzf gpu_results.tgz
   python tools/verify_tablebase.py --csv gpu_results/KRPKR_dump.csv
   ```

If something fails, the script stops, says why and still packs the results. Running it
again skips finished tables. No single step may take more than 30 minutes.

On 2026-12-23 it passed on an RTX 5090 in about 2 minutes (numbers in
`cuda/PROFILING.md`). The script avoids a wrong-code problem in nvcc 12.8 on that card.
