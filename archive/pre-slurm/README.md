# The tablebase generator before Slurm

This was the first way of making the tables in the cloud (August 2026). It solved the 28
five-piece tables without pawns or identical pieces, 11.7 GB in total. In December 2026
[`cloud/slurm/`](../../cloud/slurm/README.md) replaced it and solved all 145 tables.

## How it worked

1. Terraform created an S3 bucket, a key for it, and one machine with one or more GPUs.
2. `fanout.sh` counted the GPUs, dealt the list of tables out to them in turn, and
   started one `tb_batch.py` per GPU.
3. `tb_batch.py` went through its share: skip a table that is already in the bucket,
   otherwise solve it and upload it. Five pieces ran on the GPU (`cuda_sweep_check`),
   fewer on the CPU (`chess tbsave`).

```
              tables: KQRKR KRBKN KBNKN KQBKR KRNKB ...
fanout.sh  ──▶  GPU 0: KQRKR KRNKB ...   ─┐
                GPU 1: KRBKN ...          ─┤  each worker: solve on its GPU,
                GPU 2: KBNKN ...          ─┼─▶  upload <TABLE>.tb to S3
                GPU 3: KQBKR ...          ─┘
```

The GPUs never talked to each other. Skipping finished tables made it safe to run again
after an interruption: at worst a table was solved twice.

There were two ways to get a machine:

| Folder | Machine | How it ran |
|---|---|---|
| `terraform-runpod/` | One RunPod pod with several GPUs; the tables went to S3 | By hand: the pod started idle, and you pasted the steps of `pod_start.sh` into its terminal. It had to be deleted by hand too. |
| `terraform/` | One AWS spot instance (`g5.xlarge`) | By itself: it built the Docker image, solved, uploaded and shut down. |

The RunPod pod started idle because RunPod restarts a pod whose start command ends, so a
job that finishes would have started over and over.

The Docker image was built on the machine that ran it, because the engine is compiled for
the exact CPU (`-march=native`).

## Results

- KQRKR on one RTX 3090: 37 passes in about 44 s, with the same win, loss and draw
  counts as the RTX 4090 run.
- The 28 tables are the same files that later runs are compared with
  ([`cloud/known_tables.sha256`](../../cloud/known_tables.sha256)). The Slurm cluster
  reproduced all of them byte for byte.

## Why Slurm replaced it

- **Order.** Tables with pawns need other tables first, because a pawn can promote. A
  fixed list per GPU cannot wait for another GPU's result; Slurm jobs can.
- **Idle GPUs.** Every GPU was paid for until the slowest one finished. Slurm rents a
  machine when a job is waiting and returns it after 2 idle minutes.
- **Manual steps.** The RunPod version needed someone to start it and to delete the pod.

## If you want to run it

Use the tag `archive/pre-slurm`, not the files here. They are for reading: their paths
(`cloud/fanout.sh`, `cloud/Dockerfile`) are the old ones, and today's code does not fit
them any more. `CMakeLists.txt` now compiles for the RTX 40 series unless told otherwise,
while this setup counted on it detecting the card, so a pod with an RTX 3090 would
get a program it cannot run.

```bash
git checkout archive/pre-slurm        # everything is in cloud/ there
```

Also set `repo_ref = "archive/pre-slurm"` in `terraform.tfvars`, because the machine
downloads the code from GitHub and takes `master` by default. The tag has to be on GitHub
for that. None of this has been run since August 2026.

## Files

| File | What it is |
|---|---|
| `tb_batch.py` | The worker: skip, solve or upload each table |
| `fanout.sh` | Starts one worker per GPU |
| `Dockerfile` | The worker image, used by the AWS version |
| `terraform-runpod/` | Bucket, key and RunPod pod |
| `terraform/` | Bucket, instance role and AWS spot instance |
