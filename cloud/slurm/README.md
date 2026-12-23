# Slurm for the tablebases

Each table is one Slurm job, and it waits for the smaller tables it reads (captures
and promotions lead to them). Up to 5 pieces that is 145 jobs, 795 dependencies and
6 levels. Workers are rented when jobs are waiting and returned when idle, and the
tables go through S3.

- **Cloud version:** a controller pod on RunPod rents RTX 5090 pods.
- **Local version:** the same scripts, with Docker containers instead of pods and the
  CPU solver, up to 4 pieces. It tests scheduling, scaling and recovery for free.

Both use the same code. For the local version `local/fake_cloud.py` answers the RunPod
calls and SeaweedFS stands in for S3.

## Run it locally

In PowerShell:

```powershell
$env:TB_SUBMIT = "--men 4"                                     # 35 tables
docker compose -f cloud/slurm/local/compose.yml up -d --build
docker exec chess-tb-controller squeue                         # what is running
docker compose -f cloud/slurm/local/compose.yml down           # stop (-v also deletes the tables)
```

The controller removes itself when it is done, after saving `logs/report.txt` in the
bucket. With `TB_SUBMIT` empty it stays, and you queue tables by hand with
`docker exec chess-tb-controller ./tb_submit.py KRKB`.

## Run it on RunPod

This rents machines. Prices seen on 2026-12-23: RTX 5090 $1.39 per hour, RTX A5000
$0.27. All 145 tables took 43 minutes of 5090 time.

1. **Build the image:** push the code, then on GitHub run Actions > Tablebase image. Make
   the `chess-tb` package public once, in its settings, so that RunPod can download it.
2. **Give the controller a key:** in the RunPod console create an API key that can manage
   pods, and save it as a RunPod secret named `chess_tb_runpod_key`.
3. **Create the bucket:** in `cloud/terraform-slurm`, with `RUNPOD_API_KEY` set and AWS
   signed in, run `./tf.sh init` and `./tf.sh apply`. No pod is created yet.
4. **Try one 5-piece table:** `./tf.sh apply -var run=true` solves KRPKR and the 19 tables
   under it. The report ends up in the bucket as `v1/logs/report.txt`.
5. **All tables:** `./tf.sh apply -var run=true -var "submit=--men 5" -var max_workers=4`.
6. Afterwards run `./tf.sh apply` again without `run=true`, so that Terraform forgets the
   finished controller. Check in the RunPod console that no pod is left.

**Stock changes by the hour.** On 2026-12-23 the A5000 went from none to a few in Sweden,
and the 5090 from a few to none.

- No 5090: the controller keeps trying until `max_hours`, and only it costs money.
- No A5000: any cheap GPU will do, because the controller never uses it, such as
  `-var "controller_gpu=NVIDIA RTX 2000 Ada Generation"` ($0.24 per hour).
- The image also runs on an RTX 4090. `worker_gpu` and `worker_data_centers` choose where
  the workers come from; the place must have RunPod's private ("global") networking.

## What stops a rented machine

A pod costs money until it is deleted, so there are several ways to end one:

- Slurm returns a worker after 2 idle minutes.
- The controller deletes every worker when it starts and when it finishes, then itself.
- After `max_hours` (default 2) the controller stops everything, finished or not.
- A worker that has had no job for 15 minutes, or cannot reach the controller, ends by
  itself, and RunPod then deletes the pod. This covers a dead controller.
- RunPod stops each worker at that same time limit, whatever the scripts do.

Nothing outside watches the controller itself: if it hangs, it runs until you delete it.

## Files

| File | Job |
|---|---|
| `tb_graph.py` | Which tables exist, what each needs, which to run first |
| `tb_submit.py` | Queues one job per missing table; safe to run again |
| `tb_worker.py` | The job: fetch inputs, solve, check, save, record times |
| `tb_machines.py` | Rents and returns workers when Slurm asks |
| `tb_start.py` | Turns a container into the controller or a worker; lists all settings |
| `tb_report.py` | Timeline, share of machine time used, cost |
| `tb_common.py` | Settings, and storage in S3 |
| `local/` | The stand-ins for the local version |

## How it behaves

- **Order:** tables at the head of the longest remaining chain (by table size) go
  first. A table starts as soon as its own inputs exist, not when a level is done.
- **Downloads:** a worker keeps the tables it has fetched. Fetching every input again for
  each job would be 136 GB instead of at most 67 GB per worker.
- **A worker dies:** its job goes back in the queue. S3 only shows complete uploads, so a
  half-written table is never used.
- **A job fails:** it is retried twice, then the tables that need it are cancelled.
  The reason is kept in `logs/<TABLE>.failed` and the report lists it. Fix the cause and
  start again: finished tables are skipped.
- **No machine is available:** the job goes back in the queue and Slurm tries again about
  two minutes later. This does not count as a failure of the table.
- **A wrong result:** 64 of the 145 tables have a known good checksum
  (`../known_tables.sha256`). A table that differs is a failure and is not saved.

## Slurm inside containers

Found by running it:

- slurmd's default cgroup driver needs systemd, so `cgroup.conf` picks another.
- A container reports its host's boot time, so Slurm takes a new worker for one that
  has not restarted yet and never uses it. `slurmd -b` fixes that.
- Slurm 23.11 rejects every job as `InvalidAccount` without the accounting database.
- Slurm checks on starting workers every 30 seconds, so a job that needs a new worker
  waits up to that long even though the container is up in one second.
- After a crash Slurm waits two minutes before running the job again.
- A returned worker loses its address, and Slurm then looks its name up in DNS. If that
  fails, the whole scheduler hangs for over a minute, so the names get a dummy address.
- After a restart Slurm still believes in its old workers, so a restarted controller
  first switches them all off.

## Results on RunPod (2026-12-23)

**All 145 tables up to 5 pieces**, the last 125 of them in one run with up to 4 RTX 5090s:

- 726 s from renting the first 5090 to returning the last. The four were on for 2753 s in
  total and working for 2402 s of it (87%), 477 s of that copying tables.
- No 5090 was free at first, and 9 rentals failed. The controller kept trying and had all
  four about two minutes after its first try. No table failed.
- 64 of the 145 tables have a known good file, and all 64 are byte-identical to it. For the
  other 81, 10 sample positions each were compared with Lichess: 810 of 810 match.
- Slowest: KQPKQ 97 s and KRPKQ 96 s, including their downloads.
- The 5090s cost $1.06, and they downloaded 92.2 GB from S3. The bucket holds 67.2 GB.

**The first run** was KRPKR and the 19 tables under it, with up to 2 RTX 5090s:

- 157 s from renting the first 5090 to returning the last. The two were on for 312 s in
  total and working for 167 s of it (53%). They took 10 to 15 s to join.
- 19 tables are byte-identical to the known good files. KRPKR has none; 42 of 42 sample
  positions match Lichess.
- The 5090s cost $0.12. The controller returned them and deleted itself.

## Test results (local version, 4 workers with 3 cores each)

2026-12-23, with the RunPod calls and S3 storage. All 35 tables came out byte-identical
to the verified ones, in one run that went through all of these:

- no machines available at first: retried until there were
- a worker killed during KQKQ: noticed after about 40 s and the job run again
- the controller killed: restarted, and carried on from its records
- the controller deleted with its records, 4 workers left running: a new one removed
  those, skipped the 16 finished tables and solved the other 19

Separately: a damaged input was refused, and workers with a missing or silent controller
ended by themselves.

2026-12-22, without faults: 35 tables in 249 s, workers busy 82% of the time.
