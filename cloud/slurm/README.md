# Slurm for the tablebases

Each table is one Slurm job, and it waits for the smaller tables it reads (captures
and promotions lead to them). Up to 5 pieces that is 145 jobs, 795 dependencies and
6 levels. Workers start when jobs are waiting and stop when idle.

This is the **local version**: workers are Docker containers on this computer and
solve on the CPU, up to 4 pieces. It tests scheduling, scaling and recovery for free.
The GPU programs have not run under Slurm yet.

## Run it

```bash
docker compose -f cloud/slurm/compose.yml up -d --build        # start the controller
docker exec chess-tb-controller-1 python3 tb_submit.py --men 4 # queue 35 tables
docker exec chess-tb-controller-1 squeue                       # what is running
docker exec chess-tb-controller-1 python3 tb_report.py         # timeline
docker cp chess-tb-controller-1:/store ./my-tables             # copy the tables out
docker compose -f cloud/slurm/compose.yml down                 # stop (add -v to delete the tables)
```

## Files

| File | Job |
|---|---|
| `tb_graph.py` | Which tables exist, what each needs, which to run first |
| `tb_submit.py` | Queues one job per missing table; safe to run again |
| `tb_worker.py` | The job: fetch inputs, solve, save, record times |
| `tb_machines.py` | Starts and stops workers when Slurm asks |
| `tb_start.py` | Turns a container into the controller or a worker |
| `tb_report.py` | Timeline and share of machine time used |
| `tb_common.py` | Settings, and storage in a folder or S3 |

## How it behaves

- **Order:** tables at the head of the longest remaining chain (by table size) go
  first. A table starts as soon as its own inputs exist, not when a level is done.
- **A worker dies:** its job goes back in the queue. Tables are saved under a temporary
  name and renamed when complete, so a half-written one is never used.
- **A job fails:** it is retried twice, then the tables that need it are cancelled.
  The reason is kept in `logs/<TABLE>.failed` and `tb_report.py` lists it. Fix the cause and run `tb_submit.py` again: finished tables are skipped.

## Slurm inside containers

Found by running it; all of these apply to rented containers too:

- slurmd's default cgroup driver needs systemd, so `cgroup.conf` picks another.
- A container reports its host's boot time, so Slurm takes a new worker for one that
  has not restarted yet and never uses it. `slurmd -b` fixes that.
- Slurm 23.11 rejects every job as `InvalidAccount` without the accounting database.
- Slurm checks on starting workers every 30 seconds, so a job that needs a new worker
  waits up to that long even though the container is up in one second.
- After a crash Slurm waits two minutes before running the job again.
- Slurm checks workers by network address and remembers them across a restart. If a
  dead worker's address goes to a new one, Slurm thinks the dead one is alive. So each
  worker has a fixed address, and a restarted controller first switches all workers off.

## Test results (2026-12-22, 14-core desktop, 4 workers with 3 cores each)

- 35 tables in 249 s from one command. Workers were on for 1,011 s in total and
  working for 829 s of it (82%).
- Every entry of all 35 tables equals the separate CPU solvers' result.
- Killing a worker in the middle of KQKR: noticed after about 40 s, job rerun on
  another worker, the 33 finished tables untouched, and the redone tables
  byte-identical to the first ones.
- Restarting the controller with 10 tables done and 4 running: the 4 were rerun, the 10
  left alone, and all 35 tables came out identical to the first run.
- Corrupting one input: the job failed three times, the table that needs it was
  cancelled, and the rest were unaffected.
