#!/usr/bin/env python3
"""Solve one table: fetch what it needs, solve, save. This is the Slurm job.

A finished table is skipped, so running the same job twice is safe. On failure the
job goes back in the queue up to twice (a download can fail for passing reasons);
after that it fails for good and Slurm cancels the tables that need it.
"""
import json
import os
import subprocess
import sys
import time

from tb_common import Store, config
from tb_graph import needs

RETRIES = 2


def solver_command(cfg, table, out):
    if cfg["solver"] == "gpu":
        return [f"{cfg['bin']}/cuda/" + ("cuda_pawn_sweep" if "P" in table else "cuda_sweep_check"), table]
    return [f"{cfg['bin']}/chess", "tbsave", table, out]


def run(table):
    cfg = config()
    store = Store(cfg["store"])
    if table in store.tables():
        print(f"{table} is already done")
        return

    cache = cfg["cache"]  # kept between jobs, so a machine downloads a table once
    os.makedirs(cache, exist_ok=True)
    log = {"table": table, "machine": os.uname().nodename,
           "restarts": int(os.environ.get("SLURM_RESTART_COUNT", 0)), "start": time.time()}

    downloaded = 0
    for t in sorted(needs(table)):
        if not os.path.exists(f"{cache}/{t}.tb"):
            store.get(f"{t}.tb", f"{cache}/{t}.tb")
            downloaded += 1
    log.update(downloaded=downloaded, fetched=time.time())

    out = f"{cache}/{table}.new"
    env = dict(os.environ, CHESS_TB_DIR=cache, CHESS_TB_OUT=out, CHESS_TB_VERIFY="0",
               CHESS_TB_THREADS=os.environ.get("SLURM_CPUS_ON_NODE", "0"))
    result = subprocess.run(solver_command(cfg, table, out), env=env, cwd=cache, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout)
    if result.returncode or not os.path.exists(out):
        raise RuntimeError(f"solver failed with exit code {result.returncode}\n{result.stdout}")
    log.update(solved=time.time(), output=result.stdout)

    samples = f"{cache}/{table}_dump.csv"  # the GPU programs write one for Lichess
    if os.path.exists(samples):
        store.put(samples, f"samples/{table}.csv")
    store.put(out, f"{table}.tb")
    os.replace(out, f"{cache}/{table}.tb")
    log["end"] = time.time()

    record = f"{cache}/{table}.json"
    with open(record, "w") as f:
        json.dump(log, f)
    store.put(record, f"logs/{table}.json")


def save_failure(table, error):
    """Keep the reason in the store: this machine and its files will be gone soon."""
    path = f"/tmp/{table}.failed"
    with open(path, "w") as f:
        f.write(f"{time.strftime('%F %T')} on {os.uname().nodename}\n{error}\n")
    try:
        Store(config()["store"]).put(path, f"logs/{table}.failed")
    except Exception as e:  # the store itself may be what is broken
        print(f"could not save the reason: {e}", file=sys.stderr)


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as e:  # any failure is handled the same way: retry, then give up
        print(f"{sys.argv[1]} failed: {e}", file=sys.stderr)
        save_failure(sys.argv[1], e)
        job = os.environ.get("SLURM_JOB_ID")
        if job and int(os.environ.get("SLURM_RESTART_COUNT", 0)) < RETRIES:
            subprocess.run(["scontrol", "requeue", job], check=True)
        sys.exit(1)
