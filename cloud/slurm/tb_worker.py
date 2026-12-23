#!/usr/bin/env python3
"""Solve one table: fetch what it needs, solve, save. This is the Slurm job.

A finished table is skipped, so running the same job twice is safe. On failure the
job goes back in the queue up to twice (a download can fail for passing reasons);
after that it fails for good and Slurm cancels the tables that need it.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from tb_common import Store, config
from tb_graph import needs

ATTEMPTS = 3
KNOWN = "/opt/chess/cloud/known_tables.sha256"


def solver_command(cfg, table, out):
    if cfg["solver"] == "gpu":
        return [f"{cfg['bin']}/cuda/" + ("cuda_pawn_sweep" if "P" in table else "cuda_sweep_check"), table]
    return [f"{cfg['bin']}/chess", "tbsave", table, out]


def check_known(table, digest):
    """Compare with the known good file, where there is one: catches a faulty GPU."""
    with open(KNOWN) as f:
        known = {name: h for h, name in (line.split() for line in f)}
    expected = known.get(f"{table}.tb")
    if expected and expected != digest:
        raise RuntimeError(f"wrong table: SHA-256 is {digest}, expected {expected}")
    return bool(expected)


def run(table):
    cfg = config()
    store = Store(cfg)
    if table in store.tables():
        print(f"{table} is already done")
        return

    # Kept between jobs, so a machine downloads a table at most once. S3 charges for
    # downloads: fetching every input fresh would be 136 GB for all 145 tables.
    cache = cfg["cache"]
    os.makedirs(cache, exist_ok=True)
    log = {"table": table, "machine": cfg["node"], "start": time.time(),
           "restarts": int(os.environ.get("SLURM_RESTART_COUNT", 0))}

    missing = [t for t in sorted(needs(table)) if not os.path.exists(f"{cache}/{t}.tb")]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda t: store.get(f"{t}.tb", f"{cache}/{t}.tb"), missing))
    log.update(downloaded=len(missing), fetched=time.time(),
               downloaded_bytes=sum(os.path.getsize(f"{cache}/{t}.tb") for t in missing))

    out = f"{cache}/{table}.new"
    env = dict(os.environ, CHESS_TB_DIR=cache, CHESS_TB_OUT=out, CHESS_TB_VERIFY="0",
               CHESS_TB_THREADS=str(cfg["cpus"]))
    env.pop("CUDA_VISIBLE_DEVICES", None)  # one GPU per machine, so Slurm's numbering is not needed
    result = subprocess.run(solver_command(cfg, table, out), env=env, cwd=cache, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout)
    if result.returncode or not os.path.exists(out):
        raise RuntimeError(f"solver failed with exit code {result.returncode}\n{result.stdout}")
    log.update(solved=time.time(), output=result.stdout)

    with open(out, "rb") as f:
        log["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    log["matches_known"] = check_known(table, log["sha256"])

    samples = f"{cache}/{table}_dump.csv"  # the GPU programs write one for Lichess
    if os.path.exists(samples):
        store.put(samples, f"samples/{table}.csv")
    store.put(out, f"{table}.tb")
    os.replace(out, f"{cache}/{table}.tb")
    log["end"] = time.time()
    store.write(f"logs/{table}.json", json.dumps(log))


def save_failure(table, error, job):
    """Add the reason to the store (this machine will be gone soon) and return how
    often this job has failed. Slurm's own restart count will not do: it also goes up
    when a machine could not be rented, which is not the table's fault."""
    marker = f"== job {job} =="
    try:
        store = Store(config())
        text = store.read(f"logs/{table}.failed")
        text += f"{marker} {time.strftime('%F %T')} on {config()['node']}\n{error}\n"
        store.write(f"logs/{table}.failed", text)
        return text.count(marker)
    except Exception as e:  # the store itself may be what is broken
        print(f"could not save the reason: {e}", file=sys.stderr)
        return int(os.environ.get("SLURM_RESTART_COUNT", 0)) + 1


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as e:  # any failure is handled the same way: retry, then give up
        print(f"{sys.argv[1]} failed: {e}", file=sys.stderr)
        slurm_job = os.environ.get("SLURM_JOB_ID")
        if save_failure(sys.argv[1], e, slurm_job) < ATTEMPTS and slurm_job:
            subprocess.run(["scontrol", "requeue", slurm_job], check=True)
        sys.exit(1)
