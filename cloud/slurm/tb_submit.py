#!/usr/bin/env python3
"""Queue one Slurm job per missing table, each waiting for the tables it needs.

    tb_submit.py --men 4        every table up to 4 pieces
    tb_submit.py KRPKR          KRPKR and whatever it needs

Safe to run again at any time: finished tables are skipped, and tables already
queued or running are not queued twice.
"""
import argparse
import json
import os
import subprocess

from tb_common import WANTED, Store, config
from tb_graph import all_tables, name_of, needs, order_and_priority, sides, with_needs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="*")
    ap.add_argument("--men", type=int, default=4)
    args = ap.parse_args()
    wanted = with_needs(name_of(*sides(t)) for t in args.tables) if args.tables else all_tables(args.men)

    done = Store(config()["store"]).tables()
    queue = subprocess.run(["squeue", "-h", "-o", "%j %A"], check=True, capture_output=True, text=True)
    jobs = dict(line.split() for line in queue.stdout.splitlines())

    earlier = json.load(open(WANTED)) if os.path.exists(WANTED) else []
    with open(WANTED, "w") as f:
        json.dump(sorted(wanted | set(earlier)), f)

    order, priority = order_and_priority(wanted)
    submitted = 0
    for t in order:
        if t in done or t in jobs:
            continue
        cmd = ["sbatch", "--parsable", f"--job-name={t}", f"--priority={1000 + priority[t]}",
               "--nodes=1", "--exclusive", "--gres=gpu:1", "--output=/tmp/%x.out",
               f"--wrap=python3 /opt/chess/cloud/slurm/tb_worker.py {t}"]
        waits_for = [jobs[n] for n in sorted(needs(t)) if n not in done]
        if waits_for:
            # Without kill-on-invalid-dep, a job whose input failed waits forever.
            cmd[2:2] = ["--dependency=afterok:" + ":".join(waits_for), "--kill-on-invalid-dep=yes"]
        jobs[t] = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()
        submitted += 1
    print(f"{len(wanted)} tables: {len(wanted & done)} done, "
          f"{len(wanted) - len(wanted & done) - submitted} already queued, {submitted} submitted")


if __name__ == "__main__":
    main()
