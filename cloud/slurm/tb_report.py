#!/usr/bin/env python3
"""What each worker did: one line per machine, plus how much of its time was used."""
import json
import os
import subprocess
import tempfile
import time

from tb_common import WANTED, Store, config
from tb_machines import EVENTS

WIDTH = 60


def load_jobs(store):
    jobs = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in sorted(store.names("logs")):
            if name.endswith(".json"):
                store.get(f"logs/{name}", f"{tmp}/{name}")
                with open(f"{tmp}/{name}") as f:
                    jobs.append(json.load(f))
    return jobs


def load_sessions():
    """(machine, up from, up until) for every time a machine was switched on."""
    sessions, running = [], {}
    if os.path.exists(EVENTS):
        with open(EVENTS) as f:
            for e in map(json.loads, f):
                if e["machine"] in running:  # a stop, or a restart after a crash
                    sessions.append((e["machine"], running.pop(e["machine"]), e["time"]))
                if e["event"] == "start":
                    running[e["machine"]] = e["time"]
    return sorted(sessions + [(m, t, time.time()) for m, t in running.items()])


def main():
    store = Store(config()["store"])
    jobs, sessions = load_jobs(store), load_sessions()
    if not jobs or not sessions:
        print("nothing has run yet")
        return
    first = min(s[1] for s in sessions)
    last = max(max(s[2] for s in sessions), max(j["end"] for j in jobs))
    scale = WIDTH / (last - first)

    up_total = busy_total = 0
    for machine, on, off in sessions:
        line = [" "] * WIDTH
        for i in range(int((on - first) * scale), min(WIDTH, int((off - first) * scale) + 1)):
            line[i] = "."
        mine = [j for j in jobs if j["machine"] == machine and on <= j["start"] < off]
        busy = sum(j["end"] - j["start"] for j in mine)
        for j in mine:
            for i in range(int((j["start"] - first) * scale), min(WIDTH, int((j["end"] - first) * scale) + 1)):
                line[i] = "#"
        up_total += off - on
        busy_total += busy
        print(f"{machine:8} |{''.join(line)}| on {off - on:5.0f}s  working {busy:5.0f}s  {len(mine)} tables")

    copying = sum(j["fetched"] - j["start"] + j["end"] - j["solved"] for j in jobs)
    print(f"\n{len(jobs)} tables in {max(j['end'] for j in jobs) - first:.0f}s, "
          f"{sum(j['restarts'] for j in jobs)} restarted jobs")
    print(f"machines were on for {up_total:.0f}s and working for {busy_total:.0f}s "
          f"({100 * busy_total / up_total:.0f}%), {copying:.0f}s of it copying tables")
    print("slowest: " + ", ".join(f"{j['table']} {j['end'] - j['start']:.0f}s"
                                  for j in sorted(jobs, key=lambda j: j["start"] - j["end"])[:5]))

    # Tables that were asked for but neither exist nor are still on their way.
    with open(WANTED) as f:
        wanted = set(json.load(f))
    queued = set(subprocess.run(["squeue", "-h", "-o", "%j"], capture_output=True, text=True,
                                check=True).stdout.split())
    logs = store.names("logs")
    for table in sorted(wanted - store.tables() - queued):
        print(f"no table for {table}: " + (f"it failed, see logs/{table}.failed" if f"{table}.failed" in logs
                                           else "never ran, because a table it needs failed"))
    if queued:
        print(f"{len(queued)} still queued or running")


if __name__ == "__main__":
    main()
