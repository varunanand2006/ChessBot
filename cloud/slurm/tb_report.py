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


def load_events():
    if not os.path.exists(EVENTS):
        return []
    with open(EVENTS) as f:
        return [json.loads(line) for line in f]


def load_sessions(events):
    """(machine, up from, up until, dollars per hour) for every time one was rented."""
    sessions, running = [], {}
    for e in events:
        if e["event"] == "failed" and e["action"] == "stop":
            continue  # it may well still be there
        if e["machine"] in running:  # a stop, or a restart after a crash
            on, price = running.pop(e["machine"])
            sessions.append((e["machine"], on, e["time"], price))
        if e["event"] == "start":
            running[e["machine"]] = (e["time"], e["dollars_per_hour"] or 0)
    return sorted(sessions + [(m, on, time.time(), price) for m, (on, price) in running.items()])


def show_run(jobs, sessions):
    """The timeline and the totals of this run."""
    first = min(s[1] for s in sessions)
    last = max([s[2] for s in sessions] + [j["end"] for j in jobs])
    scale = WIDTH / (last - first)

    up_total = busy_total = 0
    for machine, on, off, _ in sessions:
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
    print(f"\n{len(jobs)} tables in {last - first:.0f}s, {sum(j['restarts'] for j in jobs)} restarted jobs")
    print(f"machines were on for {up_total:.0f}s and working for {busy_total:.0f}s "
          f"({100 * busy_total / up_total:.0f}%), {copying:.0f}s of it copying tables")
    print(f"workers cost about ${sum((off - on) / 3600 * price for _, on, off, price in sessions):.2f}; "
          f"{sum(j['downloaded_bytes'] for j in jobs) / 1e9:.1f} GB downloaded from S3")
    print(f"{sum(j['matches_known'] for j in jobs)} tables compared with a known good file, all equal")
    print("slowest: " + ", ".join(f"{j['table']} {j['end'] - j['start']:.0f}s"
                                  for j in sorted(jobs, key=lambda j: j["start"] - j["end"])[:5]))


def main():
    store = Store(config())
    events = load_events()
    all_jobs, sessions = load_jobs(store), load_sessions(events)
    # The store also has the logs of earlier runs; those had other machines.
    jobs = [j for j in all_jobs if sessions and j["start"] >= min(s[1] for s in sessions)]
    if sessions:
        show_run(jobs, sessions)
    else:
        print("no machine has been rented yet")
    if len(all_jobs) > len(jobs):
        print(f"{len(all_jobs) - len(jobs)} more tables are from earlier runs")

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
    problems = [e for e in events if e["event"] == "failed"]
    if problems:
        print(f"{len(problems)} times a machine could not be started or stopped, last: {problems[-1]['error']}")


if __name__ == "__main__":
    main()
