#!/usr/bin/env python3
"""Rent and return worker machines (RunPod pods). Slurm runs this as tb_resume / tb_suspend.

A pod costs money until it is deleted, so four things can end one:
  1. Slurm, after the pod has been idle for a while (tb_suspend).
  2. The controller, when it starts and when it finishes.
  3. The worker itself, when it has had no job for 15 minutes (tb_start.py). This covers
     a dead controller and a failed delete.
  4. RunPod, at a fixed time after the controller started (stopAt).
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from tb_common import config

EVENTS = "/var/lib/tb/machines.jsonl"


def api(cfg, method, path, body=None):
    """One RunPod API call. Rate limits, server errors and lost connections are retried."""
    headers = {"Authorization": f"Bearer {cfg['runpod_key']}", "Content-Type": "application/json",
               "User-Agent": "chess-tb/1.0"}
    if method == "POST":
        # If the answer gets lost, trying again returns the same pod, not a second one.
        headers["Idempotency-Key"] = str(uuid.uuid4())
    for attempt in range(5):
        req = urllib.request.Request(cfg["runpod_api"] + path, method=method, headers=headers,
                                     data=json.dumps(body).encode() if body else None)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read()
                return json.loads(text) if text else None
        except urllib.error.HTTPError as e:
            if method == "DELETE" and e.code == 404:
                return None  # already gone
            error = f"{method} {path}: {e.code} {e.read().decode(errors='replace')[:500]}"
            if e.code != 429 and e.code < 500:
                raise RuntimeError(error) from None
        except OSError as e:
            error = f"{method} {path}: {e}"
        if attempt < 4:
            time.sleep(2 ** attempt)
    raise RuntimeError(error)


def pods(cfg):
    found, cursor = [], ""
    while cursor is not None:
        page = api(cfg, "GET", "/v2/pods?limit=100" + (f"&cursor={cursor}" if cursor else ""))
        found += page["pods"]
        cursor = page["pagination"]["nextCursor"]
    return found


def start(node, cfg):
    stop(node, cfg)  # a crashed worker may still be there, and still be charged for
    aws = cfg["aws"]
    pod = api(cfg, "POST", "/v2/pods", {
        "name": f"{cfg['prefix']}-{node}", "image": cfg["image"], "cmd": ["worker"],
        "cloud": "SECURE", "dataCenterIds": cfg["data_centers"], "globalNetworking": True,
        "gpu": {"id": cfg["gpu"], "count": 1, "minCudaVersion": "12.8",
                "minRamPerGpu": cfg["memory_mb"] // 1000, "minVcpuCountPerGpu": cfg["cpus"]},
        "disk": cfg["disk_gb"],
        # Delete the pod, rather than restart it, when the worker program ends.
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(cfg["deadline"])),
        "env": {"TB_NODE": node, "TB_CONTROLLER": cfg["address"], "TB_STORE": cfg["store"],
                "TB_SOLVER": cfg["solver"], "TB_CPUS": str(cfg["cpus"]), "TB_MUNGE_KEY": cfg["munge_key"],
                "AWS_ACCESS_KEY_ID": aws["aws_access_key_id"],
                "AWS_SECRET_ACCESS_KEY": aws["aws_secret_access_key"],
                "AWS_DEFAULT_REGION": aws["region_name"],
                **({"AWS_ENDPOINT_URL": aws["endpoint_url"]} if "endpoint_url" in aws else {})}})
    # Tell Slurm where the worker will be. Every pod gets a new address.
    address = f"{pod['id']}.runpod.internal"
    subprocess.run(["scontrol", "update", f"nodename={node}", f"nodeaddr={address}",
                    f"nodehostname={address}"], check=True, capture_output=True, text=True)
    return pod


def stop(node, cfg):
    # By exact name, and all of them: a start that went wrong may have left a second one.
    for pod in pods(cfg):
        if pod["name"] == f"{cfg['prefix']}-{node}":
            api(cfg, "DELETE", f"/v2/pods/{pod['id']}")


def record(**event):
    with open(EVENTS, "a") as f:
        f.write(json.dumps({"time": time.time(), **event}) + "\n")


def main(action, nodes):
    cfg = config()
    for node in nodes:
        try:
            if action == "start":
                pod = start(node, cfg)
                record(machine=node, event="start", pod=pod["id"], dollars_per_hour=pod.get("cost"))
            else:
                stop(node, cfg)
                record(machine=node, event="stop")
        except Exception as e:  # keep going: the other machines still need handling
            record(machine=node, event="failed", action=action, error=str(e))
            if action == "start":
                # Usually no 5090 is free. Give the job back at once, so that Slurm tries
                # again, instead of waiting for a machine that is not coming.
                subprocess.run(["scontrol", "update", f"nodename={node}", "state=power_down_force",
                                "reason=could not rent a machine"], check=False)


if __name__ == "__main__":
    # Slurm passes a compressed list such as tb-w[1-3].
    hosts = subprocess.run(["scontrol", "show", "hostnames", sys.argv[1]],
                           check=True, capture_output=True, text=True).stdout.split()
    main("start" if os.path.basename(sys.argv[0]) == "tb_resume" else "stop", hosts)
