#!/usr/bin/env python3
"""Start and stop worker machines. Slurm runs this as tb_resume / tb_suspend.

Here a "machine" is a Docker container on this computer. In the cloud only start()
and stop() change, to calls to the provider's API.
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import time

from tb_common import config

EVENTS = "/var/lib/tb/machines.jsonl"


class DockerSocket(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect("/var/run/docker.sock")


def docker(method, path, body=None, ok=(200, 201, 204, 304)):
    c = DockerSocket("docker")
    c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    text = r.read().decode()
    if r.status not in ok:
        raise RuntimeError(f"docker {method} {path}: {r.status} {text}")


def start(name, cfg):
    stop(name)  # a crashed container may still hold the name
    # A fixed address per worker. Docker would otherwise give a dead worker's address to
    # the next one, and Slurm, which checks workers by address, would think it is alive.
    address = f"172.30.77.{10 + int(name.rsplit('w', 1)[1])}"
    docker("POST", f"/containers/create?name={name}", {
        "Image": cfg["image"], "Hostname": name, "Cmd": ["worker"],
        "HostConfig": {"NetworkMode": "chess-tb", "Init": True,
                       "Binds": ["chess-tb-store:/store", "chess-tb-secret:/secret:ro"],
                       "NanoCpus": cfg["cpus"] * 10**9, "Memory": cfg["memory_mb"] * 2**20},
        "NetworkingConfig": {"EndpointsConfig": {"chess-tb": {"IPAMConfig": {"IPv4Address": address}}}}})
    docker("POST", f"/containers/{name}/start")


def stop(name):
    docker("DELETE", f"/containers/{name}?force=1", ok=(204, 404))


def main(action, names):
    cfg = config()
    for name in names:
        try:
            (start if action == "start" else stop)(name, *([cfg] if action == "start" else []))
            event = {"time": time.time(), "machine": name, "event": action}
        except Exception as e:  # keep going: the other machines still need handling
            event = {"time": time.time(), "machine": name, "event": "failed", "error": str(e)}
        with open(EVENTS, "a") as f:
            f.write(json.dumps(event) + "\n")


if __name__ == "__main__":
    # Slurm passes a compressed list such as tb-w[1-3].
    hosts = subprocess.run(["scontrol", "show", "hostnames", sys.argv[1]],
                           check=True, capture_output=True, text=True).stdout.split()
    main("start" if os.path.basename(sys.argv[0]) == "tb_resume" else "stop", hosts)
