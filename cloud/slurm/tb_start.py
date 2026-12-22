#!/usr/bin/env python3
"""Container entry point: become the Slurm controller or a worker.

    tb_start.py controller
    tb_start.py worker        (the container's hostname is its Slurm node name)
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import tb_machines
from tb_common import CONFIG

KEY = "/secret/munge.key"
HERE = "/opt/chess/cloud/slurm"


def write_config():
    cfg = {"store": os.environ.get("TB_STORE", "/store"),
           "cache": os.environ.get("TB_CACHE", "/cache"),
           "solver": os.environ.get("TB_SOLVER", "cpu"),
           "bin": "/opt/chess/build",
           "image": os.environ.get("TB_IMAGE", "chess-tb-slurm"),
           "cpus": 3, "memory_mb": 4096, "workers": [f"tb-w{i}" for i in range(1, 5)]}
    with open(CONFIG, "w") as f:
        json.dump(cfg, f)
    return cfg


def start_munge():
    """Every machine proves it belongs to the cluster with the same secret key."""
    while not os.path.exists(KEY):
        time.sleep(0.2)
    shutil.copyfile(KEY, "/etc/munge/munge.key")
    shutil.chown("/etc/munge/munge.key", "munge", "munge")
    os.chmod("/etc/munge/munge.key", 0o400)
    os.makedirs("/run/munge", exist_ok=True)
    shutil.chown("/run/munge", "munge", "munge")
    subprocess.run(["setpriv", "--reuid=munge", "--regid=munge", "--clear-groups", "munged"], check=True)


def wait_for(command, seconds=60):
    for _ in range(seconds * 2):
        if subprocess.run(command, capture_output=True).returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"gave up waiting for: {' '.join(command)}")


def start_accounting():
    """The job history database, and the Slurm service in front of it."""
    data = "/var/lib/tb/mysql"
    if not os.path.isdir(data):
        subprocess.run(["mariadb-install-db", "--user=mysql", f"--datadir={data}"],
                       check=True, stdout=subprocess.DEVNULL)
    os.makedirs("/run/mysqld", exist_ok=True)
    shutil.chown("/run/mysqld", "mysql", "mysql")
    # Local socket only: nothing outside this container can reach the database.
    subprocess.Popen(["mariadbd", "--user=mysql", f"--datadir={data}", "--skip-networking",
                      "--innodb-buffer-pool-size=256M"])
    wait_for(["mariadb-admin", "ping"])
    subprocess.Popen(["slurmdbd", "-D"])
    wait_for(["sacctmgr", "-n", "show", "cluster"])
    # Fails harmlessly if a previous run already added it.
    subprocess.run(["sacctmgr", "-i", "add", "cluster", "chess-tb"], stdout=subprocess.DEVNULL)


def controller(cfg):
    if not os.path.exists(KEY):
        with open(KEY + ".part", "wb") as f:
            f.write(os.urandom(1024))
        os.chmod(KEY + ".part", 0o400)
        os.replace(KEY + ".part", KEY)
    start_munge()
    os.makedirs("/var/lib/tb/slurmctld", exist_ok=True)
    for conf in ("slurm.conf", "gres.conf", "cgroup.conf", "slurmdbd.conf"):
        shutil.copyfile(f"{HERE}/{conf}", f"/etc/slurm/{conf}")
    os.chmod("/etc/slurm/slurmdbd.conf", 0o600)  # slurmdbd insists
    start_accounting()
    restarted = os.path.exists("/var/lib/tb/slurmctld/node_state")
    daemon = subprocess.Popen(["slurmctld", "-D"])
    signal.signal(signal.SIGTERM, lambda *_: daemon.terminate())
    # After a restart Slurm remembers workers that no longer exist and sends them jobs.
    # Switch them all off so its records match reality; interrupted jobs are requeued.
    # Only then: it holds up the first jobs by about a minute.
    if restarted:
        wait_for(["scontrol", "ping"])
        subprocess.run(["scontrol", "update", "nodename=ALL", "state=power_down_force",
                        "reason=controller restarted"], check=True)
    code = daemon.wait()
    # Workers are not part of the compose file, so take them down with us.
    tb_machines.main("stop", cfg["workers"])
    sys.exit(code)


def worker():
    start_munge()
    # No slurm.conf here: slurmd downloads it from the controller.
    # -b: report this start as the boot. A container shows its host's uptime, and Slurm
    # ignores a worker that seems to have booted before it was asked to start.
    os.execvp("slurmd", ["slurmd", "-D", "-b", "--conf-server", "controller", "-N", os.uname().nodename])


if __name__ == "__main__":
    settings = write_config()
    controller(settings) if sys.argv[1] == "controller" else worker()
