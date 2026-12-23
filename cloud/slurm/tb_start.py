#!/usr/bin/env python3
"""Container entry point: become the Slurm controller or a worker.

    tb_start.py controller
    tb_start.py worker

All settings come from environment variables; see settings() below.
"""
import base64
import calendar
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time

import tb_machines
from tb_common import CONFIG, Store

HERE = "/opt/chess/cloud/slurm"
WORKER_IDLE_LIMIT = 15 * 60  # seconds without a job before a worker removes itself


def settings(role):
    env = os.environ
    cfg = {
        "store": env["TB_STORE"],                          # s3://bucket/prefix
        "cache": "/cache",
        "solver": env.get("TB_SOLVER", "gpu"),             # "cpu" for the local test
        "bin": "/opt/chess/build",
        "cpus": int(env.get("TB_CPUS", 8)),                # per worker
        "munge_key": env["TB_MUNGE_KEY"],                  # base64, 32 to 1024 bytes
        "aws": {"aws_access_key_id": env["AWS_ACCESS_KEY_ID"],
                "aws_secret_access_key": env["AWS_SECRET_ACCESS_KEY"],
                "region_name": env["AWS_DEFAULT_REGION"]}}
    if env.get("AWS_ENDPOINT_URL"):                        # the local test's stand-in for S3
        cfg["aws"]["endpoint_url"] = env["AWS_ENDPOINT_URL"]
    if role == "worker":
        cfg.update(node=env["TB_NODE"], controller=env["TB_CONTROLLER"])
    else:
        cfg.update(
            node="controller",
            runpod_api=env.get("TB_RUNPOD_API", "https://api.runpod.io"),
            runpod_key=env["TB_RUNPOD_KEY"],
            pod=env["RUNPOD_POD_ID"],                      # set by RunPod
            address=f"{env['RUNPOD_POD_ID']}.runpod.internal",
            image=env["TB_IMAGE"],
            prefix=env.get("TB_PREFIX", "chess"),          # worker pods are PREFIX-tb-w1, ...
            workers=[f"tb-w{i + 1}" for i in range(int(env.get("TB_WORKERS", 4)))],
            gpu=env.get("TB_GPU", "NVIDIA GeForce RTX 5090"),
            # Private networking is needed, and these are the places that have it and 5090s.
            data_centers=env.get("TB_DATA_CENTERS", "EU-RO-1,EU-CZ-1").split(","),
            memory_mb=int(env.get("TB_MEMORY_MB", 32000)),
            disk_gb=int(env.get("TB_DISK_GB", 100)),       # all 145 tables are 67 GB
            idle_seconds=int(env.get("TB_IDLE_SECONDS", 120)),
            submit=env.get("TB_SUBMIT", ""),               # arguments for tb_submit.py
            max_hours=float(env.get("TB_MAX_HOURS", 4)))
    return cfg


def save(cfg):
    with os.fdopen(os.open(CONFIG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(cfg, f)


def wait_for(command, seconds=60):
    for _ in range(seconds * 2):
        if subprocess.run(command, capture_output=True).returncode == 0:
            return
        time.sleep(0.5)
    raise RuntimeError(f"gave up waiting for: {' '.join(command)}")


def start_munge(cfg):
    """Every machine proves it belongs to the cluster with the same secret key."""
    with open("/etc/munge/munge.key", "wb") as f:
        f.write(base64.b64decode(cfg["munge_key"]))
    shutil.chown("/etc/munge/munge.key", "munge", "munge")
    os.chmod("/etc/munge/munge.key", 0o400)
    os.makedirs("/run/munge", exist_ok=True)
    shutil.chown("/run/munge", "munge", "munge")
    subprocess.run(["setpriv", "--reuid=munge", "--regid=munge", "--clear-groups", "munged"], check=True)


def name_controller(address):
    """Make "controller" mean the controller's private address on this machine."""
    for _ in range(120):
        try:
            ip = socket.gethostbyname(address)
            break
        except OSError:  # a new pod's name can take a moment to appear
            time.sleep(1)
    else:
        raise RuntimeError(f"cannot find {address}")
    with open("/etc/hosts", "a") as f:
        f.write(f"{ip} controller\n")


def write_slurm_config(cfg):
    values = {"HOST": socket.gethostname().split(".")[0], "WORKERS": f"tb-w[1-{len(cfg['workers'])}]",
              "CPUS": cfg["cpus"], "MEMORY": cfg["memory_mb"], "IDLE": cfg["idle_seconds"],
              "SCRIPTS": HERE}
    with open(f"{HERE}/slurm.conf") as f:
        text = f.read()
    for name, value in values.items():
        text = text.replace(f"@{name}@", str(value))
    with open("/etc/slurm/slurm.conf", "w") as f:
        f.write(text)
    for name in ("gres.conf", "cgroup.conf", "slurmdbd.conf"):
        shutil.copyfile(f"{HERE}/{name}", f"/etc/slurm/{name}")
    os.chmod("/etc/slurm/slurmdbd.conf", 0o600)  # slurmdbd insists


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
    # Count from when the pod was created, not from now: RunPod restarts a controller that
    # crashes, and each restart would otherwise get the full time again.
    created = tb_machines.api(cfg, "GET", f"/v2/pods/{cfg['pod']}")["createdAt"]
    cfg["deadline"] = calendar.timegm(time.strptime(created[:19], "%Y-%m-%dT%H:%M:%S")) + cfg["max_hours"] * 3600
    os.makedirs("/var/lib/tb/slurmctld", exist_ok=True)
    save(cfg)
    try:
        if time.time() < cfg["deadline"]:
            run_cluster(cfg)
    finally:
        # Whatever happened, do not leave rented machines behind.
        tb_machines.main("stop", cfg["workers"])
    print("removing this pod", flush=True)
    tb_machines.api(cfg, "DELETE", f"/v2/pods/{cfg['pod']}")
    time.sleep(600)  # RunPod ends the container; exiting first would make it restart


def run_cluster(cfg):
    """Run Slurm. Returns when the work is finished or the time is up."""
    tb_machines.main("stop", cfg["workers"])  # left over from a controller that died
    start_munge(cfg)
    name_controller(cfg["address"])
    # Slurm looks up a worker's name whenever that worker has no pod. Without an answer it
    # keeps trying for over a minute and does nothing else, so give it a dummy one.
    with open("/etc/hosts", "a") as f:
        f.write(f"127.0.0.1 {' '.join(cfg['workers'])}\n")
    write_slurm_config(cfg)
    start_accounting()
    restarted = os.path.exists("/var/lib/tb/slurmctld/node_state")
    daemon = subprocess.Popen(["slurmctld", "-D"])
    wait_for(["scontrol", "ping"])
    # After a restart Slurm remembers workers that no longer exist and sends them jobs.
    # Switch them all off so its records match reality; interrupted jobs are requeued.
    # Only then: it holds up the first jobs by about a minute.
    if restarted:
        subprocess.run(["scontrol", "update", "nodename=ALL", "state=power_down_force",
                        "reason=controller restarted"], check=True)
    if cfg["submit"]:
        subprocess.run([f"{HERE}/tb_submit.py", *shlex.split(cfg["submit"])], check=True)

    while daemon.poll() is None:
        time.sleep(10)
        late = time.time() > cfg["deadline"]
        # A busy scheduler may not answer in time; that is not the same as an empty queue.
        queue = subprocess.run(["squeue", "-h"], capture_output=True, text=True)
        empty = queue.returncode == 0 and not queue.stdout.strip()
        # Without TB_SUBMIT someone is submitting by hand, so an empty queue means nothing.
        if late or (cfg["submit"] and empty):
            report = subprocess.run([f"{HERE}/tb_report.py"], capture_output=True, text=True)
            text = ("Stopped: the time limit was reached.\n" if late else "") + report.stdout + report.stderr
            print(text, flush=True)
            Store(cfg).write("logs/report.txt", text)
            daemon.terminate()
            daemon.wait()
            return
    raise RuntimeError(f"slurmctld ended with code {daemon.returncode}")


def has_job():
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"tb_worker.py" in f.read():
                    return True
        except OSError:  # it ended while we were looking
            pass
    return False


def worker(cfg):
    """Run slurmd. When this function ends, the pod deletes itself."""
    save(cfg)
    if cfg["solver"] == "gpu":
        subprocess.run(["nvidia-smi"], check=True)  # no working GPU: give up right away
    start_munge(cfg)
    name_controller(cfg["controller"])
    # No slurm.conf here: slurmd downloads it from the controller.
    # -b: report this start as the boot. A container shows its host's uptime, and Slurm
    # ignores a worker that seems to have booted before it was asked to start.
    daemon = subprocess.Popen(["slurmd", "-D", "-b", "--conf-server", "controller", "-N", cfg["node"]])
    last_job = time.time()
    while daemon.poll() is None:
        time.sleep(5)
        if has_job():
            last_job = time.time()
        elif time.time() - last_job > WORKER_IDLE_LIMIT:
            print("no job for too long, leaving", flush=True)
            daemon.terminate()
            return
    sys.exit(daemon.returncode)


if __name__ == "__main__":
    {"controller": controller, "worker": worker}[sys.argv[1]](settings(sys.argv[1]))
