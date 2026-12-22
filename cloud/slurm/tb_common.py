"""Settings and table storage shared by the Slurm scripts.

/etc/tb.json is written when a machine starts (tb_start.py). Slurm does not pass a
machine's environment on to jobs or to its start/stop programs, so a file is the
one place they can all read.
"""
import json
import os
import shutil
import subprocess

CONFIG = "/etc/tb.json"
WANTED = "/var/lib/tb/wanted.json"  # every table ever asked for, for the report


def config():
    with open(CONFIG) as f:
        return json.load(f)


class Store:
    """Where finished tables live: a folder, or s3://bucket/prefix."""

    def __init__(self, root):
        self.root = root.rstrip("/")
        self.s3 = root.startswith("s3://")

    def names(self, folder=""):
        path = f"{self.root}/{folder}" if folder else self.root
        if self.s3:
            r = subprocess.run(["aws", "s3", "ls", path + "/"], capture_output=True, text=True)
            # `ls` also returns 1 for an empty prefix; a real failure says why.
            if r.returncode and r.stderr.strip():
                raise RuntimeError(f"cannot list {path}: {r.stderr.strip()}")
            return {line.split()[-1] for line in r.stdout.splitlines() if " PRE " not in line}
        return set(os.listdir(path)) if os.path.isdir(path) else set()

    def tables(self):
        return {n[:-3] for n in self.names() if n.endswith(".tb")}

    def get(self, name, local):
        """Copy out. The rename means a half-copied file is never seen as finished."""
        part = local + ".part"
        self._copy(f"{self.root}/{name}", part)
        os.replace(part, local)

    def put(self, local, name):
        target = f"{self.root}/{name}"
        if self.s3:
            self._copy(local, target)  # an S3 object only appears once complete
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            part = f"{target}.{os.uname().nodename}.part"
            shutil.copyfile(local, part)
            os.replace(part, target)

    def _copy(self, src, dst):
        if self.s3:
            subprocess.run(["aws", "s3", "cp", "--only-show-errors", src, dst], check=True)
        else:
            shutil.copyfile(src, dst)
