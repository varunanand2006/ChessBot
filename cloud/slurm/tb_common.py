"""Settings and table storage shared by the Slurm scripts.

/etc/tb.json is written when a machine starts (tb_start.py). Slurm does not pass a
machine's environment on to jobs or to its start/stop programs, so a file is the
one place they can all read. It holds keys, so only root can read it.
"""
import json
import os

import boto3

CONFIG = "/etc/tb.json"
WANTED = "/var/lib/tb/wanted.json"  # every table ever asked for, for the report


def config():
    with open(CONFIG) as f:
        return json.load(f)


class Store:
    """Where finished tables live: s3://bucket/prefix."""

    def __init__(self, cfg):
        self.bucket, _, prefix = cfg["store"].removeprefix("s3://").partition("/")
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.s3 = boto3.client("s3", **cfg["aws"])

    def names(self, folder=""):
        """File names directly inside a folder."""
        path = self.prefix + (folder + "/" if folder else "")
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=path, Delimiter="/")
        return {o["Key"][len(path):] for page in pages for o in page.get("Contents", [])}

    def tables(self):
        return {n[:-3] for n in self.names() if n.endswith(".tb")}

    def get(self, name, local):
        """Download. The rename means a half-copied file is never seen as finished."""
        self.s3.download_file(self.bucket, self.prefix + name, local + ".part")
        os.replace(local + ".part", local)

    def put(self, local, name):
        """Upload. An S3 object only appears once it is complete."""
        self.s3.upload_file(local, self.bucket, self.prefix + name)

    def read(self, name):
        """A small text file, or "" if there is none."""
        if name.rpartition("/")[2] not in self.names(name.rpartition("/")[0]):
            return ""
        return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + name)["Body"].read().decode()

    def write(self, name, text):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + name, Body=text.encode())
