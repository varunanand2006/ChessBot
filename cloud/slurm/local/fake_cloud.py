#!/usr/bin/env python3
"""A stand-in for RunPod on this computer: the few API calls the cluster makes, with
Docker containers instead of pods. It also creates the bucket in the stand-in for S3.

It copies what the scripts rely on: a pod's hostname is its id, other pods reach it as
<id>.runpod.internal, and a pod whose program ends disappears.

To test having no machines available:  touch /tmp/no-stock  in this container.
"""
import http.client
import json
import os
import random
import re
import socket
import string
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import boto3

KEY = os.environ["FAKE_RUNPOD_KEY"]
NETWORK = "chess-tb"


class DockerSocket(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect("/var/run/docker.sock")


def docker(method, path, body=None):
    c = DockerSocket("docker")
    c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    text = r.read().decode()
    if r.status >= 400 and not (method == "DELETE" and r.status in (404, 409)):
        raise RuntimeError(f"docker {method} {path}: {r.status} {text}")
    return json.loads(text) if text else None


def create(body):
    pod = "".join(random.choices(string.ascii_lowercase + string.digits, k=14))
    cpus, memory = body["gpu"]["minVcpuCountPerGpu"], body["gpu"]["minRamPerGpu"]
    docker("POST", f"/containers/create?name={pod}", {
        "Image": body["image"], "Hostname": pod, "Cmd": body["cmd"],
        "Env": [f"{k}={v}" for k, v in {**body["env"], "RUNPOD_POD_ID": pod}.items()],
        "Labels": {"pod": body["name"]},
        "HostConfig": {"NetworkMode": NETWORK, "Init": True, "NanoCpus": cpus * 10**9,
                       "Memory": memory * 10**9, "AutoRemove": body["restarts"]["terminateOnExit"]},
        "NetworkingConfig": {"EndpointsConfig": {NETWORK: {"Aliases": [f"{pod}.runpod.internal"]}}}})

    def boot():  # a real pod is not up yet when the API answers
        time.sleep(3)
        docker("POST", f"/containers/{pod}/start")
    threading.Thread(target=boot).start()
    return {"id": pod, "name": body["name"], "cost": 1.39, "status": "PROVISIONING"}


def list_pods():
    return [{"id": c["Names"][0][1:], "name": c["Labels"]["pod"], "status": "RUNNING"}
            for c in docker("GET", "/containers/json?all=1&filters=%7B%22label%22%3A%5B%22pod%22%5D%7D")]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_call(self):
        path = urlparse(self.path).path
        if self.headers["Authorization"] != f"Bearer {KEY}":
            return self.reply(401, {"detail": "bad key"})
        pod = re.fullmatch(r"/v2/pods/([a-z0-9-]+)", path)
        if self.command == "POST" and path == "/v2/pods":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open("/tmp/last-request.json", "w") as f:
                json.dump(body, f)
            if os.path.exists("/tmp/no-stock"):
                return self.reply(400, {"detail": "no machines with the requested resources"})
            return self.reply(201, create(body))
        if self.command == "GET" and path == "/v2/pods":
            return self.reply(200, {"pods": list_pods(), "pagination": {"nextCursor": None}})
        if self.command == "GET" and pod:
            return self.reply(200, {"id": pod[1], "createdAt": docker("GET", f"/containers/{pod[1]}/json")["Created"]})
        if self.command == "DELETE" and pod:
            docker("DELETE", f"/containers/{pod[1]}?force=1&v=1")
            return self.reply(204)
        self.reply(404, {"detail": "not found"})

    do_GET = do_POST = do_DELETE = handle_call


if __name__ == "__main__":
    s3 = boto3.client("s3")
    while True:
        try:
            if "chess-tb" not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
                s3.create_bucket(Bucket="chess-tb")
            break
        except Exception as e:  # the storage server is still starting
            print(e, flush=True)
            time.sleep(1)
    ThreadingHTTPServer(("", 8000), Handler).serve_forever()
