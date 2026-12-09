"""Relay SPARK's loopback OpenAI requests between two Slurm jobs via a private directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import ipaddress
import socket
import ssl
import subprocess
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def publish(path: Path, data: bytes) -> None:
    """Make a complete message visible in one rename on the shared filesystem."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def loopback(port: int, path: str, data: bytes | None = None) -> tuple[int, bytes]:
    request = Request(f"http://127.0.0.1:{port}/v1/{path}", data=data,
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]})
    try:
        with urlopen(request, timeout=180) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def respond(file: Path, port: int) -> None:
    try:
        is_get = file.name.endswith(".get.request")
        code, body = loopback(port, "models" if is_get else "chat/completions",
                              None if is_get else file.read_bytes())
    except OSError as exc:
        code, body = 503, json.dumps({"error": str(exc)}).encode()
    publish(file.with_suffix(".response"), str(code).encode() + b"\n" + body)
    file.unlink(missing_ok=True)


def serve(root: Path, port: int, idle: int) -> None:
    status, body = loopback(port, "models")
    if status != 200 or os.environ["SPARK_LLM_MODEL"] not in [x["id"] for x in json.loads(body)["data"]]:
        raise RuntimeError("Unexpected upstream model")
    heartbeat = root/"heartbeat"
    heartbeat.touch()
    publish(root/"ready.json", body)
    last = time.monotonic()
    next_heartbeat = last
    active = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while True:
            if time.monotonic() >= next_heartbeat:
                heartbeat.touch()
                next_heartbeat = time.monotonic() + 5
            # Surface backend I/O failures to Slurm. Model-specific HTTP errors go to the caller.
            for request, future in list(active.items()):
                if future.done():
                    future.result()
                    del active[request]
            for request in root.glob("*.request"):
                if request not in active:
                    active[request] = pool.submit(respond, request, port)
            if active:
                last = time.monotonic()
            elif (root/"stop").exists() or time.monotonic()-last >= idle:
                break
            time.sleep(0.25)


def proxy(root: Path, port: int, external: bool = False) -> None:
    """Use mutual TLS for every cross-node request and loopback for the native simulator."""
    context = None
    upstream_url = None
    address = "127.0.0.1"
    if external:
        address = socket.gethostbyname(socket.gethostname())
        if not ipaddress.ip_address(address).is_private:
            raise ValueError("Refusing to bind outside the cluster's private network")
        for role in ("server", "client"):
            settings = ["-addext", f"subjectAltName=IP:{address}"] if role == "server" else []
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                            "-keyout", str(root/(role+".key")), "-out", str(root/(role+".pem")),
                            "-days", "1", "-subj", "/CN=placement-"+role, *settings],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(root/"server.pem", root/"server.key")
        context.load_verify_locations(cafile=root/"client.pem")
        context.verify_mode = ssl.CERT_REQUIRED
        context.minimum_version = ssl.TLSVersion.TLSv1_3
    elif (root/"endpoint.json").is_file():
        endpoint = json.loads((root/"endpoint.json").read_text())
        upstream_url = f"https://{endpoint['ip']}:{endpoint['port']}"
        context = ssl.create_default_context(cafile=root/"server.pem")
        context.load_cert_chain(root/"client.pem", root/"client.key")
        context.minimum_version = ssl.TLSVersion.TLSv1_3

    class Handler(BaseHTTPRequestHandler):
        def relay(self, method: str) -> None:
            if (method, self.path) not in {("get", "/v1/models"), ("post", "/v1/chat/completions")}:
                self.send_error(404)
                return
            if not external and method == "post" and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + os.environ["OPENAI_API_KEY"]):
                self.send_error(401)
                return
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if upstream_url is not None:
                req = Request(upstream_url+self.path, data=data if method == "post" else None,
                              headers={"Content-Type": "application/json"})
                try:
                    with urlopen(req, context=context, timeout=210) as incoming:
                        status, body = incoming.status, incoming.read()
                except HTTPError as exc:
                    status, body = exc.code, exc.read()
                except OSError as exc:
                    self.send_error(503, str(exc))
                    return
                self.reply(status, body)
                return
            request = root/(uuid4().hex + "." + method + ".request")
            response = request.with_suffix(".response")
            publish(request, data)
            deadline = time.monotonic()+(90 if method == "get" else 240)
            while not response.exists():
                if (time.monotonic() > deadline or (root/"closed").exists()
                        or time.time() - (root/"heartbeat").stat().st_mtime > 75):
                    self.send_error(503, "Shared planner unavailable")
                    return
                time.sleep(0.2)
            status, body = response.read_bytes().split(b"\n", 1)
            response.unlink()
            self.reply(int(status), body)

        def reply(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.relay("get")

        def do_POST(self):
            self.relay("post")

    httpd = ThreadingHTTPServer((address, port), Handler)
    if external:
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        publish(root/"endpoint.json", json.dumps({"ip": address, "port": port, "tls": "mutual"}).encode())
    httpd.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["serve", "proxy", "secure"])
    p.add_argument("directory", type=Path)
    p.add_argument("port", type=int)
    p.add_argument("--idle-seconds", type=int, default=1200)
    args = p.parse_args()
    st = args.directory.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Shared planner directory must be owned by this user and mode 0700")
    if args.mode == "serve":
        serve(args.directory, args.port, args.idle_seconds)
    else:
        os.umask(0o077)
        proxy(args.directory, args.port, external=args.mode == "secure")
