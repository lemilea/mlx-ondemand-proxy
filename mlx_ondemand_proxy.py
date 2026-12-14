#!/usr/bin/env python3
"""Zero-dependency on-demand proxy for local OpenAI-compatible LLM servers (MLX, llama.cpp, vLLM, etc.).

Keeps unified memory / VRAM free when idle: starts your heavy local model server on the
first `/v1/...` request, streams responses through, and terminates the server cleanly after
`LLM_IDLE_SECONDS` of inactivity.

Endpoints:
  GET  /health          Proxy and child server status (never wakes the model)
  GET  /v1/models       Static model list (never wakes the model)
  POST /v1/...          Wakes the model server if needed, then streams the request through
  POST /admin/load      Start the model server immediately
  POST /admin/unload    Stop the model server immediately
"""
from __future__ import annotations

import http.client
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser("~")
CACHE_DIR = os.path.join(HOME, ".cache", "mlx-ondemand-proxy")

LISTEN_HOST = os.environ.get("LLM_PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("LLM_PROXY_PORT", "8002"))
CHILD_HOST = os.environ.get("LLM_CHILD_HOST", "127.0.0.1")
CHILD_PORT = int(os.environ.get("LLM_CHILD_PORT", "18002"))
IDLE_SECONDS = int(os.environ.get("LLM_IDLE_SECONDS", "120"))
START_TIMEOUT = int(os.environ.get("LLM_START_TIMEOUT", "300"))
MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "local-model")
WORK_DIR = os.environ.get("LLM_WORK_DIR", os.getcwd())
LOG = os.environ.get("LLM_PROXY_LOG", os.path.join(CACHE_DIR, "proxy.log"))
CHILD_LOG = os.environ.get("LLM_CHILD_LOG", os.path.join(CACHE_DIR, "server.log"))
HEALTH_PATH = os.environ.get("LLM_HEALTH_PATH", "/v1/models")

_DEFAULT_CMD = f"mlx_lm.server --model {shlex.quote(MODEL_NAME)} --host {CHILD_HOST} --port {CHILD_PORT}"
CHILD_CMD = shlex.split(os.environ.get("LLM_SERVER_CMD", _DEFAULT_CMD))

HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}

_child: subprocess.Popen | None = None
_lock = threading.Lock()      # guards starting/stopping the child
_state = threading.Lock()     # guards the counters below
_active = 0
_last = time.time()
_stopping = threading.Event()


def log(msg: str) -> None:
    line = "%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        if os.path.exists(LOG) and os.path.getsize(LOG) > 1_000_000:
            with open(LOG, "rb") as f:
                tail = f.read()[-200_000:]
            with open(LOG, "wb") as f:
                f.write(tail)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def touch() -> None:
    global _last
    with _state:
        _last = time.time()


def child_alive() -> bool:
    c = _child
    return c is not None and c.poll() is None


def child_ready() -> bool:
    try:
        c = http.client.HTTPConnection(CHILD_HOST, CHILD_PORT, timeout=3)
        c.request("GET", HEALTH_PATH)
        r = c.getresponse()
        r.read()
        c.close()
        return r.status == 200
    except Exception:
        return False


def _stop_locked(reason: str) -> None:
    """Stop the child process. Caller must hold `_lock`."""
    global _child
    c = _child
    if c is None:
        return
    if c.poll() is None:
        log("stopping model server pid=%s (%s)" % (c.pid, reason))
        try:
            c.terminate()
        except ProcessLookupError:
            pass
        try:
            c.wait(timeout=20)
        except subprocess.TimeoutExpired:
            c.kill()
            try:
                c.wait(timeout=10)
            except Exception:
                pass
    _child = None


def ensure_child() -> bool:
    """Ensure the backend model server is running and ready."""
    global _child
    with _lock:
        if child_alive() and child_ready():
            return True
        t0 = time.time()
        if not child_alive():
            os.makedirs(os.path.dirname(CHILD_LOG), exist_ok=True)
            logf = open(CHILD_LOG, "ab")
            _child = subprocess.Popen(
                CHILD_CMD,
                cwd=WORK_DIR,
                stdout=logf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            log("starting model server pid=%s on %s:%s" % (_child.pid, CHILD_HOST, CHILD_PORT))
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline:
            if _child is None or _child.poll() is not None:
                code = None if _child is None else _child.returncode
                log("model server exited early code=%s" % code)
                _child = None
                return False
            if child_ready():
                log("model server ready after %.1fs" % (time.time() - t0))
                return True
            time.sleep(0.5)
        log("model server start timed out")
        _stop_locked("start timeout")
        return False


def idle_loop() -> None:
    while not _stopping.is_set():
        time.sleep(5)
        with _state:
            quiet = _active == 0 and time.time() - _last > IDLE_SECONDS
        if quiet and child_alive():
            with _lock:
                with _state:
                    quiet = _active == 0 and time.time() - _last > IDLE_SECONDS
                if quiet and child_alive():
                    _stop_locked("idle > %ss" % IDLE_SECONDS)


def status() -> dict:
    with _state:
        act = _active
        idle_for = time.time() - _last
    alive = child_alive()
    return {
        "state": "loaded" if alive else "unloaded",
        "child_pid": _child.pid if alive and _child is not None else None,
        "active_requests": act,
        "idle_seconds": round(idle_for),
        "idle_limit_seconds": IDLE_SECONDS,
        "listen": "%s:%s" % (LISTEN_HOST, LISTEN_PORT),
        "child": "%s:%s" % (CHILD_HOST, CHILD_PORT),
        "model": MODEL_NAME,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "mlx-ondemand-proxy"

    def log_message(self, *args) -> None:
        pass

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = b""
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    break
                size = int(line.split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    break
                out += self.rfile.read(size)
                self.rfile.readline()
            return out
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/health", "/healthz"):
            return self._json(200, status())
        if path in ("/v1/models", "/models"):
            return self._json(
                200,
                {
                    "object": "list",
                    "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "local"}],
                },
            )
        return self._json(404, {"error": {"message": "not found", "type": "not_found_error"}})

    def do_POST(self) -> None:
        global _active
        path = self.path.split("?")[0]
        if path == "/admin/unload":
            with _lock:
                _stop_locked("admin unload")
            return self._json(200, status())
        if path == "/admin/load":
            touch()
            ok = ensure_child()
            touch()
            return self._json(200 if ok else 503, status())
        if not path.startswith("/v1/"):
            return self._json(404, {"error": {"message": "not found", "type": "not_found_error"}})
        body = self._read_body()
        with _state:
            _active += 1
        touch()
        try:
            self._proxy("POST", body)
        finally:
            with _state:
                _active -= 1
            touch()

    def _proxy(self, method: str, body: bytes) -> None:
        t0 = time.time()
        if not ensure_child():
            return self._json(
                503,
                {"error": {"message": "Model server failed to start; see proxy/server logs", "type": "server_error"}},
            )
        conn = None
        try:
            conn = http.client.HTTPConnection(CHILD_HOST, CHILD_PORT, timeout=3600)
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdrs["Content-Length"] = str(len(body))
            conn.request(method, self.path, body=body, headers=hdrs)
            resp = conn.getresponse()
        except Exception as exc:
            log("upstream error %r" % (exc,))
            if conn:
                conn.close()
            return self._json(502, {"error": {"message": "upstream error: %s" % exc, "type": "server_error"}})
        try:
            clen = resp.getheader("Content-Length")
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in HOP or k.lower() in ("date", "server"):
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            if clen is not None:
                self.send_header("Content-Length", clen)
            else:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while True:
                data = resp.read1(65536)
                if not data:
                    break
                if clen is None:
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                else:
                    self.wfile.write(data)
                self.wfile.flush()
                touch()
            if clen is None:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            log("%s %s -> %s in %.1fs" % (method, self.path.split("?")[0], resp.status, time.time() - t0))
        except (BrokenPipeError, ConnectionResetError):
            log("client disconnected mid-response (%s %s)" % (method, self.path.split("?")[0]))
        finally:
            conn.close()
            self.close_connection = True


def main() -> None:
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        return
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    srv.daemon_threads = True
    srv.request_queue_size = 64
    threading.Thread(target=idle_loop, daemon=True).start()

    def shutdown(signum, frame) -> None:
        log("signal %s: shutting down" % signum)
        _stopping.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    log(
        "on-demand proxy listening on %s:%s (idle limit %ss, child %s:%s)"
        % (LISTEN_HOST, LISTEN_PORT, IDLE_SECONDS, CHILD_HOST, CHILD_PORT)
    )
    try:
        srv.serve_forever()
    finally:
        with _lock:
            _stop_locked("proxy exit")
        log("proxy stopped")


if __name__ == "__main__":
    main()
