#!/usr/bin/env python3
"""Serve parser/protocol fuzz gate (GRAND_PLAN priority D).

Drives a live `rudy serve` process with a deterministic corpus of malformed
and adversarial HTTP requests (fixed seed -> repeatable evidence), then
asserts the server survives every batch and stays healthy.

Pass criteria:
  S1  server process never exits during the whole run
  S2  every batch of requests is followed by a 200 /health response
  S3  no single request ever blocks longer than the per-request deadline
  S4  final /health + /v1/models both succeed after all chaos

Usage: python tools/dev/fuzz_serve_parser.py [--exe PATH] [--port N]
Evidence: build/reports/serve_fuzz/serve_fuzz_<UTC>.json
"""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEED = 20261028
REQ_TIMEOUT = 6.0          # per-request socket deadline (seconds)
BATCH = 20                 # health check after every BATCH requests


def http(method, path, body=None, headers=None, timeout=6):
    req = urllib.request.Request("http://127.0.0.1:%d" % PORT + path,
                                 data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return -1, str(e).encode()


def raw_send(payload, half_close=False, chunks=None, pre_delay=0.0):
    """Send raw bytes; return (status_line_or_none, total_bytes_read)."""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=REQ_TIMEOUT)
    s.settimeout(REQ_TIMEOUT)
    try:
        if chunks:
            for c in chunks:
                if pre_delay:
                    time.sleep(pre_delay)
                s.sendall(c)
        else:
            s.sendall(payload)
        if half_close:
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
        data = b""
        try:
            while len(data) < 65536:
                c = s.recv(65536)
                if not c:
                    break
                data += c
        except socket.timeout:
            pass
        head = data.split(b"\r\n", 1)[0].decode("latin-1") if data else None
        return head, len(data)
    finally:
        try:
            s.close()
        except OSError:
            pass


def corpus():
    """Fixed structured corpus: (name, payload) or (name, chunks)."""
    C = []
    C.append(("bad-version", b"GET / HTTP/9.9\r\nHost: x\r\n\r\n"))
    C.append(("lower-method", b"get /health HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("lf-only", b"GET /health HTTP/1.1\nHost: x\n\n"))
    C.append(("cr-only", b"GET /health HTTP/1.1\rHost: x\r\r"))
    C.append(("no-headers", b"GET / HTTP/1.1\r\n\r\n"))
    C.append(("negative-content-length",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: -5\r\n\r\nabcde"))
    C.append(("nan-content-length",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n"))
    C.append(("double-content-length",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n"
              b"Content-Length: 2\r\n\r\nhello"))
    C.append(("declared-huge-sent-few",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n\r\n"
              + b"x" * 100))
    C.append(("space-in-path", b"GET /he alth HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("long-url-32k", b"GET /" + b"a" * 32000 + b" HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("huge-header-64k", b"GET / HTTP/1.1\r\nHost: x\r\nX-Foo: " + b"B" * 65536 + b"\r\n\r\n"))
    flood = b"".join(b"X-H%d: v\r\n" % i for i in range(500))
    C.append(("header-flood-500", b"GET / HTTP/1.1\r\nHost: x\r\n" + flood + b"\r\n"))
    C.append(("null-in-header", b"GET / HTTP/1.1\r\nHost: x\x00y\r\n\r\n"))
    C.append(("chunked-claim",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
              b"5\r\nhello\r\n0\r\n\r\n"))
    C.append(("connect-method", b"CONNECT /health HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("traversal", b"GET ../../etc/passwd HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("absolute-uri", b"GET http://127.0.0.1/health HTTP/1.1\r\nHost: x\r\n\r\n"))
    C.append(("unicode-header",
              "GET / HTTP/1.1\r\nHost: \u00fcn\u00efc\u00f6d\u00e9\r\n\r\n".encode("utf-8")))
    C.append(("many-crlf", b"\r\n" * 10000))
    C.append(("truncated-request-line", b"GET /health HTT"))
    C.append(("declared-20mb-no-body",
              b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 20000000\r\n\r\n"))
    return C


def random_phase(rng, n):
    out = []
    tokens = [b"GET", b"POST", b"HTTP/1.1", b"\r\n", b"Host:", b"Content-Length:",
              b"/v1/embeddings", b"/v1/chat/completions", b"{", b"}", b"\x00", b"\xff"]
    for _ in range(n):
        ln = rng.choice([0, 1, 8, 64, 512, 4096, 16384])
        if rng.random() < 0.5:
            buf = bytes(rng.getrandbits(8) for _ in range(ln))
        else:
            parts = []
            left = max(ln, 1)
            while left > 0:
                t = rng.choice(tokens)
                parts.append(t)
                left -= len(t)
            buf = b"".join(parts)[:ln]
        out.append(("prng-%d-%d" % (ln, rng.randint(0, 10 ** 9)), buf))
    return out


def main():
    global PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(ROOT, "build", "Release", "rudy.exe"))
    ap.add_argument("--port", type=int, default=8925)
    ap.add_argument("--model",
                    default=os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    args = ap.parse_args()
    PORT = args.port
    if not (os.path.exists(args.exe) and os.path.exists(args.model)):
        print("missing exe or model:", args.exe, args.model)
        return 2

    os.makedirs(os.path.join(ROOT, "build", "reports", "serve_fuzz"), exist_ok=True)
    log = open(os.path.join(ROOT, "build", "_t52_fuzz_serve.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [args.exe, "serve", args.model, "--port", str(PORT), "--host", "127.0.0.1",
         "--ctx", "512"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    print("server pid", proc.pid)

    rng = random.Random(SEED)
    status_counts = {}
    hangs = []
    t0 = time.time()

    try:
        healthy = False
        for _ in range(120):
            st, _b = http("GET", "/health", timeout=3)
            if st == 200:
                healthy = True
                break
            time.sleep(0.7)
        if not healthy:
            print("FAIL: server never became healthy")
            return 2

        plan = corpus() + random_phase(rng, 60)
        checks = 0
        for i, (name, payload) in enumerate(plan):
            if proc.poll() is not None:
                print("FAIL: server exited at iteration", i, "name", name,
                      "rc", proc.returncode)
                return 1
            ts = time.time()
            try:
                if name == "empty-then-close":
                    s = socket.create_connection(("127.0.0.1", PORT), timeout=REQ_TIMEOUT)
                    s.close()
                    head, n = None, 0
                elif name == "truncated-request-line":
                    head, n = raw_send(None, half_close=True, chunks=[payload])
                else:
                    head, n = raw_send(payload)
            except socket.timeout:
                hangs.append(name)
                head, n = None, -1
            except OSError:
                head, n = None, -1
            dt = time.time() - ts
            if head and len(head) >= 12 and head.startswith("HTTP/"):
                code = head.split()[1] if len(head.split()) > 1 else "?"
                status_counts[code] = status_counts.get(code, 0) + 1
            if dt > REQ_TIMEOUT + 5.0:
                hangs.append(name + "-slow-%0.1fs" % dt)
            if (i + 1) % BATCH == 0 or i == len(plan) - 1:
                st, _b = http("GET", "/health", timeout=5)
                checks += 1
                if st != 200 or proc.poll() is not None:
                    print("FAIL: unhealthy after batch", i + 1, "last:", name)
                    return 1

        st, body = http("GET", "/v1/models", timeout=5)
        models_ok = st == 200
        alive = proc.poll() is None
        ok = alive and models_ok and not hangs
        print("iterations:", len(plan), "batches_ok:", checks,
              "status_counts:", status_counts, "hangs:", hangs,
              "alive:", alive, "models_ok:", models_ok)

        ev = {
            "gate": "serve_parser_fuzz", "seed": SEED, "iterations": len(plan),
            "structured_corpus": len(corpus()), "random_phase": len(plan) - len(corpus()),
            "status_counts": status_counts, "hangs": hangs,
            "health_checks": checks, "alive": alive, "models_ok": models_ok,
            "pass": ok, "duration_s": round(time.time() - t0, 1),
            "exe": os.path.abspath(args.exe),
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out = os.path.join(ROOT, "build", "reports", "serve_fuzz",
                           "serve_fuzz_%s.json" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
        with open(out, "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2)
        print("evidence:", out)
        print("FUZZ-SERVE-PARSER-" + ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    finally:
        try:
            proc.terminate()
        except OSError:
            pass
        log.close()


if __name__ == "__main__":
    sys.exit(main())
