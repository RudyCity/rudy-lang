#!/usr/bin/env python3
"""HTTP client helper for tests/security/run_server_checks.sh.

Prints one `key=value` line per assertion input so the shell driver can decide
pass/fail. Exits non-zero only on an unexpected local failure.
"""
import socket
import struct
import sys
import threading
import time

PORT = int(sys.argv[1])
MODE = sys.argv[2]


def request(path, headers=None, timeout=10.0):
    s = socket.create_connection(("127.0.0.1", PORT), timeout)
    lines = ["GET %s HTTP/1.1" % path, "Host: 127.0.0.1", "Connection: close"]
    for k, v in (headers or {}).items():
        lines.append("%s: %s" % (k, v))
    s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
    chunks = []
    while True:
        try:
            b = s.recv(65536)
        except socket.timeout:
            break
        if not b:
            break
        chunks.append(b)
    s.close()
    return b"".join(chunks)


def timed_request(path, headers=None, timeout=10.0):
    started = time.monotonic()
    resp = request(path, headers, timeout)
    return resp, time.monotonic() - started


def status_of(resp):
    first = resp.split(b"\r\n", 1)[0].decode("latin-1")
    parts = first.split()
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0


if MODE == "auth":
    unauth = request("/p")
    wrong = request("/p", {"Authorization": "Bearer wrong"})
    right = request("/p", {"Authorization": "Bearer tok123"})
    print("status_unauth=%d" % status_of(unauth))
    print("status_wrong=%d" % status_of(wrong))
    print("status_ok=%d" % status_of(right))
    print("body_ok=%s" % ("yes" if b"SECRET" in right else "no"))
    print("leak_unauth=%s" % ("yes" if b"SECRET" in unauth else "no"))
elif MODE == "cors":
    resp = request("/p", {"Authorization": "Bearer tok123", "Origin": "https://evil.example"})
    header = b""
    for line in resp.split(b"\r\n"):
        if line.lower().startswith(b"access-control-allow-origin"):
            header = line
    print("acao=%s" % (header.decode("latin-1").strip() if header else "absent"))
elif MODE == "xff":
    # ip_filter is not mounted on this probe; the point is that a spoofed
    # forwarded header must not authenticate the request.
    resp = request("/p", {"X-Forwarded-For": "10.0.0.1"})
    print("status_xff_spoof=%d" % status_of(resp))
elif MODE == "reset":
    # Send an *authenticated* request for the large body, then hard-reset before
    # reading it, so the server is writing a 200 KB response into a dead socket.
    for _ in range(6):
        s = socket.create_connection(("127.0.0.1", PORT), 5)
        s.sendall(b"GET /big HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  b"Authorization: Bearer tok123\r\nConnection: close\r\n\r\n")
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()
    print("resets=6")
elif MODE == "followup":
    resp = request("/big", {"Authorization": "Bearer tok123"})
    print("status_followup=%d" % status_of(resp))
    print("body_bytes=%d" % len(resp))
elif MODE == "starve":
    # Worker-pool regression for `rudy serve`: a connection that sends nothing
    # must not stall another client (the shell driver starts the server).
    slow = socket.create_connection(("127.0.0.1", PORT), 5)
    time.sleep(0.3)

    resp, elapsed = timed_request("/health")
    print("slowloris_status=%d" % status_of(resp))
    print("slowloris_seconds=%.2f" % elapsed)

    statuses = []

    def hit():
        r, _ = timed_request("/health")
        statuses.append(status_of(r))

    threads = [threading.Thread(target=hit) for _ in range(2)]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    print("concurrent_statuses=%s" % ",".join(str(s) for s in statuses))
    print("concurrent_seconds=%.2f" % (time.monotonic() - started))
    slow.close()

    # Hard-reset clients while the server is writing: must not kill it (SIGPIPE).
    for _ in range(6):
        s = socket.create_connection(("127.0.0.1", PORT), 5)
        s.sendall(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()
    time.sleep(0.5)
    resp, _ = timed_request("/health")
    print("after_reset_status=%d" % status_of(resp))
else:
    print("unknown mode", file=sys.stderr)
    sys.exit(2)
