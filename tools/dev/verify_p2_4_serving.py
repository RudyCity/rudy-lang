#!/usr/bin/env python3
"""P2-4 chaos + verification suite for `rudy serve`.

Starts the freshly built engine on 127.0.0.1:8923 with the local qwen
0.5B Q4_K_M model and runs the acceptance battery:

  T1  /health returns 200 + valid JSON
  T2  /v1/models returns 200 + valid JSON
  T3  small embeddings -> 200, numeric array, finite floats
  T4  600 KB embeddings body -> 200 with full prompt_tokens (proves the
      receive buffer grew past the old 512 KB cap instead of truncating)
  T5  17 MB declared body -> structured 413 envelope (code=body_size_limit)
  T6  declared 50000 bytes, client sends 1000 then half-closes
      -> structured 400 envelope (code=incomplete_body)
  T7  model name containing a JSON quote -> 404 envelope that is still
      VALID JSON (regression for the raw-interpolation injection)
  T8  chat completion non-stream -> 200, choices[0].message.content, usage
  T9  chat stream, client disconnects mid-stream -> server must survive
  T10 /health again -> 200 (alive and consistent after the chaos pass)

Usage: python tools/dev/verify_p2_4_serving.py
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
MODEL = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
PORT = 8923
BASE = "http://127.0.0.1:%d" % PORT

results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print("[%s] %-28s %s" % ("PASS" if ok else "FAIL", name, detail))


def http(method, path, body=None, headers=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=body, method=method,
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def valid_json(b):
    return json.loads(b.decode("utf-8", "replace"))


def raw_socket():
    s = socket.create_connection(("127.0.0.1", PORT), timeout=15)
    s.settimeout(15)
    return s


def wait_health(deadline_s=240):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            st, body = http("GET", "/health", timeout=3)
            if st == 200:
                return True
        except Exception:
            pass
        time.sleep(0.7)
    return False


def main():
    if not os.path.exists(EXE):
        print("engine not found:", EXE); return 2
    if not os.path.exists(MODEL):
        print("model not found:", MODEL); return 2

    logf = open(os.path.join(ROOT, "build", "_p24_serve.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [EXE, "serve", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "--ctx", "1024"],
        stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    print("server pid", proc.pid, "- waiting for model load...")
    try:
        if not wait_health():
            print("server did not become healthy; log tail:")
            logf.flush()
            print(open(os.path.join(ROOT, "build", "_p24_serve.log"), encoding="utf-8", errors="replace").read()[-2500:])
            return 2

        # T1 health
        st, body = http("GET", "/health")
        try:
            j = valid_json(body)
            ok = st == 200 and j.get("status") == "ok"
            record("T1 health", ok, "%s status=%s" % (st, j.get("status")))
        except Exception as e:
            record("T1 health", False, "invalid JSON: %s" % e)

        # T2 models
        st, body = http("GET", "/v1/models")
        try:
            j = valid_json(body)
            ok = st == 200 and isinstance(j.get("data"), list) and len(j["data"]) >= 1
            record("T2 models", ok, "%s %d model(s)" % (st, len(j.get("data", []))))
        except Exception as e:
            record("T2 models", False, "invalid JSON: %s" % e)

        # T3 small embeddings (no "model" field: single-model server)
        st, body = http("POST", "/v1/embeddings",
                        json.dumps({"input": "hello world"}).encode(),
                        {"Content-Type": "application/json"})
        try:
            j = valid_json(body)
            emb = j["data"][0]["embedding"]
            finite = all(isinstance(v, (int, float)) and abs(v) < 1e308 for v in emb)
            ok = st == 200 and isinstance(emb, list) and finite
            record("T3 embeddings small", ok, "%s dim=%d" % (st, len(emb)))
        except Exception as e:
            record("T3 embeddings small", False, "bad response: %s" % e)

        # T4 600 KB body: the receive buffer must grow past the old 512 KB
        # cap (full body arrives), and the oversized embedding input must be
        # refused with a structured 413 instead of the old behaviors
        # (silent truncation, or a GGML_ASSERT abort on the llama
        # single-batch decode path). A 413 with code=input_too_long proves
        # the whole body arrived - an incomplete one would answer 400.
        big = "word " * 120000  # 600,000 bytes
        st, body = http("POST", "/v1/embeddings",
                        json.dumps({"input": big}).encode(),
                        {"Content-Type": "application/json"}, timeout=90)
        try:
            j = valid_json(body)
            code = j.get("error", {}).get("code")
            ok = st == 413 and code == "input_too_long"
            record("T4 big body handled", ok, "%s code=%s" % (st, code))
        except Exception as e:
            record("T4 big body handled", False, "bad response: %s" % e)

        # T5 oversized -> 413 structured envelope
        s = raw_socket()
        try:
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Type: application/json\r\nContent-Length: 17000000\r\n\r\n")
            s.sendall(b"x" * 65536)
            resp = b""
            try:
                while b"}" not in resp:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    resp += chunk
            except socket.timeout:
                pass
            head = resp.split(b"\r\n", 1)[0].decode("utf-8", "replace") if resp else ""
            body = resp.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in resp else b""
            try:
                j = valid_json(body)
                code = j.get("error", {}).get("code")
            except Exception:
                code = None
            record("T5 oversized 413", " 413" in head and code == "body_size_limit",
                   "%s code=%s" % (head, code))
        except Exception as e:
            record("T5 oversized 413", False, "exception: %s" % e)
        finally:
            s.close()

        # T6 incomplete body -> 400 structured envelope
        s = raw_socket()
        try:
            s.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Type: application/json\r\nContent-Length: 50000\r\n\r\n")
            s.sendall(b'{"input":"' + b"a" * 980)
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            resp = b""
            try:
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    resp += chunk
                    if b"}" in resp:
                        break
            except socket.timeout:
                pass
            head = resp.split(b"\r\n", 1)[0].decode("utf-8", "replace") if resp else ""
            body = resp.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in resp else b""
            try:
                j = valid_json(body)
                code = j.get("error", {}).get("code")
            except Exception:
                code = None
            record("T6 incomplete 400", " 400" in head and code == "incomplete_body",
                   "%s code=%s" % (head, code))
        except Exception as e:
            record("T6 incomplete 400", False, "exception: %s" % e)
        finally:
            s.close()

        # T7 model name with JSON-breaking characters -> still valid JSON
        st, body = http("POST", "/v1/chat/completions",
                        json.dumps({"model": 'a"}bad\\x', "messages": [
                            {"role": "user", "content": "hi"}]}).encode(),
                        {"Content-Type": "application/json"})
        try:
            j = valid_json(body)
            msg = j.get("error", {}).get("message", "")
            ok = st == 404 and 'a"}bad\\x' in msg
            record("T7 injection-safe 404", ok, "%s msg=%r" % (st, msg[:60]))
        except Exception as e:
            record("T7 injection-safe 404", False, "INVALID JSON: %s" % e)

        # T8 chat completion non-stream
        st, body = http("POST", "/v1/chat/completions",
                        json.dumps({"messages": [
                            {"role": "user", "content": "Say OK and nothing else."}],
                            "max_tokens": 16, "stream": False}).encode(),
                        {"Content-Type": "application/json"}, timeout=120)
        try:
            j = valid_json(body)
            content = j["choices"][0]["message"]["content"]
            usage = j["usage"]
            ok = (st == 200 and isinstance(content, str)
                  and isinstance(usage["total_tokens"], int))
            record("T8 chat non-stream", ok, "%s out=%r" % (st, content[:40]))
        except Exception as e:
            record("T8 chat non-stream", False, "bad response: %s" % e)

        # T9 stream + abrupt client disconnect
        s = raw_socket()
        try:
            payload = json.dumps({"messages": [
                {"role": "user", "content": "Count from 1 to 50 slowly."}],
                "max_tokens": 120, "stream": True}).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Type: application/json\r\nContent-Length: "
                      + str(len(payload)).encode() + b"\r\n\r\n" + payload)
            seen = 0
            try:
                while seen < 2:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    seen += chunk.count(b"data: ")
            except socket.timeout:
                pass
            s.close()  # abrupt disconnect mid-stream
            record("T9 stream disconnect", seen >= 1, "received %d SSE chunks before close" % seen)
        except Exception as e:
            record("T9 stream disconnect", False, "exception: %s" % e)

        time.sleep(1.0)

        # T10 server still alive
        st, body = http("GET", "/health", timeout=10)
        try:
            j = valid_json(body)
            ok = st == 200 and j.get("status") == "ok"
            record("T10 alive after chaos", ok, "%s status=%s" % (st, j.get("status")))
        except Exception as e:
            record("T10 alive after chaos", False, "invalid JSON: %s" % e)

    finally:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        logf.close()

    failed = [r for r in results if not r[1]]
    print("\n%d/%d passed" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
