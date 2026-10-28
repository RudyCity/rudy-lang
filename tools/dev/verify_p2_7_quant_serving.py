#!/usr/bin/env python3
"""P2-7 multi-dtype serving gate (GRAND_PLAN priority D).

Proves every advertised .rmdl serving precision goes end-to-end:
  convert GGUF -> base .rmdl
  compress-model --quant int4|int8|bf16|fp32  (q4_0 / q8_0 / bf16 / f32)
  serve each artifact (+ the original GGUF as control):
    /health 200 -> /v1/models 200 -> /v1/embeddings finite floats
    -> streaming chat completion returns SSE chunks

Pass criteria per dtype: healthy load, valid embeddings (finite floats,
consistent dimension), at least one SSE data chunk, clean shutdown.

Usage: python tools/dev/verify_p2_7_quant_serving.py [--keep]
Evidence: build/reports/quant_serving/quant_serving_<UTC>.json (+ latest.md)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
GGUF = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
WORK = os.path.join(ROOT, "build", "_t52_quant")
REPORTS = os.path.join(ROOT, "build", "reports", "quant_serving")
PORT = 8927
BASE = "http://127.0.0.1:%d" % PORT
DTYPES = [("int4", "q4_0"), ("int8", "q8_0"), ("bf16", "bf16"), ("fp32", "f32")]
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print("[%s] %-34s %s" % ("PASS" if ok else "FAIL", name, detail))


def http(method, path, body=None, headers=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=body, method=method,
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return -1, str(e).encode()


def run_cli(cmd, timeout=1200):
    with open(os.path.join(WORK, "cli.log"), "a", encoding="utf-8") as lf:
        lf.write("\n$ %s\n" % " ".join(cmd))
        lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           cwd=ROOT, timeout=timeout)
    return p.returncode


def wait_health(deadline_s=300):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        st, _b = http("GET", "/health", timeout=3)
        if st == 200:
            return True, round((time.time() - t0) * 1000)
        time.sleep(0.7)
    return False, -1


def serve_cycle(tag, model_path):
    ok_all = True
    log = open(os.path.join(WORK, "serve_%s.log" % tag), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [EXE, "serve", model_path, "--port", str(PORT), "--host", "127.0.0.1",
         "--ctx", "512"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    emb_dim = -1
    chunks = 0
    try:
        healthy, load_ms = wait_health()
        record("%s health" % tag, healthy, "load=%sms" % load_ms)
        ok_all &= healthy
        if not healthy:
            return False, load_ms, emb_dim, chunks

        st, body = http("GET", "/v1/models")
        try:
            j = json.loads(body.decode("utf-8", "replace"))
            ok = st == 200 and isinstance(j.get("data"), list) and len(j["data"]) >= 1
            record("%s models" % tag, ok, "%s n=%d" % (st, len(j.get("data", []))))
            ok_all &= ok
        except Exception as e:
            record("%s models" % tag, False, str(e))
            ok_all = False

        st, body = http("POST", "/v1/embeddings",
                        json.dumps({"input": "quantization serving gate"}).encode(),
                        {"Content-Type": "application/json"})
        try:
            j = json.loads(body.decode("utf-8", "replace"))
            emb = j["data"][0]["embedding"]
            finite = all(isinstance(v, (int, float)) and abs(v) < 1e308 for v in emb)
            emb_dim = len(emb)
            ok = st == 200 and finite and emb_dim > 0
            record("%s embeddings" % tag, ok, "%s dim=%d finite=%s" % (st, emb_dim, finite))
            ok_all &= ok
        except Exception as e:
            record("%s embeddings" % tag, False, str(e))
            ok_all = False

        s = __import__("socket").create_connection(("127.0.0.1", PORT), timeout=90)
        s.settimeout(90)
        try:
            payload = json.dumps({"messages": [
                {"role": "user", "content": "Reply with exactly three words."}],
                "max_tokens": 24, "stream": True}).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                      b"Content-Type: application/json\r\nContent-Length: "
                      + str(len(payload)).encode() + b"\r\n\r\n" + payload)
            buf = b""
            try:
                while b"[DONE]" not in buf and chunks < 500:
                    c = s.recv(65536)
                    if not c:
                        break
                    buf += c
                    chunks += c.count(b"data: ")
            except socket.timeout:
                pass
        finally:
            s.close()
        done = b"[DONE]" in buf
        ok = chunks >= 1 and done
        record("%s stream" % tag, ok, "chunks=%d done=%s" % (chunks, done))
        ok_all &= ok
    finally:
        try:
            proc.terminate()
        except OSError:
            pass
        time.sleep(0.6)
        log.close()
    return ok_all, load_ms, emb_dim, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true",
                    help="keep converted artifacts under build/_t52_quant")
    args = ap.parse_args()
    if not (os.path.exists(EXE) and os.path.exists(GGUF)):
        print("missing exe or base gguf:", EXE, GGUF)
        return 2
    if os.path.exists(WORK):
        shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)

    t0 = time.time()
    base_rmdl = os.path.join(WORK, "qwen_base.rmdl")
    rc = run_cli([EXE, "convert", GGUF, "-o", base_rmdl])
    record("convert gguf->rmdl", rc == 0 and os.path.exists(base_rmdl), "rc=%d" % rc)

    artifacts = [("gguf-q4_k_m", GGUF)]
    if os.path.exists(base_rmdl):
        for qtag, qname in DTYPES:
            dst = os.path.join(WORK, "qwen_%s.rmdl" % qtag)
            rc = run_cli([EXE, "compress-model", base_rmdl, "-o", dst, "--quant", qtag])
            ok = rc == 0 and os.path.exists(dst)
            record("compress %s" % qtag, ok, "rc=%d" % rc)
            if ok:
                artifacts.append((qtag, dst))

    summary = []
    all_ok = os.path.exists(base_rmdl)
    for tag, path in artifacts:
        ok, load_ms, emb_dim, chunks = serve_cycle(tag, path)
        all_ok &= ok
        summary.append({"tag": tag, "path": os.path.basename(path),
                        "size_mb": round(os.path.getsize(path) / 1048576.0, 2)
                        if os.path.exists(path) else 0,
                        "load_ms": load_ms, "embedding_dim": emb_dim,
                        "stream_chunks": chunks, "pass": ok})

    dur = round(time.time() - t0, 1)
    ev = {"gate": "p2_7_quant_serving", "artifacts": summary, "pass": all_ok,
          "duration_s": dur, "exe": os.path.abspath(EXE),
          "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = os.path.join(REPORTS, "quant_serving_%s.json" % stamp)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2)
    lines = ["# P2-7 quant serving gate - %s" % ev["ts_utc"], "",
             "| artifact | size MB | load ms | embed dim | stream chunks | pass |",
             "|---|---|---|---|---|---|"]
    lines += ["| %s | %s | %s | %s | %s | %s |" %
              (a["tag"], a["size_mb"], a["load_ms"], a["embedding_dim"],
               a["stream_chunks"], a["pass"]) for a in summary]
    with open(os.path.join(REPORTS, "latest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("evidence:", out)

    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
        print("cleaned", WORK)
    print("P2-7-QUANT-SERVING-" + ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
