#!/usr/bin/env python3
"""Repeatable tri-benchmark (GRAND_PLAN priority D / P2-6).

Formats measured (historical tri-benchmark lineage):
  1. original GGUF (q4_k_m)                - llama.cpp direct path
  2. native RMDL (converted from GGUF)     - mmap native path
  3. exported GGUF (from RMDL, q4_0)       - roundtrip path

Per format: file size, load-to-healthy time, mean embedding latency over a
fixed prompt set, median chat throughput (usage.completion_tokens / wall).
Writes a committed Markdown report + JSON evidence. Artifacts are cleaned
after measurement (evidence is the report, not the files).

Usage: python tools/dev/run_tri_benchmark.py [--keep]
Report: benchmarks/benchmark_report_tri_qwen25_05b.md (overwritten each run)
Evidence: build/reports/tri_bench/tri_<UTC>.json
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "Release", "rudy.exe")
GGUF = os.path.join(ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
WORK = os.path.join(ROOT, "build", "_t52_tri")
REPORTS = os.path.join(ROOT, "build", "reports", "tri_bench")
REPORT_MD = os.path.join(ROOT, "benchmarks", "benchmark_report_tri_qwen25_05b.md")
PORT = 8929
BASE = "http://127.0.0.1:%d" % PORT
PROMPTS = ["the sky is", "one two three", "hello world", "quantization",
           "language runtime", "tiny model", "single executable", "ANSI C"]


def http(method, path, body=None, headers=None, timeout=60):
    req = urllib.request.Request(BASE + path, data=body, method=method,
                                 headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return -1, str(e).encode()


def run_cli(cmd, logname, timeout=1800):
    with open(os.path.join(WORK, logname), "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           cwd=ROOT, timeout=timeout)
    return p.returncode


def wait_health(deadline_s=300):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        st, _b = http("GET", "/health", timeout=3)
        if st == 200:
            return True, time.time() - t0
        time.sleep(0.5)
    return False, -1.0


def bench_leg(tag, path):
    log = open(os.path.join(WORK, "serve_%s.log" % tag), "w", encoding="utf-8")
    proc = subprocess.Popen(
        [EXE, "serve", path, "--port", str(PORT), "--host", "127.0.0.1",
         "--ctx", "512"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        healthy, load_s = wait_health()
        if not healthy:
            print("[%s] FAIL: never healthy" % tag)
            return {"tag": tag, "pass": False}
        emb_ms = []
        for p in PROMPTS:
            t0 = time.time()
            st, body = http("POST", "/v1/embeddings",
                            json.dumps({"input": p}).encode(),
                            {"Content-Type": "application/json"})
            dt = (time.time() - t0) * 1000
            if st != 200:
                print("[%s] FAIL embeddings st=%d" % (tag, st))
                return {"tag": tag, "pass": False}
            j = json.loads(body.decode("utf-8", "replace"))
            if not isinstance(j["data"][0]["embedding"], list):
                return {"tag": tag, "pass": False}
            emb_ms.append(dt)
        tok_s = []
        for _ in range(3):
            t0 = time.time()
            st, body = http("POST", "/v1/chat/completions",
                            json.dumps({"messages": [
                                {"role": "user", "content": "Count from one to twenty."}],
                                "max_tokens": 48}).encode(),
                            {"Content-Type": "application/json"}, timeout=180)
            wall = time.time() - t0
            if st != 200:
                print("[%s] FAIL chat st=%d" % (tag, st))
                return {"tag": tag, "pass": False}
            j = json.loads(body.decode("utf-8", "replace"))
            ct = j.get("usage", {}).get("completion_tokens", 0)
            if ct > 0:
                tok_s.append(ct / wall)
        med = statistics.median(tok_s) if tok_s else 0.0
        print("[%s] load=%.1fs embed_avg=%.1fms tok/s=%.2f" %
              (tag, load_s, statistics.mean(emb_ms), med))
        return {"tag": tag, "pass": True, "size_mb": round(os.path.getsize(path) / 1048576.0, 2),
                "load_s": round(load_s, 2), "embed_avg_ms": round(statistics.mean(emb_ms), 2),
                "tok_s_median": round(med, 2), "tok_s_runs": [round(x, 2) for x in tok_s]}
    finally:
        try:
            proc.terminate()
        except OSError:
            pass
        time.sleep(0.6)
        log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    if not (os.path.exists(EXE) and os.path.exists(GGUF)):
        print("missing exe or gguf:", EXE, GGUF)
        return 2
    if os.path.exists(WORK):
        shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)

    t0 = time.time()
    rmdl = os.path.join(WORK, "qwen.rmdl")
    exp = os.path.join(WORK, "qwen_from_rmdl_q4_0.gguf")
    rc = run_cli([EXE, "convert", GGUF, "-o", rmdl], "convert_rmdl.log")
    ok1 = rc == 0 and os.path.exists(rmdl)
    print("convert gguf->rmdl:", "OK" if ok1 else "FAIL rc=%d" % rc)
    rc = run_cli([EXE, "convert", rmdl, "-o", exp, "--quant", "q4_0"], "convert_exp.log")
    ok2 = rc == 0 and os.path.exists(exp)
    print("convert rmdl->gguf:", "OK" if ok2 else "FAIL rc=%d" % rc)
    if not (ok1 and ok2):
        return 2

    legs = [bench_leg("gguf-q4_k_m", GGUF),
            bench_leg("rmdl-native", rmdl),
            bench_leg("gguf-from-rmdl", exp)]
    all_ok = all(l.get("pass") for l in legs)
    dur = round(time.time() - t0, 1)

    ev = {"gate": "tri_benchmark", "legs": legs, "pass": all_ok,
          "duration_s": dur, "exe": os.path.abspath(EXE),
          "prompts": len(PROMPTS), "chat_runs_per_leg": 3,
          "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with open(os.path.join(REPORTS, "tri_%s.json" % stamp), "w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2)

    plat = "%s / %s" % (subprocess.run(["uname", "-srm"], capture_output=True, text=True).stdout.strip()
                        if os.name != "nt" else
                        subprocess.run(["cmd", "/c", "ver"], capture_output=True, text=True).stdout.strip(),
                        os.environ.get("PROCESSOR_IDENTIFIER", "unknown-cpu"))
    lines = [
        "# Tri-benchmark: GGUF vs RMDL vs exported GGUF (qwen2.5-0.5b)",
        "",
        "Measured %s on `%s`, single run, `rudy serve --ctx 512`," % (ev["ts_utc"], plat),
        "median of 3 chat completions (max_tokens=48), 8 fixed embedding prompts.",
        "Reproduce with: `python tools/dev/run_tri_benchmark.py`.",
        "",
        "| format | size MB | load s | embed avg ms | tok/s (median) |",
        "|---|---|---|---|---|",
    ]
    for l in legs:
        lines.append("| %s | %s | %s | %s | %s |" % (
            l["tag"], l.get("size_mb", "-"), l.get("load_s", "-"),
            l.get("embed_avg_ms", "-"), l.get("tok_s_median", "-")))
    lines += [
        "",
        "Honest caveats: throughput is derived from `usage.completion_tokens`",
        "over wall time (server-reported tokens, not stdout counting); the",
        "exported GGUF leg re-quantizes to q4_0 by design; numbers are",
        "single-machine and vary run to run - the committed artifact is the",
        "method and this dated measurement, not a universal constant.",
        "",
    ]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("report:", REPORT_MD)

    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
        print("cleaned", WORK)
    print("TRI-BENCH-" + ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
