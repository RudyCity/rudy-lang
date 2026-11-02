#!/usr/bin/env python3
"""F0: measurable LFM3 native startup/prefill/decode phases, not a production benchmark.

Runs an isolated Rudy test binary with RUDY_LFM3_PROFILE_PHASES=1.
Never modifies model weights or calls llama.cpp. No implicit cold-cache claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time

try:
    import psutil
except ImportError as exc:
    raise SystemExit("F0 requires the existing psutil benchmark dependency") from exc

RECORD = re.compile(r"^\[LFM3_PROFILE_V1\] section=(\w+)\s+(.*)$", re.MULTILINE)
PAIR = re.compile(r"([a-z_]+)=([0-9]+(?:\.[0-9]+)?)")
REQUIRED = {"tokenizer_load", "model_bind", "session_init", "generation", "chat_e2e"}
MODEL_SHA = "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * p
    a, b = math.floor(k), math.ceil(k)
    return s[a] * (b - k) + s[b] * (k - a) if a != b else s[a]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_phases(output: str, expected_tokens: int) -> dict:
    phases = {}
    for match in RECORD.finditer(output):
        name, fields = match.groups()
        if name in phases:
            raise ValueError(f"Duplicate phase {name}")
        data = {key: float(value) for key, value in PAIR.findall(fields)}
        phases[name] = data
    missing = REQUIRED - set(phases)
    if missing:
        raise ValueError(f"Missing phase markers: {sorted(missing)}")
    generation = phases["generation"]
    if int(generation.get("generated_tokens", -1)) != expected_tokens:
        raise ValueError("Generated token count differs from benchmark setting")
    if int(generation.get("prompt_tokens", -1)) <= 0:
        raise ValueError("Prompt count not reported")
    for name in REQUIRED:
        metrics = phases[name]
        required = ("prefill_ms", "sample_ms", "decode_ms") if name == "generation" else ("duration_ms",)
        for key in required:
            x = metrics.get(key)
            if x is None or not math.isfinite(x) or x < 0:
                raise ValueError(f"Invalid {name}.{key} = {x}")
    if sum(generation[k] for k in ("prefill_ms", "sample_ms", "decode_ms")) > phases["chat_e2e"]["duration_ms"] * 1.02 + 5:
        raise ValueError("Summed generation subphases exceed chat duration")
    if re.search(r"Overall Result\s*:\s*ALL 1 TEST SUITES PASSED", output) is None:
        raise ValueError("Suite success marker absent")
    return phases


def run_one(executable: Path, tokens: int, workers: int, affinity: int | None,
            timeout: float) -> dict:
    env = os.environ.copy()
    env.update({
        "RUDY_LFM3_PROFILE_PHASES": "1",
        "RUDY_LFM3_MATVEC_WORKERS": str(workers),
        "LFM3_CHAT_E2E_REQUIRED": "1",
        "LFM3_REAL_GGUF_REQUIRED": "1",
        "LFM3_CHAT_E2E_TOKENS": str(tokens),
    })
    command = [str(executable), "testNativeLFM3ChatSuite"]
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", env=env)
    observed = {"rss": 0, "peak_wset": 0, "private": None,
                "pagefile": None, "faults": None}
    selected = None
    try:
        inspected = psutil.Process(process.pid)
        if affinity is not None:
            available = inspected.cpu_affinity()
            if len(available) < affinity:
                raise ValueError(f"Host permits only {len(available)} logical CPUs")
            selected = available[:affinity]
            inspected.cpu_affinity(selected)
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if time.monotonic() > deadline:
                raise TimeoutError("Benchmark exceeded per-run timeout")
            try:
                mem = inspected.memory_info()
                observed["rss"] = max(observed["rss"], mem.rss)
                observed["peak_wset"] = max(observed["peak_wset"],
                                            getattr(mem, "peak_wset", mem.rss))
                for k, field in (("private", "private"), ("pagefile", "pagefile"),
                                 ("faults", "num_page_faults")):
                    v = getattr(mem, field, None)
                    if v is not None:
                        observed[k] = max(observed[k] or 0, v)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            time.sleep(0.05)
        output, _ = process.communicate(timeout=10)
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.communicate()
        raise
    elapsed = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(f"Benchmark failed rc={process.returncode}: {output[-2400:]}")
    return {
        "exit_code": process.returncode,
        "wall_ms": round(1000 * elapsed, 3),
        "affinity_logical_cpu_ids": selected,
        "phases": parse_phases(output, tokens),
        "peak_sampled_rss_mib": round(observed["rss"] / 1048576, 3),
        "windows_peak_wset_mib": round(observed["peak_wset"] / 1048576, 3),
        "windows_private_bytes_mib_if_available":
            None if observed["private"] is None else round(observed["private"] / 1048576, 3),
        "windows_pagefile_mib_if_available":
            None if observed["pagefile"] is None else round(observed["pagefile"] / 1048576, 3),
        "page_fault_count_if_available": observed["faults"],
        "stdout_tail": output[-2500:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path,
                    default=Path("build/lfm3_f0_profile/Release/rudy_test.exe"))
    ap.add_argument("--model", type=Path,
                    default=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf"))
    ap.add_argument("--tokens", type=int, choices=(1, 8, 32), default=1)
    ap.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--affinity-logical-cpus", type=int, choices=(2, 4, 8))
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--output", type=Path,
                    default=Path("docs/audits/2026-11-02-rudy-lfm3-f0-phase-baseline.json"))
    args = ap.parse_args()

    if not (1 <= args.samples <= 30):
        ap.error("samples must be in 1..30")
    exe, model = args.exe.resolve(), args.model.resolve()
    if not exe.is_file() or not model.is_file():
        ap.error(f"Missing exe or model: exe={exe} model={model}")
    if model.stat().st_size != 1099627808:
        ap.error("GGUF size mismatch: refusing incompatible artifact")
    verified_digest = sha256_file(model) if args.verify_sha256 else None
    if verified_digest and verified_digest != MODEL_SHA:
        ap.error("Model SHA256 mismatch")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], text=True,
                         capture_output=True, check=False).stdout.strip()
    manifest = {
        "experiment": "F0 first-party native phase instrumentation",
        "revision": sha,
        "executable": str(exe),
        "model_path": str(model),
        "model_bytes": model.stat().st_size,
        "expected_sha256": MODEL_SHA,
        "verified_sha256": verified_digest,
        "sha256_checked_this_run": bool(verified_digest),
        "host": platform.platform(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "logical_cpu_count": psutil.cpu_count(),
        "workers": args.workers,
        "tokens": args.tokens,
        "samples": args.samples,
        "affinity_logical_cpus": args.affinity_logical_cpus,
        "result": "NO-GO until official full-sequence parity and Instabox",
        "limitations": [
            "Time includes local workstation process startup and concurrent workload",
            "Model file SHA is not rechecked unless --verify-sha256 is supplied",
            "Windows CPU affinity is not a 4-vCPU container quota",
            "No claim of cold OS file cache or production p95",
            "Output-token decode includes updating the cache for the sampled token",
            "Memory telemetry is sampled and may miss short-lived peaks",
            "All phases come from the native test harness, not end-user serving API",
        ],
    }
    runs = []
    for i in range(args.samples):
        sample = run_one(exe, args.tokens, args.workers,
                         args.affinity_logical_cpus, args.timeout)
        runs.append(sample)
        print(f"sample={i+1}/{args.samples} wall_ms={sample['wall_ms']} "
              f"prefill_ms={sample['phases']['generation']['prefill_ms']} "
              f"decode_ms={sample['phases']['generation']['decode_ms']}",
              flush=True)
    manifest["runs"] = runs
    metrics = {
        "wall_ms": [x["wall_ms"] for x in runs],
        "prefill_ms": [x["phases"]["generation"]["prefill_ms"] for x in runs],
        "sample_ms": [x["phases"]["generation"]["sample_ms"] for x in runs],
        "decode_ms": [x["phases"]["generation"]["decode_ms"] for x in runs],
        "peak_sampled_rss_mib": [x["peak_sampled_rss_mib"] for x in runs],
    }
    manifest["summary"] = {
        key: {"median": statistics.median(vals),
              "min": min(vals), "max": max(vals),
              "p95_exploratory": percentile(vals, 0.95)}
        for key, vals in metrics.items()
    }
    manifest["summary"]["p95_release_eligible"] = len(runs) >= 30
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} (p95_release_eligible={len(runs) >= 30})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
