#!/usr/bin/env python3
"""E33 native Rudy LFM3 Q6_K controlled ABBA single-token A/B with exact trace oracle.

First party native GGUF execution only. Baseline executable must predate the
candidate Q6_K change. A/B order is B,A,A,B (baseline, candidate, candidate,
baseline); use same model and runtime flags, warm OS cache equally imperfectly.
No claims about production p95 or multi-token quality.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

PINNED_Q6_SHA = "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
PHASE = re.compile(
    r"\[LFM3_PROFILE_V1\] section=generation prompt_tokens=(\d+) "
    r"generated_tokens=(\d+) prefill_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+)"
)
SUCCESS = "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"

def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=150)
    args = parser.parse_args()
    # Native suite runs with the model directory as cwd; never pass a
    # repository-relative trace path to a different child working directory.
    args.baseline = args.baseline.resolve()
    args.candidate = args.candidate.resolve()
    args.model = args.model.resolve()
    args.out = args.out.resolve()
    for path in (args.baseline, args.candidate, args.model):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if digest(args.model) != PINNED_Q6_SHA:
        parser.error("Wrong GGUF, expected pinned official Q6_K SHA256")
    baseline_sha = digest(args.baseline)
    candidate_sha = digest(args.candidate)
    if baseline_sha == candidate_sha:
        parser.error("Baseline and candidate binaries are byte-identical")
    if args.timeout < 5 or args.timeout > 600:
        parser.error("Invalid timeout")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    reference_trace = None
    for i, variant in enumerate(("baseline", "candidate", "candidate", "baseline")):
        exe = args.baseline if variant == "baseline" else args.candidate
        trace_path = args.out.parent / f"{args.out.stem}-{i}-{variant}-trace.json"
        log_path = args.out.parent / f"{args.out.stem}-{i}-{variant}.log"
        env = os.environ.copy()
        env.update({
            "RUDY_LFM3_GGUF_PATH": str(args.model),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE": "hi",
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": "1",
            "RUDY_LFM3_OFFICIAL_TRACE_REPEAT": "1",
            "RUDY_LFM3_MATVEC_WORKERS": "4",
            "RUDY_LFM3_PROFILE_PHASES": "1",
            "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(trace_path),
        })
        # Benchmark native kernels, not optional unrelated scheduling variants.
        for name in (
            "RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",
            "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH",
            "RUDY_LFM3_EXPERIMENTAL_WINPOOL",
        ):
            env.pop(name, None)
        started = time.monotonic()
        try:
            p = subprocess.run(
                [str(exe), "testNativeLFM3OfficialTraceSuite"],
                cwd=args.model.parent, capture_output=True, text=True,
                errors="replace", env=env, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"Run {i} ({variant}) timed out") from e
        wall_ms = round((time.monotonic() - started) * 1000, 3)
        raw = p.stdout + "\n" + p.stderr
        log_path.write_text(raw, encoding="utf-8")
        found = PHASE.findall(raw)
        if p.returncode != 0 or SUCCESS not in raw or len(found) != 1:
            raise RuntimeError(f"Run {i} {variant}: exit {p.returncode}, profile={len(found)}")
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        if trace.get("quant_variant") != "Q6_K" or trace.get("generated_token_ids") is None:
            raise RuntimeError(f"Run {i} {variant}: non-Q6 trace")
        if reference_trace is None:
            reference_trace = trace
        elif trace != reference_trace:
            raise RuntimeError(f"Run {i} {variant}: logits/tokens/full trace mismatch")
        prompt_count, generated, prefill, sample, decode = found[0]
        if (int(prompt_count), int(generated)) != (12, 1):
            raise RuntimeError(f"Run {i} {variant}: unexpected token count")
        sample_data = {
            "iteration": i, "variant": variant, "exit_code": p.returncode,
            "wall_ms": wall_ms, "prefill_ms": float(prefill),
            "sample_ms": float(sample), "decode_ms": float(decode),
            "trace_sha256": digest(trace_path),
            "log_path": str(log_path), "trace_path": str(trace_path),
        }
        runs.append(sample_data)
        print(variant, "PASS", "prefill_ms", prefill,
              "wall_ms", wall_ms, flush=True)
    old = [r["prefill_ms"] for r in runs if r["variant"] == "baseline"]
    new = [r["prefill_ms"] for r in runs if r["variant"] == "candidate"]
    old_wall = [r["wall_ms"] for r in runs if r["variant"] == "baseline"]
    new_wall = [r["wall_ms"] for r in runs if r["variant"] == "candidate"]
    report = {
        "status": "PASS_ABBA_REAL_GGUF_FULL_TRACE_EXACT",
        "scope": "two runs per binary, Q6_K 12-token prefill/1-token native forward; shared WSL host",
        "benchmark_is_production_p95": False,
        "benchmark_is_official_bf16_parity": False,
        "model_sha256": PINNED_Q6_SHA,
        "baseline_executable_sha256": baseline_sha,
        "candidate_executable_sha256": candidate_sha,
        "runs": runs,
        "prefill_median_ms": {
            "baseline": statistics.median(old), "candidate": statistics.median(new),
        },
        "prefill_median_ratio": round(statistics.median(old) / statistics.median(new), 3),
        "wall_median_ms": {
            "baseline": statistics.median(old_wall), "candidate": statistics.median(new_wall),
        },
        "wall_median_ratio": round(statistics.median(old_wall) / statistics.median(new_wall), 3),
        "generated_token_ids": reference_trace["generated_token_ids"],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("E33_ABBA_PASS", json.dumps({
        "prefill_ratio": report["prefill_median_ratio"],
        "wall_ratio": report["wall_median_ratio"],
        "token_ids": report["generated_token_ids"],
        "report": str(args.out),
    }), flush=True)
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"E33 NO-GO: {exc}", file=sys.stderr)
        raise SystemExit(1)
