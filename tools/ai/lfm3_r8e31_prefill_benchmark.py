#!/usr/bin/env python3
"""R8-E31 controlled warm-model native LFM3 prefill benchmark.

This harness runs the first-party Rudy official-trace suite with one model load
per worker configuration and N session-reset repetitions. Detailed layer
profiling is intentionally disabled here because printf-heavy instrumentation
would perturb the latency result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "q6": {
        "variant": "Q6_K",
        "path": ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf",
        "size": 1427638304,
        "sha256": "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6",
    },
    "q8": {
        "variant": "Q8_0",
        "path": ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf",
        "size": 1846238496,
        "sha256": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    },
}
PHASE = re.compile(
    r"\[LFM3_PROFILE_V1\] section=generation prompt_tokens=(\d+) "
    r"generated_tokens=(\d+) prefill_ms=([0-9.]+) sample_ms=([0-9.]+) "
    r"decode_ms=([0-9.]+)"
)
PASS = re.compile(r"PASSED testNativeLFM3OfficialTraceSuite\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def percentile(values: Iterable[float], q: float) -> float:
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0,1]")
    if len(data) == 1:
        return data[0]
    pos = q * (len(data) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    frac = pos - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def parse_phase_samples(output: str) -> list[dict[str, float | int]]:
    samples = []
    for match in PHASE.finditer(output):
        samples.append(
            {
                "prompt_tokens": int(match.group(1)),
                "generated_tokens": int(match.group(2)),
                "prefill_ms": float(match.group(3)),
                "sample_ms": float(match.group(4)),
                "decode_ms": float(match.group(5)),
            }
        )
    return samples


def git_metadata() -> dict[str, str | bool]:
    def run(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL
        )

    head = run("rev-parse", "HEAD").decode().strip()
    status = run("status", "--porcelain=v1", "-z")
    diff = run("diff", "--binary", "--no-ext-diff")
    fingerprint = hashlib.sha256(status + b"\0" + diff).hexdigest()
    return {
        "head": head,
        "dirty": bool(status),
        "working_tree_fingerprint_sha256": fingerprint,
    }


def host_metadata() -> dict[str, object]:
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    if affinity is None:
        try:
            import psutil  # type: ignore

            affinity = psutil.Process().cpu_affinity()
        except Exception:
            affinity = None
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "processor_identifier": os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_cpu_count": os.cpu_count(),
        "affinity": affinity,
        "python": platform.python_version(),
    }


def run_one(
    exe: Path,
    model: Path,
    trace: Path,
    case: str,
    workers: int,
    repetitions: int,
    warmups: int,
    timeout: int,
    q6_direct_avx2: bool,
) -> dict[str, object]:
    total = repetitions + warmups
    env = os.environ.copy()
    env.update(
        {
            "RUDY_LFM3_GGUF_PATH": str(model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE": case,
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": "1",
            "RUDY_LFM3_OFFICIAL_TRACE_REPEAT": str(total),
            "RUDY_LFM3_MATVEC_WORKERS": str(workers),
            "RUDY_LFM3_PROFILE_PHASES": "1",
            "RUDY_LFM3_PROFILE_LAYERS": "0",
            "RUDY_LFM3_EXPERIMENTAL_WINPOOL": "0",
            "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH": "0",
            "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT": (
                "1" if q6_direct_avx2 else "0"
            ),
        }
    )
    if trace.exists():
        trace.unlink()
    log_path = trace.with_suffix(".runner.log")
    if log_path.exists():
        log_path.unlink()

    start = time.monotonic()
    peak_rss = None
    timed_out = False
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        proc = subprocess.Popen(
            [str(exe), "testNativeLFM3OfficialTraceSuite"],
            cwd=ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        ps_proc = None
        try:
            import psutil  # type: ignore

            ps_proc = psutil.Process(proc.pid)
        except Exception:
            pass

        while proc.poll() is None:
            if time.monotonic() - start > timeout:
                proc.kill()
                timed_out = True
                break
            if ps_proc is not None:
                try:
                    rss = ps_proc.memory_info().rss
                    peak_rss = rss if peak_rss is None else max(peak_rss, rss)
                except Exception:
                    ps_proc = None
            time.sleep(0.05)
        proc.wait()

    output = log_path.read_text(encoding="utf-8", errors="replace")
    wall_seconds = time.monotonic() - start
    if timed_out:
        raise RuntimeError(
            f"worker={workers} timed out after {timeout}s; "
            f"captured {len(output)} chars in {log_path}"
        )
    samples = parse_phase_samples(output)
    trace_data = (
        json.loads(trace.read_text(encoding="utf-8")) if trace.exists() else None
    )
    if proc.returncode != 0 or PASS.search(output) is None:
        raise RuntimeError(
            f"worker={workers} native suite failed with exit={proc.returncode}"
        )
    if len(samples) != total:
        raise RuntimeError(
            f"worker={workers} expected {total} profile samples, got {len(samples)}"
        )
    if trace_data is None or trace_data.get("repeat_count") != total:
        raise RuntimeError(f"worker={workers} trace repeat_count mismatch")

    measured = samples[warmups:]
    prefill = [float(s["prefill_ms"]) for s in measured]
    prompt_counts = {int(s["prompt_tokens"]) for s in measured}
    generated_counts = {int(s["generated_tokens"]) for s in measured}
    if len(prompt_counts) != 1 or len(generated_counts) != 1:
        raise RuntimeError("prompt/generated token counts changed between repetitions")

    return {
        "workers": workers,
        "warmups_discarded": warmups,
        "measured_repetitions": repetitions,
        "wall_seconds_including_model_load": round(wall_seconds, 3),
        "peak_process_rss_mib": (
            round(peak_rss / (1024 * 1024), 3) if peak_rss is not None else None
        ),
        "prompt_tokens": next(iter(prompt_counts)),
        "generated_tokens": next(iter(generated_counts)),
        "generated_token_ids": trace_data.get("generated_token_ids"),
        "runner_log": str(log_path),
        "prefill_ms": {
            "median": round(statistics.median(prefill), 3),
            "p95": round(percentile(prefill, 0.95), 3),
            "min": round(min(prefill), 3),
            "max": round(max(prefill), 3),
            "mean": round(statistics.fmean(prefill), 3),
            "samples": prefill,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--exe",
        type=Path,
        default=ROOT / "build/r8e30_enstock/Release/rudy_test.exe",
    )
    ap.add_argument("--quant", choices=sorted(MODELS), default="q6")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--case", default="en_stock")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument(
        "--q6-direct-avx2",
        action="store_true",
        help="enable the single-change E31 experimental packed Q6_K AVX2 dot",
    )
    ap.add_argument("--repetitions", type=int, default=30)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    if args.repetitions < 1 or args.repetitions > 100:
        ap.error("--repetitions must be in [1,100]")
    if args.warmups < 0 or args.warmups > 20:
        ap.error("--warmups must be in [0,20]")
    if any(w not in (1, 2, 4, 8) for w in args.workers):
        ap.error("--workers entries must be one of 1,2,4,8")

    spec = MODELS[args.quant]
    exe = args.exe.resolve()
    model = (args.model or spec["path"]).resolve()
    if not exe.is_file():
        ap.error(f"missing native Rudy executable: {exe}")
    if not model.is_file():
        ap.error(f"missing model: {model}")
    if model.stat().st_size != spec["size"]:
        ap.error(f"unexpected {spec['variant']} model size")
    actual_model_sha = sha256_file(model)
    if actual_model_sha != spec["sha256"]:
        ap.error(f"{spec['variant']} SHA256 mismatch")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exe_sha = sha256_file(exe)
    report: dict[str, object] = {
        "schema": "rudy.r8e31.prefill-baseline.v1",
        "status": "RUNNING",
        "production_release": "NO_GO",
        "benchmark_kind": "warm-model same-process session-reset repetitions",
        "case": args.case,
        "quant_variant": spec["variant"],
        "model_path": str(model),
        "model_sha256": actual_model_sha,
        "native_executable": str(exe),
        "native_executable_sha256": exe_sha,
        "git": git_metadata(),
        "host": host_metadata(),
        "configuration": {
            "workers": args.workers,
            "repetitions": args.repetitions,
            "warmups": args.warmups,
            "layer_profiler": False,
            "experimental_winpool": False,
            "experimental_stack_scratch": False,
            "experimental_q6_direct_avx2": args.q6_direct_avx2,
        },
        "runs": [],
        "limits": [
            "Process RSS is sampled from the Rudy child when psutil is available; it is not container/cgroup peak memory.",
            "Each worker configuration loads the model in a fresh process; measured repetitions are warm-model within that process after explicit warmups.",
            "This baseline does not promote any experimental optimization and is not an Instabox production certificate.",
        ],
    }

    try:
        for workers in args.workers:
            trace = args.output.with_name(
                f"{args.output.stem}.workers{workers}.trace.json"
            )
            run = run_one(
                exe,
                model,
                trace,
                args.case,
                workers,
                args.repetitions,
                args.warmups,
                args.timeout,
                args.q6_direct_avx2,
            )
            report["runs"].append(run)
            print(
                f"workers={workers} median={run['prefill_ms']['median']:.3f}ms "
                f"p95={run['prefill_ms']['p95']:.3f}ms",
                flush=True,
            )
        report["status"] = "SCOPED_BASELINE_PASS"
    except Exception as exc:
        report["status"] = "NO_GO_INCOMPLETE_BASELINE"
        report["error"] = str(exc)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise

    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
