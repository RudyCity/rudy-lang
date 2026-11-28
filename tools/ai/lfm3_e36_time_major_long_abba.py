#!/usr/bin/env python3
"""
E36 Rudy Lang Native LFM3 Long-Context (>=512 tokens) ABBA Benchmark & Parity Verification.
Orchestrates balanced ABBA runs of the first-party native harness on real Q6_K GGUF model.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

Q6_CANONICAL_SHA256 = "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def run_single(harness_path: Path, model_path: Path, prompt_path: Path,
               gen_tokens: int, mode_name: str, out_json: Path,
               workers: int = 4, paged_fp16: bool = False,
               extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    # Strip any prior experimental flags
    for k in ("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR",
              "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT",
              "RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",
              "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH"):
        env.pop(k, None)

    env["RUDY_LFM3_MATVEC_WORKERS"] = str(workers)

    if mode_name == "time_major":
        env["RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR"] = "1"

    if extra_env:
        env.update(extra_env)

    cmd = [
        str(harness_path),
        "--model", str(model_path),
        "--prompt-file", str(prompt_path),
        "--gen-tokens", str(gen_tokens),
        "--out", str(out_json)
    ]
    if paged_fp16:
        cmd.append("--paged-fp16")

    print(f"\n[E36-ABBA] >>> Launching Run: mode={mode_name} (workers={workers}, gen_tokens={gen_tokens}, paged_fp16={paged_fp16})", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace")
    elapsed_sec = time.monotonic() - t0

    print(f"[E36-ABBA] <<< Finished Run: exit={proc.returncode} in {elapsed_sec:.2f}s", flush=True)
    if proc.returncode != 0:
        print(f"[ERROR] Process output:\n{proc.stdout}", flush=True)
        raise RuntimeError(f"Harness failed with exit code {proc.returncode}")

    if not out_json.is_file():
        raise RuntimeError(f"Expected output file not generated: {out_json}")

    with out_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    data["harness_stdout"] = proc.stdout
    data["measured_wall_sec"] = elapsed_sec
    return data

def main():
    parser = argparse.ArgumentParser(description="E36 LFM3 Long-Context ABBA Benchmark")
    parser.add_argument("--harness", type=Path, default=Path("/tmp/lfm3_e36_harness"))
    parser.add_argument("--model", type=Path, default=Path("/tmp/rudy-e28-model-run/models/LFM3-1.7B-Q6_K.gguf"))
    parser.add_argument("--prompt-file", type=Path, default=Path("tests/fixtures/lfm3_e36_prompt_512.txt"))
    parser.add_argument("--gen-tokens", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/audits/e36_runs"))
    parser.add_argument("--mode", choices=("ABBA", "AB", "PAGED_ONLY"), default="ABBA")
    args = parser.parse_args()

    args.harness = args.harness.resolve()
    args.model = args.model.resolve()
    args.prompt_file = args.prompt_file.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("E36 Rudy Lang Native LFM3 Long-Context ABBA Benchmark Orchestrator")
    print("=" * 70)
    print(f"Harness:     {args.harness}")
    print(f"Model:       {args.model}")
    print(f"Prompt:      {args.prompt_file}")
    print(f"Gen Tokens:  {args.gen_tokens}")
    print(f"Workers:     {args.workers}")
    print(f"Mode:        {args.mode}")
    print(f"Output Dir:  {args.out_dir}")

    # Verify model checksum
    print(f"[E36-ABBA] Verifying model SHA256 checksum...", flush=True)
    m_sha = file_sha256(args.model)
    print(f"[E36-ABBA] Model SHA256: {m_sha}")
    if m_sha != Q6_CANONICAL_SHA256:
        raise ValueError(f"Model SHA mismatch: expected {Q6_CANONICAL_SHA256}, got {m_sha}")

    # Sequence selection
    if args.mode == "ABBA":
        sequence = [
            (0, "baseline", False),
            (1, "time_major", False),
            (2, "time_major", False),
            (3, "baseline", False),
        ]
    elif args.mode == "AB":
        sequence = [
            (0, "baseline", False),
            (1, "time_major", False),
        ]
    else: # PAGED_ONLY
        sequence = [
            (0, "paged_fp16", True),
        ]

    runs_data = []
    for run_idx, mode_name, is_paged in sequence:
        out_json = args.out_dir / f"run_{run_idx}_{mode_name}.json"
        data = run_single(
            args.harness, args.model, args.prompt_file,
            args.gen_tokens, mode_name, out_json,
            workers=args.workers, paged_fp16=is_paged
        )
        runs_data.append({
            "run_index": run_idx,
            "mode": mode_name,
            "is_paged": is_paged,
            "data": data,
            "json_path": str(out_json)
        })

    # Parity and metric verification
    print("\n" + "=" * 70)
    print("NUMERICAL PARITY & PERFORMANCE AUDIT")
    print("=" * 70)

    first_run = runs_data[0]["data"]
    ref_token_ids = first_run.get("generated_token_ids", [])
    ref_logits = first_run.get("generated_logits", [])
    ref_prompt_tokens = first_run.get("prompt_tokens_count", 0)

    print(f"Prompt Tokens: {ref_prompt_tokens}")
    print(f"Reference Generated Token IDs: {ref_token_ids}")
    print(f"Reference Generated Logits:    {ref_logits}")

    parity_pass = True
    max_logit_diff = 0.0

    for r in runs_data:
        d = r["data"]
        m = r["mode"]
        idx = r["run_index"]
        t_ids = d.get("generated_token_ids", [])
        logits = d.get("generated_logits", [])
        b_stats = d.get("branches", {})

        # Check prompt token threshold
        if d.get("prompt_tokens_count", 0) < 512:
            print(f"[FAIL] Run {idx} ({m}): prompt token count {d.get('prompt_tokens_count')} < 512 threshold!")
            parity_pass = False

        # Check branch activation
        if m == "time_major":
            if b_stats.get("time_major_steps", 0) == 0:
                print(f"[FAIL] Run {idx} ({m}): expected time_major_steps > 0, but got 0!")
                parity_pass = False
            else:
                print(f"[PASS] Run {idx} ({m}): branch verified: time_major_steps={b_stats.get('time_major_steps')}, legacy={b_stats.get('legacy_f32_steps')}")
        elif m == "baseline":
            if b_stats.get("time_major_steps", 0) != 0:
                print(f"[FAIL] Run {idx} ({m}): expected time_major_steps == 0, but got {b_stats.get('time_major_steps')}!")
                parity_pass = False
            else:
                print(f"[PASS] Run {idx} ({m}): branch verified: time_major_steps=0, legacy={b_stats.get('legacy_f32_steps')}")

        # Check token ID match
        if t_ids != ref_token_ids:
            print(f"[FAIL] Run {idx} ({m}): Token IDs diverged! Expected {ref_token_ids}, got {t_ids}")
            parity_pass = False
        else:
            print(f"[PASS] Run {idx} ({m}): Token IDs exactly match reference.")

        # Check logits difference
        for i, (l_actual, l_ref) in enumerate(zip(logits, ref_logits)):
            diff = abs(l_actual - l_ref)
            if diff > max_logit_diff:
                max_logit_diff = diff
            if diff > 1e-4:
                print(f"[WARN] Run {idx} ({m}): Logit[{i}] diff {diff:.6f} exceeds 1e-4 ({l_actual} vs {l_ref})")

    print(f"\nMax Logit Absolute Difference across all runs: {max_logit_diff:.8f}")
    if max_logit_diff <= 1e-4 and parity_pass:
        print("[AUDIT CERTIFICATION] STRICT NUMERICAL PARITY: PASS")
    else:
        print("[AUDIT CERTIFICATION] STRICT NUMERICAL PARITY: FAILED / DIVERGED")

    # Metrics aggregation
    baseline_ttft = [r["data"]["timing"]["ttft_ms"] for r in runs_data if r["mode"] == "baseline"]
    time_major_ttft = [r["data"]["timing"]["ttft_ms"] for r in runs_data if r["mode"] == "time_major"]

    baseline_wall = [r["data"]["measured_wall_sec"] for r in runs_data if r["mode"] == "baseline"]
    time_major_wall = [r["data"]["measured_wall_sec"] for r in runs_data if r["mode"] == "time_major"]

    def median_or_zero(vals):
        if not vals:
            return 0.0
        sorted_vals = sorted(vals)
        n = len(sorted_vals)
        return sorted_vals[n // 2]

    med_b_ttft = median_or_zero(baseline_ttft)
    med_tm_ttft = median_or_zero(time_major_ttft)
    med_b_wall = median_or_zero(baseline_wall)
    med_tm_wall = median_or_zero(time_major_wall)

    speedup_ttft = (med_b_ttft / med_tm_ttft) if med_tm_ttft > 0 else 1.0
    speedup_wall = (med_b_wall / med_tm_wall) if med_tm_wall > 0 else 1.0

    print("\n" + "=" * 70)
    print("SUMMARY PERFORMANCE REPORT")
    print("=" * 70)
    print(f"Baseline Median TTFT:   {med_b_ttft:.2f} ms")
    print(f"TimeMajor Median TTFT:  {med_tm_ttft:.2f} ms")
    print(f"TTFT Speedup Ratio:     {speedup_ttft:.3f}x")
    print(f"Baseline Median Wall:   {med_b_wall:.2f} s")
    print(f"TimeMajor Median Wall:  {med_tm_wall:.2f} s")
    print(f"Wall Speedup Ratio:     {speedup_wall:.3f}x")

    summary_report = {
        "status": "PASS" if parity_pass else "FAIL",
        "model_sha256": m_sha,
        "prompt_tokens_count": ref_prompt_tokens,
        "gen_tokens_count": args.gen_tokens,
        "workers": args.workers,
        "mode": args.mode,
        "exact_token_parity": parity_pass,
        "max_logit_diff": max_logit_diff,
        "metrics": {
            "baseline_median_ttft_ms": med_b_ttft,
            "time_major_median_ttft_ms": med_tm_ttft,
            "ttft_speedup_ratio": round(speedup_ttft, 4),
            "baseline_median_wall_sec": med_b_wall,
            "time_major_median_wall_sec": med_tm_wall,
            "wall_speedup_ratio": round(speedup_wall, 4),
        },
        "runs": runs_data
    }

    consolidated_path = Path("docs/audits/2026-11-03-rudy-lfm3-e36-512token-abba.json")
    consolidated_path.parent.mkdir(parents=True, exist_ok=True)
    with consolidated_path.open("w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\n[E36-ABBA] Consolidated report saved to: {consolidated_path}")

if __name__ == "__main__":
    main()
