#!/usr/bin/env python3
"""Merge R8-E31 benchmark batches only when benchmark identities are identical."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def percentile(values: list[float], q: float) -> float:
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("no samples")
    if len(data) == 1:
        return data[0]
    pos = q * (len(data) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    frac = pos - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def stable_identity(doc: dict[str, Any]) -> dict[str, Any]:
    cfg = doc["configuration"]
    runs = doc["runs"]
    if len(runs) != 1:
        raise ValueError("batch must contain exactly one worker run")
    run = runs[0]
    return {
        "schema": doc["schema"],
        "case": doc["case"],
        "quant_variant": doc["quant_variant"],
        "model_sha256": doc["model_sha256"],
        "native_executable_sha256": doc["native_executable_sha256"],
        "workers": run["workers"],
        "prompt_tokens": run["prompt_tokens"],
        "generated_tokens": run["generated_tokens"],
        "generated_token_ids": run["generated_token_ids"],
        "layer_profiler": cfg["layer_profiler"],
        "experimental_winpool": cfg["experimental_winpool"],
        "experimental_stack_scratch": cfg["experimental_stack_scratch"],
        "experimental_q6_direct_avx2": cfg.get(
            "experimental_q6_direct_avx2", False
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("inputs", type=Path, nargs="+")
    args = ap.parse_args()
    if len(args.inputs) < 2:
        ap.error("at least two batch JSON files are required")

    docs = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
    identities = [stable_identity(d) for d in docs]
    first = identities[0]
    for path, ident in zip(args.inputs[1:], identities[1:]):
        if ident != first:
            raise SystemExit(
                "identity mismatch for "
                + str(path)
                + "\nexpected="
                + json.dumps(first, sort_keys=True)
                + "\nactual="
                + json.dumps(ident, sort_keys=True)
            )

    samples: list[float] = []
    peak_rss: list[float] = []
    wall = 0.0
    batch_meta = []
    for path, doc in zip(args.inputs, docs):
        run = doc["runs"][0]
        vals = [float(v) for v in run["prefill_ms"]["samples"]]
        if len(vals) != int(run["measured_repetitions"]):
            raise SystemExit(f"sample count mismatch in {path}")
        samples.extend(vals)
        if run.get("peak_process_rss_mib") is not None:
            peak_rss.append(float(run["peak_process_rss_mib"]))
        wall += float(run["wall_seconds_including_model_load"])
        batch_meta.append(
            {
                "path": str(path),
                "measured_repetitions": run["measured_repetitions"],
                "warmups_discarded": run["warmups_discarded"],
                "working_tree_fingerprint_sha256": doc["git"].get(
                    "working_tree_fingerprint_sha256"
                ),
                "git_head": doc["git"].get("head"),
            }
        )

    report = {
        "schema": "rudy.r8e31.prefill-batch-merge.v1",
        "status": "SCOPED_MERGED_BENCHMARK_PASS",
        "production_release": "NO_GO",
        "identity": first,
        "batch_count": len(docs),
        "measured_repetitions": len(samples),
        "warmup_policy": "each input batch discarded its configured warmups",
        "total_wall_seconds_including_batch_model_loads": round(wall, 3),
        "peak_process_rss_mib_max": round(max(peak_rss), 3) if peak_rss else None,
        "prefill_ms": {
            "median": round(statistics.median(samples), 3),
            "p95": round(percentile(samples, 0.95), 3),
            "min": round(min(samples), 3),
            "max": round(max(samples), 3),
            "mean": round(statistics.fmean(samples), 3),
            "samples": samples,
        },
        "batches": batch_meta,
        "limits": [
            "Merged batches share exact model SHA, executable SHA, inference configuration, prompt shape and generated token IDs.",
            "Working-tree fingerprints may differ because benchmark output artifacts are created between batches; the native executable SHA is the frozen code identity.",
            "This merged local Windows benchmark is not an Instabox/cgroup production certificate.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"merged={len(samples)} median={report['prefill_ms']['median']:.3f}ms "
        f"p95={report['prefill_ms']['p95']:.3f}ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
