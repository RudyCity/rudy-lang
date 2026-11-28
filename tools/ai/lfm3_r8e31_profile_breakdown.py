#!/usr/bin/env python3
"""R8-E31 opt-in per-layer profiler for first-party Rudy LFM3 native forward."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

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
LAYER = re.compile(
    r"\[LFM3_PROFILE_V2\] section=layer token_index=(\d+) layer=(\d+) "
    r"kind=([^ ]+) operator_ms=([0-9.]+) ffn_ms=([0-9.]+) "
    r"post_ms=([0-9.]+) total_ms=([0-9.]+) ok=(\d+)"
)
TOKEN = re.compile(
    r"\[LFM3_PROFILE_V2\] section=token token_index=(\d+) token_id=(\d+) "
    r"publish_outputs=(\d+) snapshot_ms=([0-9.]+) embedding_ms=([0-9.]+) "
    r"layers_ms=([0-9.]+) final_norm_ms=([0-9.]+) "
    r"commit_or_rollback_ms=([0-9.]+) total_ms=([0-9.]+) ok=(\d+)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_profile(text: str) -> dict[str, object]:
    phase = PHASE.search(text)
    if not phase:
        raise ValueError("generation profile V1 line missing")
    prompt_tokens = int(phase.group(1))
    layer_rows = []
    for m in LAYER.finditer(text):
        layer_rows.append(
            {
                "token_index": int(m.group(1)),
                "layer": int(m.group(2)),
                "kind": m.group(3),
                "operator_ms": float(m.group(4)),
                "ffn_ms": float(m.group(5)),
                "post_ms": float(m.group(6)),
                "total_ms": float(m.group(7)),
                "ok": int(m.group(8)),
            }
        )
    token_rows = []
    for m in TOKEN.finditer(text):
        token_rows.append(
            {
                "token_index": int(m.group(1)),
                "token_id": int(m.group(2)),
                "publish_outputs": int(m.group(3)),
                "snapshot_ms": float(m.group(4)),
                "embedding_ms": float(m.group(5)),
                "layers_ms": float(m.group(6)),
                "final_norm_ms": float(m.group(7)),
                "commit_or_rollback_ms": float(m.group(8)),
                "total_ms": float(m.group(9)),
                "ok": int(m.group(10)),
            }
        )

    prefill_layers = [r for r in layer_rows if r["token_index"] < prompt_tokens]
    prefill_tokens = [r for r in token_rows if r["token_index"] < prompt_tokens]
    expected_layers = prompt_tokens * 24
    if len(prefill_layers) != expected_layers:
        raise ValueError(
            f"expected {expected_layers} prefill layer rows, got {len(prefill_layers)}"
        )
    if len(prefill_tokens) != prompt_tokens:
        raise ValueError(
            f"expected {prompt_tokens} prefill token rows, got {len(prefill_tokens)}"
        )
    if any(r["ok"] != 1 for r in prefill_layers + prefill_tokens):
        raise ValueError("profiler captured failed native forward work")

    per_layer = []
    for layer in range(24):
        rows = [r for r in prefill_layers if r["layer"] == layer]
        kinds = {r["kind"] for r in rows}
        if len(rows) != prompt_tokens or len(kinds) != 1:
            raise ValueError(f"incomplete/inconsistent profiler rows for layer {layer}")
        per_layer.append(
            {
                "layer": layer,
                "kind": next(iter(kinds)),
                "operator_ms_sum": round(sum(r["operator_ms"] for r in rows), 3),
                "operator_ms_median": round(
                    statistics.median(r["operator_ms"] for r in rows), 3
                ),
                "ffn_ms_sum": round(sum(r["ffn_ms"] for r in rows), 3),
                "ffn_ms_median": round(
                    statistics.median(r["ffn_ms"] for r in rows), 3
                ),
                "total_ms_sum": round(sum(r["total_ms"] for r in rows), 3),
            }
        )

    by_kind = []
    for kind in sorted({r["kind"] for r in prefill_layers}):
        rows = [r for r in prefill_layers if r["kind"] == kind]
        by_kind.append(
            {
                "kind": kind,
                "samples": len(rows),
                "operator_ms_sum": round(sum(r["operator_ms"] for r in rows), 3),
                "ffn_ms_sum": round(sum(r["ffn_ms"] for r in rows), 3),
                "total_ms_sum": round(sum(r["total_ms"] for r in rows), 3),
            }
        )

    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": int(phase.group(2)),
        "generation_prefill_ms": float(phase.group(3)),
        "generation_sample_ms": float(phase.group(4)),
        "generation_decode_ms": float(phase.group(5)),
        "prefill_layer_rows": len(prefill_layers),
        "prefill_token_rows": len(prefill_tokens),
        "prefill_token_total_ms_sum": round(
            sum(r["total_ms"] for r in prefill_tokens), 3
        ),
        "snapshot_ms_sum": round(
            sum(r["snapshot_ms"] for r in prefill_tokens), 3
        ),
        "embedding_ms_sum": round(
            sum(r["embedding_ms"] for r in prefill_tokens), 3
        ),
        "layers_ms_sum": round(sum(r["layers_ms"] for r in prefill_tokens), 3),
        "final_norm_ms_sum": round(
            sum(r["final_norm_ms"] for r in prefill_tokens), 3
        ),
        "commit_or_rollback_ms_sum": round(
            sum(r["commit_or_rollback_ms"] for r in prefill_tokens), 3
        ),
        "per_layer": per_layer,
        "by_kind": by_kind,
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
    ap.add_argument("--case", default="en_stock")
    ap.add_argument("--workers", type=int, choices=(1, 2, 4, 8), default=4)
    ap.add_argument(
        "--q6-direct-avx2",
        action="store_true",
        help="enable the E31 packed Q6_K AVX2 direct-dot experiment",
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    spec = MODELS[args.quant]
    exe = args.exe.resolve()
    model = (args.model or spec["path"]).resolve()
    if not exe.is_file() or not model.is_file():
        ap.error("native executable or model missing")
    if model.stat().st_size != spec["size"] or sha256_file(model) != spec["sha256"]:
        ap.error(f"{spec['variant']} source model identity mismatch")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_trace = args.output.with_suffix(".trace.json")
    raw_log = args.output.with_suffix(".log")
    env = os.environ.copy()
    env.update(
        {
            "RUDY_LFM3_GGUF_PATH": str(model),
            "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(raw_trace),
            "RUDY_LFM3_OFFICIAL_TRACE_CASE": args.case,
            "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": "1",
            "RUDY_LFM3_OFFICIAL_TRACE_REPEAT": "1",
            "RUDY_LFM3_MATVEC_WORKERS": str(args.workers),
            "RUDY_LFM3_PROFILE_PHASES": "1",
            "RUDY_LFM3_PROFILE_LAYERS": "1",
            "RUDY_LFM3_EXPERIMENTAL_WINPOOL": "0",
            "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH": "0",
            "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT": (
                "1" if args.q6_direct_avx2 else "0"
            ),
        }
    )
    start = time.monotonic()
    proc = subprocess.run(
        [str(exe), "testNativeLFM3OfficialTraceSuite"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=args.timeout,
    )
    wall = time.monotonic() - start
    raw_log.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"native profiler run failed exit={proc.returncode}")

    profile = parse_profile(proc.stdout)
    report = {
        "schema": "rudy.r8e31.layer-profile.v1",
        "status": "SCOPED_PROFILE_PASS",
        "production_release": "NO_GO",
        "quant_variant": spec["variant"],
        "model_sha256": spec["sha256"],
        "native_executable_sha256": sha256_file(exe),
        "case": args.case,
        "workers": args.workers,
        "experimental_q6_direct_avx2": args.q6_direct_avx2,
        "wall_seconds_including_model_load": round(wall, 3),
        "profile": profile,
        "raw_log": str(raw_log),
        "raw_trace": str(raw_trace),
        "limits": [
            "RUDY_LFM3_PROFILE_LAYERS=1 emits per-layer stdout and therefore perturbs timings; use this report for hotspot attribution, not release latency.",
            "Operator timing groups ShortConv/attention block work; FFN timing groups SwiGLU projections. Q/K/V sub-projection timing is not yet split.",
            "Single diagnostic run; controlled 30-repetition latency evidence belongs to the separate E31 baseline harness.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"prefill={profile['generation_prefill_ms']:.3f}ms "
        f"layers={profile['layers_ms_sum']:.3f}ms "
        f"rows={profile['prefill_layer_rows']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
