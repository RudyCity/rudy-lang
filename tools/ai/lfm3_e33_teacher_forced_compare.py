#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BF16_SHA = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    official = json.loads(args.official.read_text(encoding="utf-8"))
    native = json.loads(args.native.read_text(encoding="utf-8"))
    if official.get("checkpoint_sha256") != BF16_SHA:
        ap.error("official BF16 SHA mismatch")
    if official.get("case") != native.get("case"):
        ap.error("case mismatch")
    if official.get("prompt_token_ids") != native.get("prompt_token_ids"):
        ap.error("prompt token IDs mismatch")

    generations = official.get("generations")
    teacher = native.get("teacher_forced")
    if not isinstance(generations, list) or not generations:
        ap.error("official generations missing")
    if not isinstance(teacher, dict):
        ap.error("native teacher-forced record missing")

    official_ids = [int(x["token_id"]) for x in generations]
    if teacher.get("teacher_ids") != official_ids:
        ap.error("native teacher sequence is not the official BF16 sequence")

    native_best = teacher.get("native_best_ids")
    native_best_logits = teacher.get("native_best_logits")
    native_top5 = teacher.get("native_top5_ids")
    native_top5_logits = teacher.get("native_top5_logits")
    n = len(official_ids)
    if not all(isinstance(x, list) and len(x) == n for x in
               (native_best, native_best_logits, native_top5, native_top5_logits)):
        ap.error("native teacher trace length mismatch")

    rows = []
    for i, ref in enumerate(generations):
        ref_top5 = [int(x) for x in ref["top5_ids"]]
        ref_logits = [float(x) for x in ref["top5_logits"]]
        got_top5 = [int(x) for x in native_top5[i]]
        got_logits = [float(x) for x in native_top5_logits[i]]
        overlap = len(set(ref_top5) & set(got_top5))
        ref_margin = ref_logits[0] - ref_logits[1]
        got_margin = got_logits[0] - got_logits[1]
        rows.append({
            "step": i,
            "teacher_id": official_ids[i],
            "official_bf16_best_id": official_ids[i],
            "native_best_id": int(native_best[i]),
            "top1_match": int(native_best[i]) == official_ids[i],
            "official_top5_ids": ref_top5,
            "native_top5_ids": got_top5,
            "top5_overlap": overlap,
            "top5_exact_order": got_top5 == ref_top5,
            "top5_same_set": set(got_top5) == set(ref_top5),
            "official_top2_margin": ref_margin,
            "native_top2_margin": got_margin,
            "top2_margin_shift": got_margin - ref_margin,
            "official_best_logit": float(ref["best_logit"]),
            "native_best_logit": float(native_best_logits[i]),
        })

    report = {
        "schema": "rudy.e33.teacher-forced-same-prefix.v1",
        "status": "PASS_SAME_PREFIX_TEACHER_FORCED_COMPARISON",
        "case": official["case"],
        "steps": n,
        "official_trace": str(args.official),
        "official_trace_sha256": sha256(args.official),
        "native_trace": str(args.native),
        "native_trace_sha256": sha256(args.native),
        "native_quant": native.get("quant_variant"),
        "top1_matches": sum(r["top1_match"] for r in rows),
        "top5_exact_order_steps": sum(r["top5_exact_order"] for r in rows),
        "top5_same_set_steps": sum(r["top5_same_set"] for r in rows),
        "mean_top5_overlap": sum(r["top5_overlap"] for r in rows) / n,
        "rows": rows,
        "limitations": [
            "Top-5 comparison is not full-vocabulary KL divergence.",
            "This validates same-prefix methodology; long 32/128/256 divergence traces remain a separate E33-D gate.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "E33_TEACHER_PASS",
        f"top1={report['top1_matches']}/{n}",
        f"top5_order={report['top5_exact_order_steps']}/{n}",
        f"mean_overlap={report['mean_top5_overlap']:.3f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
