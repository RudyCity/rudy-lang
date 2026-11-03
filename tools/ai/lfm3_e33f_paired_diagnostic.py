#!/usr/bin/env python3
"""Independent, read-only, post-hoc E33-F paired diagnostic.

The original predeclared distribution gate is binding. This script validates its
saved evidence and reports sensitivity/uncertainty; it does not re-score the gate,
correct logits, alter token selection, or assert full-answer task quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
Q6_DEFAULT = ROOT / "docs/audits/2026-11-03-rudy-lfm3-e33f-12case-distribution-gate.json"
Q8_DEFAULT = ROOT / "docs/audits/2026-11-03-rudy-lfm3-e33f-12case-q8-distribution-gate.json"
EXPECTED_GATES = {
    "prompt_exact_required": 12,
    "top1_min_matches": 10,
    "bf16_top1_in_native_top5_required": 12,
    "mean_top5_overlap_min": 4.0,
    "native_failures_max": 0,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_95(k: int, n: int) -> list[float]:
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("invalid binomial counts")
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def inspect_gate(data: dict) -> dict:
    if data.get("schema") != "rudy.e33.distribution-gate.v1":
        raise ValueError("unknown E33-F evidence schema")
    if data.get("predeclared_gates") != EXPECTED_GATES:
        raise ValueError("predeclared gate changed: refusing to recalculate")
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != 12:
        raise ValueError("must have 12 original rows")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != 12:
        raise ValueError("duplicate case ID")
    for r in rows:
        if r.get("language") not in {"id", "en"}:
            raise ValueError("invalid language")
        official = r["bf16_top5"]
        native = r["native_top5"]
        if len(official) != 5 or len(native) != 5 or len(set(official)) != 5 or len(set(native)) != 5:
            raise ValueError("missing/duplicate top5 candidates")
        if official[0] != r["bf16_top1"] or native[0] != r["native_top1"]:
            raise ValueError("top1 inconsistent with ordered top5")
        checks = {
            "top1_match": official[0] == native[0],
            "top5_overlap": len(set(official) & set(native)),
            "bf16_top1_in_native_top5": official[0] in native,
        }
        for field, computed in checks.items():
            if r[field] != computed:
                raise ValueError(f"{r['id']} recorded {field} inconsistent")
        if not isinstance(r.get("prompt_exact"), bool) or not isinstance(r.get("native_ok"), bool):
            raise ValueError("missing run/parity flags")
        for field in ("official_top2_margin", "native_top2_margin"):
            if not math.isfinite(r[field]) or r[field] < 0:
                raise ValueError("invalid top2 margin")
    metrics = {
        "cases": 12,
        "prompt_exact": sum(r["prompt_exact"] for r in rows),
        "top1_matches": sum(r["top1_match"] for r in rows),
        "bf16_top1_in_native_top5": sum(r["bf16_top1_in_native_top5"] for r in rows),
        "mean_top5_overlap": sum(r["top5_overlap"] for r in rows) / 12,
        "native_failures": sum(not r["native_ok"] for r in rows),
    }
    recorded = data["metrics"]
    for field, value in metrics.items():
        if not math.isclose(recorded[field], value, abs_tol=1e-9):
            raise ValueError(f"recorded aggregate mismatch: {field}")
    gates = {
        "prompt_exact": metrics["prompt_exact"] == 12,
        "top1": metrics["top1_matches"] >= 10,
        "bf16_top1_in_native_top5": metrics["bf16_top1_in_native_top5"] == 12,
        "mean_top5_overlap": metrics["mean_top5_overlap"] >= 4.0,
        "native_failures": metrics["native_failures"] == 0,
    }
    if data.get("gate_results") != gates or data.get("status") != ("PASS" if all(gates.values()) else "FAIL"):
        raise ValueError("saved gate verdict inconsistent with recomputed result")
    if data.get("production_release") != "NO_GO":
        raise ValueError("unexpected production-release status")
    return {r["id"]: r for r in rows}


def summarize(q6: dict, q8: dict) -> dict:
    a, b = inspect_gate(q6), inspect_gate(q8)
    if set(a) != set(b):
        raise ValueError("Q6 and Q8 case populations differ")
    comparison = []
    counts = {"both_match": 0, "q6_only": 0, "q8_only": 0, "neither": 0}
    for cid in sorted(a):
        x, y = a[cid], b[cid]
        if (x["language"], x["bf16_top1"], x["bf16_top5"], x["official_top2_margin"]) != (
            y["language"], y["bf16_top1"], y["bf16_top5"], y["official_top2_margin"]
        ):
            raise ValueError(f"BF16 reference mismatch for {cid}")
        if not x["prompt_exact"] or not y["prompt_exact"] or not x["native_ok"] or not y["native_ok"]:
            raise ValueError(f"incomplete prompt or run for {cid}")
        state = ("both_match" if x["top1_match"] and y["top1_match"] else
                 "q6_only" if x["top1_match"] else "q8_only" if y["top1_match"] else "neither")
        counts[state] += 1
        comparison.append({
            "case_id": cid,
            "language": x["language"],
            "bf16_top2_margin": x["official_top2_margin"],
            "q6_top1_match": x["top1_match"],
            "q8_top1_match": y["top1_match"],
            "q6_native_top2_margin": x["native_top2_margin"],
            "q8_native_top2_margin": y["native_top2_margin"],
            "q6_bf16_top1_native_rank": x["native_top5"].index(x["bf16_top1"]) + 1,
            "q8_bf16_top1_native_rank": y["native_top5"].index(y["bf16_top1"]) + 1,
            "q6_top5_overlap": x["top5_overlap"],
            "q8_top5_overlap": y["top5_overlap"],
            "paired_state": state,
        })
    q6_n = sum(x["top1_match"] for x in a.values())
    q8_n = sum(x["top1_match"] for x in b.values())
    close_cases = [r for r in comparison if r["bf16_top2_margin"] <= 0.125]
    return {
        "schema": "rudy.e33f.paired-posthoc-diagnostic.v1",
        "classification": "POSTHOC_DESCRIPTIVE_NOT_A_NEW_GATE",
        "original_e33f_status": {"Q6_K": "FAIL", "Q8_0": "FAIL", "production": "NO_GO"},
        "predeclared_gate_unchanged": EXPECTED_GATES,
        "top1": {
            "Q6_K": {"matches": q6_n, "cases": 12, "wilson_95": wilson_95(q6_n, 12)},
            "Q8_0": {"matches": q8_n, "cases": 12, "wilson_95": wilson_95(q8_n, 12)},
            "paired_contingency": counts,
            "net_q8_improvement_in_cases": counts["q8_only"] - counts["q6_only"],
        },
        "top5": {
            "q6_overlap_total": sum(x["top5_overlap"] for x in a.values()),
            "q8_overlap_total": sum(x["top5_overlap"] for x in b.values()),
            "q8_minus_q6_mean_overlap": round(
                sum(y["top5_overlap"] - a[cid]["top5_overlap"] for cid, y in b.items()) / 12, 6
            ),
            "bf16_top1_in_both_quant_top5": sum(
                x["bf16_top1_in_native_top5"] and b[cid]["bf16_top1_in_native_top5"]
                for cid, x in a.items()
            ),
        },
        "near_tie_exploration": {
            "rule": "BF16 recorded top2 margin <= 0.125, selected after seeing results; descriptive only",
            "cases": [r["case_id"] for r in close_cases],
            "q6_top1_mismatch_count": sum(not r["q6_top1_match"] for r in close_cases),
            "q8_top1_mismatch_count": sum(not r["q8_top1_match"] for r in close_cases),
        },
        "per_case": comparison,
        "limitations": [
            "Small, synthetic and selected 12-case set; Wilson intervals assume independent binomial draws and are descriptive, not population claims.",
            "Near-tie cutoff was chosen post-hoc and is not an acceptance criterion.",
            "BF16 zero recorded margin may represent rounded/tied logits; no ties are rescored or excluded.",
            "No full-vocabulary logits here: do not claim KL divergence or max logit error.",
            "No native regeneration or independent human/gold answer evaluation is performed.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q6", type=Path, default=Q6_DEFAULT)
    ap.add_argument("--q8", type=Path, default=Q8_DEFAULT)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    q6 = json.loads(args.q6.read_text(encoding="utf-8"))
    q8 = json.loads(args.q8.read_text(encoding="utf-8"))
    result = summarize(q6, q8)
    result["evidence_sha256"] = {"Q6_K": sha256(args.q6), "Q8_0": sha256(args.q8)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"classification": result["classification"], "top1": result["top1"],
                      "top5_delta": result["top5"]["q8_minus_q6_mean_overlap"],
                      "near_tie": result["near_tie_exploration"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
