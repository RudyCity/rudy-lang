#!/usr/bin/env python3
"""Audit first-token ranking divergences from authentic Rudy native trace receipts.

This is *diagnostic only*. It never mutates model outputs, hardcodes a token bias,
or redefines the independently predeclared 12-case BF16 top-1 release gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


LOCKED_QUANTS = {"Q6_K", "Q8_0"}
LOCKED_CASES = {
    "Q6_K": {"id_refund", "en_shipping", "en_payment"},
    "Q8_0": {"id_cancel", "en_shipping", "en_payment"},
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def audit(raw: dict, oracle: dict, gates: dict, evidence_sha256: str) -> dict:
    rows = raw.get("rows")
    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError("exactly six real model replay rows required")
    if raw.get("all_runs_executed") is not True:
        raise ValueError("incomplete replay")
    if raw.get("scope", "").find("not 12case new gate") == -1:
        raise ValueError("unexpected source scope")
    oracle_cases = {r["id"]: r for r in oracle["cases"]}
    if len(oracle_cases) != 12:
        raise ValueError("official BF16 dataset must contain 12 distinct cases")
    outputs = []
    seen = set()
    for row in rows:
        quant = row.get("quant")
        name = row.get("case")
        if quant not in LOCKED_QUANTS or name not in LOCKED_CASES[quant]:
            raise ValueError("unexpected replay case")
        if (quant, name) in seen:
            raise ValueError("duplicate replay case")
        seen.add((quant, name))
        target = oracle_cases[name]
        if row.get("error") or row["official_top1"] != target["official_first_id"]:
            raise ValueError("nonpassing inference or changed BF16 oracle identity")
        if row["official_top2_margin"] != target["official_top2_margin"]:
            raise ValueError("BF16 margin drift")
        native = row["native_top5_ids"]
        logits = row["native_top5_logits"]
        if not (len(native) == len(logits) == 5):
            raise ValueError("incomplete native top-5")
        if native[0] != row["native_top1"]:
            raise ValueError("top-1 differs from top-5")
        if row["official_top1_in_native_top5"] != (target["official_first_id"] in native):
            raise ValueError("top-5 retention mismatch")
        actual_overlap = len(set(native).intersection(target["official_top5_ids"]))
        if actual_overlap != row["official_top5_set_overlap"]:
            raise ValueError("top-5 set overlap mismatch")
        outputs.append({
            "quant": quant,
            "case": name,
            "official_bf16_first": target["official_first_id"],
            "quantized_native_first": row["native_top1"],
            "top1_match": row["match"],
            "official_bf16_top2_margin": target["official_top2_margin"],
            "native_top2_margin": round(float(logits[0]) - float(logits[1]), 8),
            "official_bf16_first_in_native_top5": row["official_top1_in_native_top5"],
            "official_top5_set_overlap": actual_overlap,
            "quantized_trace_sha256": row["trace_sha256"],
            "native_log_sha256": row["log_sha256"],
        })
    for quant in LOCKED_QUANTS:
        if {name for q, name in seen if q == quant} != LOCKED_CASES[quant]:
            raise ValueError("missing expected divergence case")
    locked = gates["top1_gates"]
    for quant in LOCKED_QUANTS:
        if locked[quant]["cases"] != 12 or locked[quant]["matches"] != 9 or locked[quant]["top1_min_matches"] != 10:
            raise ValueError("original locked BF16 top-1 gate unexpected")
        if locked[quant]["top1_qualified"] is not False:
            raise ValueError("unexpected released gate")
    if gates["status"] != "NO_GO":
        raise ValueError("original release gate must be NO_GO")
    return {
        "schema": "rudy.rml26.lfm3.locked-quantized-divergence-replay-analysis.v1",
        "source_replay_sha256": evidence_sha256,
        "source_git_head": raw["git_head_initial"],
        "source_binary_sha256": raw["native_win_executable_sha256"],
        "original_gate_source": "E33F-E35 pinned 12-case gate",
        "original_full_gate_status": "FAIL (Q6_K 9/12, Q8_0 9/12; required >=10/12)",
        "replay_kind": "only six formerly failed first-token cases, no new full 12-case gate",
        "full_12_case_new_gate_run": False,
        "rows": outputs,
        "summary": {
            quant: {
                "replayed": sum(v["quant"] == quant for v in outputs),
                "repeated_top1_mismatches": sum(v["quant"] == quant and not v["top1_match"] for v in outputs),
                "bf16_first_retained_in_native_top5": sum(v["quant"] == quant and v["official_bf16_first_in_native_top5"] for v in outputs),
                "bf16_reported_exact_ties": sum(v["quant"] == quant and v["official_bf16_top2_margin"] == 0 for v in outputs),
            }
            for quant in ("Q6_K", "Q8_0")
        },
        "interpretation_limits": [
            "An identical first-token top-1 is not equivalent to full-answer task quality.",
            "A BF16 logit margin recorded as zero at BF16 precision does not prove a tie in FP32.",
            "No benchmark threshold was relaxed, no logit/token correction was introduced.",
            "Data alone cannot distinguish quantization ranking perturbation from upstream model error."
        ],
        "release": "NO_GO",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    for path in (args.replay, args.oracle, args.gate):
        if not path.is_file():
            ap.error(f"evidence missing: {path}")
    raw = json.loads(args.replay.read_text(encoding="utf-8-sig"))
    oracle = json.loads(args.oracle.read_text(encoding="utf-8-sig"))
    gates = json.loads(args.gate.read_text(encoding="utf-8-sig"))
    result = audit(raw, oracle, gates, digest(args.replay))
    if args.output.exists():
        raise SystemExit("refusing to overwrite existing audit output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    for q, v in result["summary"].items():
        print(q, v, flush=True)
    print("RML26_DIAGNOSTIC_AUDIT_PASS", args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
