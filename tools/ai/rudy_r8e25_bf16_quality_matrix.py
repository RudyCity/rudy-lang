#!/usr/bin/env python3
"""R8-E25: fail-closed independent BF16 vs *recorded first-party Rudy* quality audit.

Does NOT generate model outputs or run PyTorch as inference runtime.
Validates freshly rerun official BF16 reference, exact checkpoint checksum,
saved first-party Rudy native GGUF traces and actual prompt token IDs.
No misleading all-token parity claim beyond official EOS or first mismatch.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

BF16_SHA = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
BF16_BYTES = 3457635448
VOCAB = 128000
EOS = 124900

CASES = {
    "hi_until_eos": (
        "docs/audits/2026-11-02-rudy-r8e25-hi-stop-eos-bf16-rerun.json",
        "build/lfm3_r8e8_native_trace32.json",
        True,
    ),
    "math_indonesian": (
        "docs/audits/2026-11-02-rudy-r8e25-math-id-bf16-official-rerun.json",
        "build/lfm3_r8e9_math_native8.json",
        False,
    ),
    "utf8_system": (
        "docs/audits/2026-11-02-rudy-r8e25-utf8-bf16-official-rerun.json",
        "build/lfm3_r8e9_utf8_native_first.json",
        False,
    ),
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def valid_ids(ids: object) -> bool:
    return isinstance(ids, list) and len(ids) > 0 and all(
        isinstance(x, int) and not isinstance(x, bool) and 0 <= x < VOCAB
        for x in ids
    )


def evaluate_case(name: str, bf: dict, native: dict, expect_eos: bool) -> dict:
    if not (isinstance(bf, dict) and isinstance(native, dict)):
        raise ValueError("invalid reference payload")
    if bf.get("checkpoint_sha256") != BF16_SHA or bf.get("checkpoint_bytes") != BF16_BYTES:
        raise ValueError("unverified original BF16 model lineage")
    if not str(bf.get("reference", "")).startswith("ACTUAL pretrained LiquidAI/"):
        raise ValueError("not an independent official BF16 model trace")
    prompt = bf.get("prompt_token_ids")
    if not valid_ids(prompt) or prompt != native.get("prompt_token_ids"):
        raise ValueError("different/invalid prompt token IDs, results cannot be compared")
    steps = bf.get("generations")
    if not isinstance(steps, list) or len(steps) < 1 or len(steps) > 32:
        raise ValueError("BF16 output length invalid")
    ids = []
    for ix, step in enumerate(steps):
        if (not isinstance(step, dict) or step.get("step") != ix
                or not isinstance(step.get("token_id"), int)
                or isinstance(step.get("token_id"), bool)
                or not 0 <= step["token_id"] < VOCAB
                or not isinstance(step.get("best_logit"), (int, float))
                or not math.isfinite(float(step["best_logit"]))):
            raise ValueError("BF16 step invalid, incomplete or nonfinite")
        ids.append(step["token_id"])
    nids = native.get("generated_token_ids")
    if not valid_ids(nids) or native.get("num_generated") != len(nids):
        raise ValueError("native trace missing tokens or count is incorrect")
    if not str(native.get("engine", "")).lower().startswith("rudy"):
        raise ValueError("not an authentic first-party Rudy native trace")
    comparison = bf.get("native_comparison")
    if not isinstance(comparison, dict) or comparison.get("native_generated_token_ids") != nids:
        raise ValueError("official comparison does not reference exact native sequence")
    if comparison.get("official_generated_token_ids") != ids:
        raise ValueError("official comparison has inconsistent BF16 sequence")
    prefix = 0
    for x, y in zip(ids, nids):
        if x != y:
            break
        prefix += 1
    if comparison.get("common_prefix_token_count") != prefix:
        raise ValueError("cached comparison's prefix count is inconsistent")
    eos_positions = [i for i, token in enumerate(ids) if token == EOS]
    if expect_eos:
        if not bf.get("stop_on_eos") or eos_positions != [len(ids) - 1]:
            raise ValueError("expected stop-on-EOS trace must actually terminate at EOS")
    matched_reference = prefix == len(ids)
    extra_native_after_eos = len(nids) - len(ids) if expect_eos and matched_reference else 0
    if expect_eos and matched_reference:
        status = "EOS_PREFIX_PARITY_PASS"
    elif matched_reference:
        status = "SAMPLED_PREFIX_PARITY_PASS"
    elif prefix == 0:
        status = "FIRST_TOKEN_DIVERGENCE"
    else:
        status = "DIVERGED_BEFORE_REFERENCE_COMPLETED"
    return {
        "case": name, "status": status,
        "prompt_token_count": len(prompt),
        "reference_tokens_evaluated": len(ids),
        "native_tokens_available": len(nids),
        "matching_prefix_tokens": prefix,
        "first_mismatch_index": prefix if not matched_reference else None,
        "official_first_token": ids[0],
        "native_first_token": nids[0],
        "official_last_token": ids[-1],
        "official_eos_index": eos_positions[0] if eos_positions else None,
        "matched_until_official_eos": bool(expect_eos and matched_reference),
        "native_post_eos_tokens_not_counted": max(0, extra_native_after_eos),
        "is_official_bf16_equal_on_checked_prefix": matched_reference,
        "limit": "Recorded Rudy Q4_K_M traces predate R8-E25, not generated from current source revision",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("build/lfm3_r8e8_official/model.safetensors"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file() or checkpoint.stat().st_size != BF16_BYTES:
        ap.error("official BF16 checkpoint is absent/incorrect size")
    if file_sha(checkpoint) != BF16_SHA:
        ap.error("independent BF16 checkpoint SHA256 mismatch")
    rows = []
    source_files = []
    for case, (bf_path_str, native_path_str, expect_eos) in CASES.items():
        bf_path, native_path = Path(bf_path_str), Path(native_path_str)
        bf = json.loads(bf_path.read_text(encoding="utf-8"))
        native = json.loads(native_path.read_text(encoding="utf-8"))
        row = evaluate_case(case, bf, native, expect_eos)
        rows.append(row)
        source_files.append({
            "case": case, "bf16": str(bf_path), "bf16_sha256": file_sha(bf_path),
            "rudy_native": str(native_path),
            "rudy_trace_sha256": file_sha(native_path)
        })
    result = {
        "experiment": "R8-E25 official BF16 reference / recorded Rudy native GGUF quality triage",
        "bf16_checkpoint_sha256": BF16_SHA,
        "bf16_checkpoint_file_verified_this_run": True,
        "sources": source_files, "cases": rows,
        "quality_gate": "NO_GO",
        "strict_bf16_prefix_pass_count": sum(
            row["is_official_bf16_equal_on_checked_prefix"] for row in rows
        ),
        "sampled_case_count": len(rows),
        "diverged_before_eos_count": sum(
            not row["is_official_bf16_equal_on_checked_prefix"] for row in rows
        ),
        "limitations": [
            "BF16 official checkpoint was executed fresh, with previously generated first-party Rudy Q4_K_M native traces.",
            "Model quantization Q4 versus BF16 can change argmax, but any mismatch is explicit, never silently passed.",
            "Contextual logit comparisons are only valid up to and including the first divergent decision.",
            "Saved 32-token Rudy trace may run past EOS; comparison stops at official EOS for normal generation.",
            "This three-case corpus is not statistically representative and does not certify FP16-streaming or Q6/Q8.",
            "Production GO requires regenerated current Rudy traces, Q6/Q8 oracle parity, long ID/EN prompts, and release tests.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for row in rows:
        print(row["case"], row["status"],
              f"{row['matching_prefix_tokens']}/{row['reference_tokens_evaluated']}")
    print("QUALITY_GATE", result["quality_gate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
