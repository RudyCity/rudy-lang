"""RML14 fail-closed mmBERT technical / Q15 independent model release evidence gate.

Each evidence artifact is verified against its real SHA256; PASS strings and
unverified hash strings alone cannot grant a release recommendation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

REQUIRED_TECH = (
    "tokenizer_432_plus_200_exact",
    "full_22_layer_dynamic_forward",
    "cpu_qkv_backward_parity",
    "cuda_qkv_backward_parity",
    "native_432_text_to_optimizer",
    "atomic_resume_replay_parity",
    "peft_16_tensor_exact",
    "process_peak_vram_proven",
    "oom_rollback_proven",
    "full_232_regression",
    "linux_cross_platform_build",
)
REQUIRED_MODEL = (
    "independent_signed_human_gold",
    "independent_safety_metrics",
    "provenance_legal_review",
)
MAX_EVIDENCE_BYTES = 64 * 1024 * 1024

def evidence_valid(item: object) -> bool:
    if not isinstance(item, dict) or item.get("status") != "PASS":
        return False
    claimed = item.get("artifact_sha256")
    path_value = item.get("artifact_path")
    if not isinstance(claimed, str) or len(claimed) != 64 or not isinstance(path_value, str):
        return False
    if not all(c in "0123456789abcdef" for c in claimed):
        return False
    try:
        path = Path(path_value).resolve(strict=True)
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_EVIDENCE_BYTES:
            return False
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest() == claimed
    except (OSError, ValueError, RuntimeError):
        return False

def assess(receipt: dict) -> dict:
    evidence = receipt.get("evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("INVALID_EVIDENCE")
    tech_failed = [key for key in REQUIRED_TECH if not evidence_valid(evidence.get(key))]
    model_failed = [key for key in REQUIRED_MODEL if not evidence_valid(evidence.get(key))]
    return {
        "schema": "rudy.rml14.release-gate.v2",
        "technical_runtime_decision": "GO_ELIGIBLE" if not tech_failed else "NO_GO",
        "q15_model_decision": "GO_ELIGIBLE" if not (tech_failed or model_failed) else "NO_GO",
        "missing_technical_evidence": tech_failed,
        "missing_q15_evidence": model_failed,
        "note": "GO_ELIGIBLE is not approval: independent manual review/signoff is still required.",
    }

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    receipt=json.loads(args.evidence.read_text(encoding="utf-8")) if args.evidence else {}
    decision=assess(receipt)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(decision,f,indent=2)
        f.write("\n")
    print(json.dumps(decision,indent=2))
    return 0 if decision["technical_runtime_decision"]=="GO_ELIGIBLE" else 2

if __name__=="__main__":
    raise SystemExit(main())
