#!/usr/bin/env python3
"""Run the existing FIRST-PARTY Rudy LFM3 native persistent queue with a
SHA256-pinned precision preset. No alternate model engine, no HTTP service,
no implicit model download and no special-case logits.

Default 'quality' = official LiquidAI Q6_K. 'compact' = Q4_K_M and
'maximum' = Q8_0 are explicit alternatives. This CLI launcher does not
override the global Rudy model default for unrelated workflows.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from lfm3_quality_preset import MODELS, resolve_verified_model, sha256


def checked_queue_binary(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.name not in ("rudy_lfm3_queue", "rudy_lfm3_queue.exe"):
        raise ValueError("expected an existing native Rudy LFM3 persistent queue binary")
    if not os.access(resolved, os.X_OK):
        raise ValueError("Rudy queue binary is not executable")
    return resolved


def command_for_queue(binary: Path, model: Path, tokens: int) -> list[str]:
    if not isinstance(tokens, int) or isinstance(tokens, bool) or not 1 <= tokens <= 8:
        raise ValueError("native Rudy queue supports only 1..8 new tokens")
    return [str(binary), str(model), str(tokens)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=MODELS, default="quality")
    ap.add_argument("--model", type=Path, help="Optional path to the SAME verified GGUF variant")
    ap.add_argument("--exe", type=Path, default=Path("build/lfm3_persistent_queue/rudy_lfm3_queue"))
    ap.add_argument("--workers", choices=(1, 2, 4), type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, choices=range(1, 9), default=1)
    ap.add_argument("--verify-only", action="store_true",
                    help="Verify model and queue executable without starting inference")
    args = ap.parse_args()
    try:
        binary = checked_queue_binary(args.exe)
        model, spec = resolve_verified_model(args.preset, args.model)
        command = command_for_queue(binary, model, args.max_new_tokens)
    except ValueError as exc:
        ap.error(str(exc))
    receipt = {
        "engine": "first-party Rudy Lang native LFM3 queue",
        "preset": args.preset, "model_quant_variant": spec["variant"],
        "model": str(model), "verified_original_gguf_sha256": spec["sha256"],
        "native_executable": str(binary), "native_executable_sha256": sha256(binary),
        "workers": args.workers, "max_new_tokens": args.max_new_tokens,
        "verify_only": args.verify_only,
    }
    # Report selection on stderr; never contaminate the queue's line-oriented
    # stdin/stdout protocol (e.g., RESULT/FLUSH/QUIT).
    print("RUDY_MODEL_PRESET " + json.dumps(receipt), file=sys.stderr, flush=True)
    if args.verify_only:
        return 0
    env = os.environ.copy()
    env["RUDY_LFM3_MATVEC_WORKERS"] = str(args.workers)
    # os.execve preserves stdin/stdout streams and child exit status on Linux.
    os.execve(str(binary), command, env)
    return 127


if __name__ == "__main__":
    sys.exit(main())
