#!/usr/bin/env python3
"""Rudy native LFM3 quality-first quantization validation launcher.

Quality-first selects the ORIGINAL, SHA256-verified LiquidAI Q6_K GGUF
(not model-specific logit manipulation). Compact Q4 and maximum Q8 remain
explicit alternatives. Runs first-party Rudy's real 24-layer GGUF trace suite.
An OFFLINE official BF16 trace is used only to compare output IDs after Rudy
has completed, NEVER as the inference engine or an output override.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BF16_SHA = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
BF16_BYTES = 3457635448
# Audited offline LiquidAI BF16 traces: SHA256 of the entire evidence JSON,
# not just an untrusted 'checkpoint_sha256' value *inside* a supplied JSON.
PINNED_REFERENCES = {
    "math_id": ("f5b4e9bffde3579b84e3f0c20d79b10933bd1f83aaeaf7eafeb8368eedaae88b", False),
    "hi": ("2f6dd874e7a666aa2e585be3e5971cc05f2dc7dc85bc3cdc7e8f4eedc55b5b3d", True),
    "utf8_system": ("cb3fdbda36b0966d8b727acd5b6f314d3ff9090ea4fcc4fd66a6c34f45c6d0f1", False),
}

MODELS = {
    "compact": {
        "variant": "Q4_K_M",
        "path": "../cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf",
        "bytes": 1099627808,
        "sha256": "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
    },
    "quality": {
        "variant": "Q6_K",
        "path": "build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf",
        "bytes": 1427638304,
        "sha256": "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6",
    },
    "maximum": {
        "variant": "Q8_0",
        "path": "build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf",
        "bytes": 1846238496,
        "sha256": "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def resolve_verified_model(preset: str, override: Path | None = None) -> tuple[Path, dict]:
    if preset not in MODELS:
        raise ValueError("unknown precision preset")
    spec = MODELS[preset]
    path = (override if override is not None else ROOT / spec["path"]).resolve()
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"{preset}: original official GGUF not found or byte count differs")
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"{preset}: GGUF SHA256 does not match original LiquidAI model")
    return path, spec


def verify_reference(case: str, path: Path, stop_on_eos: bool,
                     checkpoint: Path) -> tuple[dict, str]:
    if case not in PINNED_REFERENCES:
        raise ValueError("BF16 reference for this case is not pinned; independent validation required")
    expected_sha, expected_eos = PINNED_REFERENCES[case]
    if stop_on_eos != expected_eos:
        raise ValueError("EOS policy differs from the pinned official BF16 reference")
    if not path.is_file() or sha256(path) != expected_sha:
        raise ValueError("BF16 reference bytes do not match audited source SHA256")
    if not checkpoint.is_file() or checkpoint.stat().st_size != BF16_BYTES:
        raise ValueError("official BF16 checkpoint missing or invalid byte count")
    if sha256(checkpoint) != BF16_SHA:
        raise ValueError("original BF16 checkpoint SHA256 mismatch")
    reference = json.loads(path.read_text(encoding="utf-8"))
    if reference.get("case") != case or reference.get("stop_on_eos") is not expected_eos:
        raise ValueError("BF16 reference metadata mismatch")
    if reference.get("checkpoint_sha256") != BF16_SHA:
        raise ValueError("independent BF16 reference checkpoint fingerprint mismatch")
    return reference, expected_sha


def compare_independent_bf16(native: dict, reference: dict, expected_variant: str) -> dict:
    if native.get("quant_variant") != expected_variant:
        raise ValueError("native Rudy quantization does not match selected preset")
    if native.get("engine") != "Rudy native GGUF " + expected_variant:
        raise ValueError("not a native Rudy model trace")
    if reference.get("checkpoint_sha256") != BF16_SHA or not str(
        reference.get("reference", "")).startswith("ACTUAL pretrained LiquidAI/"):
        raise ValueError("unverified BF16 independent reference")
    if native.get("prompt_token_ids") != reference.get("prompt_token_ids"):
        raise ValueError("native and independent BF16 prompt token IDs differ")
    if native.get("case") != reference.get("case"):
        raise ValueError("native and BF16 case labels differ")
    if native.get("stop_on_eos") != reference.get("stop_on_eos"):
        raise ValueError("native and BF16 EOS policies differ")
    ids = native.get("generated_token_ids")
    steps = reference.get("generations")
    if not isinstance(ids, list) or not ids or not isinstance(steps, list) or not steps:
        raise ValueError("missing native/reference greedy token IDs")
    if native.get("num_generated") != len(ids) or len(ids) > len(steps):
        raise ValueError("native token count must fit independently measured BF16 reference")
    ref_ids = []
    for i, item in enumerate(steps):
        if not isinstance(item, dict) or item.get("step") != i:
            raise ValueError("nonconsecutive official step records")
        ref_ids.append(item.get("token_id"))
    if not all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 128000
               for v in [*ids, *ref_ids]):
        raise ValueError("invalid official/native vocabulary ID")
    common = 0
    for ni, bi in zip(ids, ref_ids):
        if ni != bi:
            break
        common += 1
    if native.get("stop_on_eos") and 124900 in ids:
        if ids[-1] != 124900:
            raise ValueError("native output after requested EOS stop")
    if reference.get("stop_on_eos") and len(ids) == len(ref_ids):
        if ref_ids[-1] != 124900 or ids[-1] != 124900:
            raise ValueError("full EOS parity requires both outputs to end at EOS")
    return {
        "prompt_ids_identical": True,
        "native_first_token": ids[0],
        "bf16_first_token": ref_ids[0],
        "native_token_count": len(ids),
        "reference_token_count": len(ref_ids),
        "matching_prefix_tokens": common,
        "scoped_reference_prefix_pass": common == len(ids),
        "full_reference_pass": common == len(ids) == len(ref_ids),
        "first_divergence_index": common if common < len(ids) else None,
        "note": "BF16 is OFFLINE reference only; after divergent autoregressive token contexts, logits cannot be compared.",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=MODELS, default="quality")
    p.add_argument("--model", type=Path, help="Override location for the SAME verified GGUF variant")
    p.add_argument("--exe", required=True, type=Path,
                   help="First-party compiled Rudy rudy_test.exe")
    p.add_argument("--case", choices=("hi", "math_id", "utf8_system", "system_halo", "multiline", "empty_system"),
                   default="math_id")
    p.add_argument("--tokens", choices=(1, 8, 32), type=int, default=8)
    p.add_argument("--reference", type=Path, required=True,
                   help="Actual independently executed LiquidAI BF16 trace JSON, NOT inference")
    p.add_argument("--stop-on-eos", action="store_true")
    p.add_argument("--bf16-checkpoint", type=Path,
                   default=ROOT / "build/lfm3_r8e8_official/model.safetensors",
                   help="The actual official pretrained BF16 checkpoint; full SHA256 required")
    p.add_argument("--allow-short-prefix", action="store_true",
                   help="Diagnostics ONLY: permit matching fewer tokens than BF16 reference")
    p.add_argument("--workers", choices=(1, 2, 4, 8), type=int, default=4)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.timeout <= 1200:
        p.error("bounded timeout must be 1..1200 seconds")
    try:
        model, spec = resolve_verified_model(args.preset, args.model)
    except ValueError as exc:
        p.error(str(exc))
    exe = args.exe.resolve()
    if not exe.is_file() or exe.name not in ("rudy_test.exe", "rudy_test"):
        p.error("only the compiled first-party Rudy test executable can run this audit")
    reference_file = args.reference.resolve()
    checkpoint = args.bf16_checkpoint.resolve()
    try:
        reference, reference_sha = verify_reference(
            args.case, reference_file, args.stop_on_eos, checkpoint)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        p.error(str(exc))
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".native.json")
    log = out.with_suffix(".rudy.log")
    env = os.environ.copy()
    env.update({
        "RUDY_LFM3_GGUF_PATH": str(model),
        "RUDY_LFM3_OFFICIAL_TRACE_CASE": args.case,
        "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": str(args.tokens),
        "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(raw),
        "RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS": "1" if args.stop_on_eos else "0",
        "RUDY_LFM3_MATVEC_WORKERS": str(args.workers),
    })
    if raw.exists():
        raw.unlink()  # Never accept a stale result on a failed subprocess.
    started = time.monotonic()
    try:
        run = subprocess.run(
            [str(exe), "testNativeLFM3OfficialTraceSuite"],
            env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=args.timeout,
            check=False)
        output = run.stdout
        exit_code = run.returncode
    except subprocess.TimeoutExpired as error:
        output = str(error.stdout or "")
        exit_code = None
    log.write_text(output, encoding="utf-8")
    passed_process = (exit_code == 0 and
                      re.search(r"<<< \[1/1\] PASSED testNativeLFM3OfficialTraceSuite\b", output) is not None and
                      "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY" in output and
                      raw.is_file())
    outcome = None
    error_message = None
    if passed_process:
        try:
            native = json.loads(raw.read_text(encoding="utf-8"))
            outcome = compare_independent_bf16(native, reference, spec["variant"])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            error_message = str(exc)
    quality_matched = bool(
        outcome and (outcome["scoped_reference_prefix_pass"]
                     if args.allow_short_prefix else outcome["full_reference_pass"]))
    status = ("SCOPED_BF16_PARITY_PASS" if quality_matched
              else "QUALITY_DIVERGENCE" if outcome else "NO_GO_FAILED_NATIVE_OR_REFERENCE")
    record = {
        "status": status,
        "model_preset": args.preset,
        "model_variant": spec["variant"],
        "model_path": str(model),
        "official_model_sha256_reverified": spec["sha256"],
        "first_party_rudy_executable": str(exe),
        "first_party_executable_sha256": sha256(exe),
        "official_bf16_reference": str(reference_file),
        "official_bf16_reference_sha256": reference_sha,
        "official_bf16_checkpoint_sha256_verified_this_run": BF16_SHA,
        "bf16_reference_full_length_required": not args.allow_short_prefix,
        "case": args.case, "tokens_requested": args.tokens,
        "rudy_exit_code": exit_code,
        "rudy_suite_passed": passed_process,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "comparison": outcome,
        "error": error_message,
        "limitations": [
            "This explicitly selects original verified Q6_K for quality mode; compact Q4 and maximum Q8 stay available.",
            "No hardcoded logits, adjusted sampling probability or altered model weights.",
            "A BF16 prefix match on these prompts does not certify broad model quality or future contexts.",
            "Model checksum is verified; current source tree may contain unrelated uncommitted changes.",
            "No Instabox live performance certification or multi-tenant serving guarantee.",
        ],
    }
    out.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
    print(status, args.preset, f"first={outcome['native_first_token'] if outcome else None}",
          f"matched={outcome['matching_prefix_tokens'] if outcome else None}", flush=True)
    return 0 if status == "SCOPED_BF16_PARITY_PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
