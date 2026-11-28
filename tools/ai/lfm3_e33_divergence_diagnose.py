#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
Q6_SHA = "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
Q8_SHA = "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6"
BF16_SHA = "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
CASES = ("id_refund", "en_shipping")
PASS = "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_trace(exe: Path, model: Path, quant: str, case: dict, outdir: Path, timeout: int) -> dict:
    trace = outdir / f"{case['id']}-{quant.lower()}-diagnostic.json"
    log = outdir / f"{case['id']}-{quant.lower()}-diagnostic.log"
    env = os.environ.copy()
    env.update({
        "RUDY_LFM3_GGUF_PATH": str(model),
        "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(trace),
        "RUDY_LFM3_OFFICIAL_TRACE_CASE": case["id"],
        "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": "1",
        "RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS": "0",
        "RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE": "1",
        "RUDY_LFM3_OFFICIAL_TRACE_PROBE_IDS": ",".join(str(x) for x in case["official_top5_ids"]),
        "RUDY_LFM3_MATVEC_WORKERS": "4",
        "RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT": "0",
    })
    for key in (
        "RUDY_LFM3_EXPERIMENTAL_DIRECT_HEAD",
        "RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",
        "RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH",
        "RUDY_LFM3_EXPERIMENTAL_WINPOOL",
    ):
        env.pop(key, None)
    trace.unlink(missing_ok=True)
    started = time.monotonic()
    p = subprocess.run(
        [str(exe), "testNativeLFM3OfficialTraceSuite"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )
    elapsed = round(time.monotonic() - started, 3)
    log.write_text(p.stdout, encoding="utf-8")
    if p.returncode != 0 or PASS not in p.stdout or not trace.is_file():
        raise RuntimeError(f"{case['id']} {quant} native trace failed; exit={p.returncode}; log={log}")
    data = json.loads(trace.read_text(encoding="utf-8"))
    if data.get("quant_variant") != quant:
        raise RuntimeError(f"{case['id']} expected {quant}, got {data.get('quant_variant')}")
    if data.get("prompt_token_ids") != case["official_prompt_token_ids"]:
        raise RuntimeError(f"{case['id']} {quant} prompt IDs differ from official BF16 oracle")
    top_ids = data.get("native_first_step_top5_ids")
    top_logits = data.get("native_first_step_top5_logits")
    probe_ids = data.get("native_probe_ids")
    probe_logits = data.get("native_probe_logits")
    layer_l2 = data.get("native_last_prompt_layer_l2")
    if not (
        isinstance(top_ids, list) and len(top_ids) == 5 and
        isinstance(top_logits, list) and len(top_logits) == 5 and
        probe_ids == case["official_top5_ids"] and
        isinstance(probe_logits, list) and len(probe_logits) == 5 and
        isinstance(layer_l2, list) and len(layer_l2) == 24
    ):
        raise RuntimeError(f"{case['id']} {quant} incomplete diagnostic trace")
    if data.get("generated_token_ids", [None])[0] != top_ids[0]:
        raise RuntimeError(f"{case['id']} {quant} generated first token != diagnostic top1")
    probe = {str(k): float(v) for k, v in zip(probe_ids, probe_logits)}
    official_top1 = str(case["official_top5_ids"][0])
    official_top2 = str(case["official_top5_ids"][1])
    native_official_margin = probe[official_top1] - probe[official_top2]
    return {
        "quant": quant,
        "seconds": elapsed,
        "trace": str(trace.relative_to(ROOT)),
        "trace_sha256": sha256(trace),
        "log": str(log.relative_to(ROOT)),
        "first_id": int(top_ids[0]),
        "first_logit": float(top_logits[0]),
        "top5_ids": top_ids,
        "top5_logits": top_logits,
        "top2_margin": float(top_logits[0]) - float(top_logits[1]),
        "official_top5_overlap": len(set(top_ids) & set(case["official_top5_ids"])),
        "official_top5_probe_logits": probe,
        "native_margin_official_top1_minus_top2": native_official_margin,
        "layer_l2": layer_l2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    exe = args.exe.resolve()
    output = args.output.resolve()
    q6 = (ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf").resolve()
    q8 = (ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf").resolve()
    bf16 = (ROOT / "build/lfm3_r8e8_official/model.safetensors").resolve()
    oracle_file = (ROOT / "docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json").resolve()

    required = (exe, q6, q8, bf16, oracle_file)
    if not all(p.is_file() for p in required):
        ap.error("required executable/model/oracle missing")
    if sha256(q6) != Q6_SHA:
        ap.error("Q6 SHA mismatch")
    if sha256(q8) != Q8_SHA:
        ap.error("Q8 SHA mismatch")
    if sha256(bf16) != BF16_SHA:
        ap.error("BF16 SHA mismatch")

    oracle = json.loads(oracle_file.read_text(encoding="utf-8"))
    if oracle.get("official_bf16_sha256_reverified") != BF16_SHA:
        ap.error("BF16 oracle identity mismatch")
    by_id = {c["id"]: c for c in oracle.get("cases", [])}
    if any(name not in by_id for name in CASES):
        ap.error("required divergence case absent from BF16 oracle")

    outdir = output.parent / (output.stem + "-traces")
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in CASES:
        case = by_id[name]
        q6row = run_trace(exe, q6, "Q6_K", case, outdir, args.timeout)
        q8row = run_trace(exe, q8, "Q8_0", case, outdir, args.timeout)
        layer_rel = []
        for a, b in zip(q6row["layer_l2"], q8row["layer_l2"]):
            layer_rel.append(abs(float(a) - float(b)) / (1.0 + abs(float(b))))
        row = {
            "case": name,
            "language": case["language"],
            "official_bf16_first_id": case["official_first_id"],
            "official_bf16_top5_ids": case["official_top5_ids"],
            "official_bf16_top5_logits": case["official_top5_logits"],
            "official_bf16_top2_margin": case["official_top2_margin"],
            "q6": q6row,
            "q8": q8row,
            "q6_matches_bf16_first": q6row["first_id"] == case["official_first_id"],
            "q8_matches_bf16_first": q8row["first_id"] == case["official_first_id"],
            "q6_q8_layer_l2_max_relative_delta": max(layer_rel),
            "q6_q8_layer_l2_max_relative_delta_layer": layer_rel.index(max(layer_rel)),
            "q6_q8_layer_l2_relative_delta": layer_rel,
        }
        rows.append(row)
        print(
            name,
            "BF16", case["official_first_id"],
            "Q6", q6row["first_id"],
            "Q8", q8row["first_id"],
            "overlap", q6row["official_top5_overlap"], q8row["official_top5_overlap"],
            flush=True,
        )

    result = {
        "schema": "rudy.e33.divergence-diagnostics.v1",
        "status": "SCOPED_DIAGNOSTIC_PASS",
        "production_release": "NO_GO",
        "rudy_executable": str(exe),
        "rudy_executable_sha256": sha256(exe),
        "q6_sha256": Q6_SHA,
        "q8_sha256": Q8_SHA,
        "bf16_sha256": BF16_SHA,
        "bf16_oracle_sha256": sha256(oracle_file),
        "cases": rows,
        "summary": {
            "q6_first_token_matches": sum(r["q6_matches_bf16_first"] for r in rows),
            "q8_first_token_matches": sum(r["q8_matches_bf16_first"] for r in rows),
            "tested": len(rows),
        },
        "limitations": [
            "BF16 top-5 values are from the previously executed SHA-pinned official oracle; current GPU VRAM was insufficient to rerun BF16 layer traces safely.",
            "Q6/Q8 layer L2 comparison is not a substitute for BF16 per-layer residual vectors.",
            "First-token/top-k diagnostics do not establish complete answer quality.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("E33_DIAGNOSTIC_PASS", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
