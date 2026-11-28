#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
ORACLE_TOOL = ROOT / "tools/ai/lfm3_r8e11_independent_numpy_prefill.py"
BF16_ORACLE = ROOT / "docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json"
MODELS = {
    "Q6_K": (
        ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf",
        "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6",
    ),
    "Q8_0": (
        ROOT / "build/lfm3_r8e12_official/LFM3-1.7B-Q8_0.gguf",
        "8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6",
    ),
}
CASES = ("id_refund", "en_shipping")
PASS = "Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY"
N, D = 24, 2048


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_oracle_module():
    spec = importlib.util.spec_from_file_location("rudy_e33_independent_numpy", ORACLE_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load independent NumPy oracle")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raw_vectors(path: Path) -> np.ndarray:
    expected = N * D * 4
    if not path.is_file() or path.stat().st_size != expected:
        raise RuntimeError(f"invalid 24x2048 vector file: {path}")
    x = np.fromfile(path, dtype="<f4").reshape(N, D)
    if not np.isfinite(x).all():
        raise RuntimeError(f"non-finite vector file: {path}")
    return x


def compare_vectors(ref: np.ndarray, native: np.ndarray) -> dict:
    a = ref.astype(np.float64)
    b = native.astype(np.float64)
    absdiff = np.abs(a - b)
    good = np.all(absdiff <= 2e-4 * (1.0 + np.abs(a)), axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.sum(a * b, axis=1) / denom
    rmse = np.sqrt(np.mean((a - b) ** 2, axis=1))
    maxabs = np.max(absdiff, axis=1)
    return {
        "all_layers_component_parity": bool(np.all(good)),
        "per_layer_pass": [bool(x) for x in good],
        "min_cosine": float(np.min(cosine)),
        "max_rmse": float(np.max(rmse)),
        "max_abs_diff": float(np.max(maxabs)),
        "max_abs_diff_layer": int(np.argmax(maxabs)),
        "cosine_by_layer": [float(x) for x in cosine],
        "rmse_by_layer": [float(x) for x in rmse],
        "max_abs_diff_by_layer": [float(x) for x in maxabs],
    }


def native_export(exe: Path, model: Path, quant: str, case: dict,
                  trace: Path, vectors: Path, log: Path, timeout: int) -> dict:
    trace.unlink(missing_ok=True)
    vectors.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "RUDY_LFM3_GGUF_PATH": str(model),
        "RUDY_LFM3_OFFICIAL_TRACE_FILE": str(trace),
        "RUDY_LFM3_OFFICIAL_TRACE_CASE": case["id"],
        "RUDY_LFM3_OFFICIAL_TRACE_TOKENS": "1",
        "RUDY_LFM3_OFFICIAL_TRACE_STOP_ON_EOS": "0",
        "RUDY_LFM3_OFFICIAL_TRACE_DIAGNOSE": "1",
        "RUDY_LFM3_OFFICIAL_TRACE_PROBE_IDS": ",".join(str(x) for x in case["official_top5_ids"]),
        "RUDY_LFM3_OFFICIAL_TRACE_VECTORS_FILE": str(vectors),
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
    if p.returncode != 0 or PASS not in p.stdout or not trace.is_file() or not vectors.is_file():
        raise RuntimeError(f"native vector export failed {case['id']} {quant}: {log}")
    data = json.loads(trace.read_text(encoding="utf-8"))
    if data.get("quant_variant") != quant:
        raise RuntimeError("native quant variant mismatch")
    if data.get("prompt_token_ids") != case["official_prompt_token_ids"]:
        raise RuntimeError("native prompt IDs differ from BF16 oracle")
    return {"trace": data, "elapsed_seconds": elapsed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    exe = args.exe.resolve()
    output = args.output.resolve()
    if not exe.is_file():
        ap.error("first-party Rudy executable missing")
    if not BF16_ORACLE.is_file():
        ap.error("BF16 oracle missing")
    for model, expected in MODELS.values():
        if not model.is_file() or sha256(model) != expected:
            ap.error(f"model SHA mismatch: {model}")

    official = json.loads(BF16_ORACLE.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in official["cases"]}
    oracle = load_oracle_module()

    build_dir = ROOT / "build/e33_quant_numpy"
    trace_dir = output.parent / (output.stem + "-traces")
    build_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for case_name in CASES:
        case = by_id[case_name]
        for quant, (model, expected_sha) in MODELS.items():
            stem = f"{case_name}-{quant.lower()}"
            native_trace = trace_dir / f"{stem}-native.json"
            native_log = trace_dir / f"{stem}-native.log"
            native_vec_path = build_dir / f"{stem}-native-24x2048.f32"
            numpy_vec_path = build_dir / f"{stem}-numpy-24x2048.f32"

            native = native_export(
                exe, model, quant, case, native_trace, native_vec_path, native_log, args.timeout
            )
            native_data = native["trace"]
            probe_ids = list(dict.fromkeys(case["official_top5_ids"] + native_data["native_first_step_top5_ids"]))

            oracle.MODEL = model
            started = time.monotonic()
            with threadpool_limits(limits=4):
                numpy_vectors, layer_stats, numpy_logits = oracle.run_case(
                    case["official_prompt_token_ids"], probe_ids=probe_ids
                )
            numpy_elapsed = round(time.monotonic() - started, 3)
            numpy_vectors.astype("<f4").tofile(numpy_vec_path)

            native_vectors = raw_vectors(native_vec_path)
            numpy_vectors = np.asarray(numpy_vectors, dtype=np.float32)
            parity = compare_vectors(numpy_vectors, native_vectors)

            native_probe = {
                int(k): float(v)
                for k, v in zip(
                    native_data.get("native_probe_ids", []),
                    native_data.get("native_probe_logits", []),
                )
            }
            # Native exported official top-5 only; top-5 native candidates may add
            # IDs absent from that set, so compute only the intersection here.
            common = sorted(set(native_probe) & {int(k) for k in numpy_logits})
            probe_errors = {
                str(k): float(numpy_logits[str(k)]) - native_probe[k] for k in common
            }

            # All layer norms must independently agree with the raw vector files.
            numpy_norms = np.linalg.norm(numpy_vectors.astype(np.float64), axis=1)
            native_norms = np.linalg.norm(native_vectors.astype(np.float64), axis=1)
            trace_norms = np.asarray(native_data["native_last_prompt_layer_l2"], dtype=np.float64)
            if not np.allclose(native_norms, trace_norms, rtol=2e-5, atol=2e-5):
                raise RuntimeError(f"native vector/trace norm mismatch {stem}")
            independent_norms = np.asarray([r["l2"] for r in layer_stats], dtype=np.float64)
            if not np.allclose(numpy_norms, independent_norms, rtol=2e-5, atol=2e-5):
                raise RuntimeError(f"NumPy vector/report norm mismatch {stem}")

            row = {
                "case": case_name,
                "quant": quant,
                "model_sha256": expected_sha,
                "native_elapsed_seconds": native["elapsed_seconds"],
                "numpy_elapsed_seconds": numpy_elapsed,
                "prompt_token_count": len(case["official_prompt_token_ids"]),
                "native_first_id": native_data["generated_token_ids"][0],
                "official_bf16_first_id": case["official_first_id"],
                "native_trace": str(native_trace.relative_to(ROOT)),
                "native_trace_sha256": sha256(native_trace),
                "native_vectors": str(native_vec_path.relative_to(ROOT)),
                "native_vectors_sha256": sha256(native_vec_path),
                "numpy_vectors": str(numpy_vec_path.relative_to(ROOT)),
                "numpy_vectors_sha256": sha256(numpy_vec_path),
                "gguf_numpy_vs_native": parity,
                "numpy_probe_logits": numpy_logits,
                "native_official_probe_logits": {str(k): native_probe[k] for k in common},
                "numpy_minus_native_probe_logit": probe_errors,
                "max_abs_probe_logit_error": max((abs(v) for v in probe_errors.values()), default=0.0),
            }
            rows.append(row)
            print(
                stem,
                "component_parity", parity["all_layers_component_parity"],
                "min_cos", f"{parity['min_cosine']:.9f}",
                "max_abs", f"{parity['max_abs_diff']:.9g}",
                "probe_err", f"{row['max_abs_probe_logit_error']:.9g}",
                flush=True,
            )
            if not parity["all_layers_component_parity"]:
                raise RuntimeError(f"independent GGUF vs native parity failed: {stem}")

    result = {
        "schema": "rudy.e33.independent-gguf-numpy-vs-native.v1",
        "status": "PASS_ALL_FOUR_GGUF_NUMPY_NATIVE_COMPONENT_PARITY",
        "production_release": "NO_GO",
        "rudy_executable": str(exe),
        "rudy_executable_sha256": sha256(exe),
        "bf16_oracle_sha256": sha256(BF16_ORACLE),
        "rows": rows,
        "root_cause_scope": (
            "For these two prefixes and both official Q6_K/Q8_0 GGUFs, independent NumPy "
            "GGUF math agrees with Rudy native across all 24x2048 last-prompt-token layer "
            "components within the predeclared R8-E11 tolerance. First-token differences "
            "versus official BF16 are therefore explained by quantized-model numerical "
            "differences rather than a detected Rudy forward-kernel discrepancy on this scope."
        ),
        "limits": [
            "This does not prove all prompts or all tensors are bug-free.",
            "Official BF16 per-layer vectors were not rerun because current free GPU VRAM was insufficient.",
            "Full answer quality and target-host production gates remain separate.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("E33_NUMPY_NATIVE_PASS", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
