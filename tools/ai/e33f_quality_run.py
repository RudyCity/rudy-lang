#!/usr/bin/env python3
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
Q6_SHA = "54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
RESULT_RE = re.compile(
    r"^RESULT\t([^\t]+)\tinput_tokens=(\d+)\toutput_tokens=(\d+)\teos=([01])\tseconds=([0-9.]+)\ttext_hex=([0-9a-f]*)$"
)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT/"docs/audits/e33f_quality/pilot-100.jsonl")
    ap.add_argument("--policy", type=Path, default=ROOT/"docs/audits/e33f_quality/full-answer-policy-v1.json")
    ap.add_argument("--split", choices=("pilot_holdout","pilot_dev","all"), default="pilot_holdout")
    ap.add_argument("--exe", type=Path, default=ROOT/"build/e33f_quality_runner/Release/rudy_e33f_quality_runner.exe")
    ap.add_argument("--model", type=Path, default=ROOT/"build/lfm3_r8e12_official/LFM3-1.7B-Q6_K.gguf")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--raw-log", type=Path, required=True)
    args = ap.parse_args()

    dataset = args.dataset.resolve()
    policy_path = args.policy.resolve()
    exe = args.exe.resolve()
    model = args.model.resolve()
    for p in (dataset, policy_path, exe, model):
        if not p.is_file():
            ap.error(f"missing required file: {p}")
    if sha256(model) != Q6_SHA:
        ap.error("Q6 model SHA mismatch")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("status") != "LOCKED_BEFORE_HOLDOUT_OUTPUT_REVIEW":
        ap.error("policy not locked")
    max_new = int(policy["max_new_tokens"])
    if not 1 <= max_new <= 128:
        ap.error("invalid max_new in policy")
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = rows if args.split == "all" else [r for r in rows if r["split"] == args.split]
    if not selected:
        ap.error("selected split empty")
    ids = [r["id"] for r in selected]
    if len(ids) != len(set(ids)):
        ap.error("duplicate IDs")
    if any("\t" in r["prompt"] or "\n" in r["prompt"] or "\r" in r["prompt"] for r in selected):
        ap.error("runner protocol requires one-line tab-free prompts")

    env = os.environ.copy()
    env["RUDY_LFM3_MATVEC_WORKERS"] = str(policy["workers"])
    env["RUDY_LFM3_EXPERIMENTAL_Q6_DIRECT_DOT"] = "1" if policy["experimental_q6_direct_dot"] else "0"
    env["RUDY_E33F_SYSTEM_TEXT"] = policy["system_text"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.raw_log.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    if args.raw_log.exists():
        args.raw_log.unlink()

    started = time.time()
    proc = subprocess.Popen(
        [str(exe), str(model), str(max_new)],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    for r in selected:
        proc.stdin.write(r["id"] + "\t" + r["prompt"] + "\n")
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.stdin.close()

    parsed = []
    ready = None
    exit_ok = None
    with args.raw_log.open("w", encoding="utf-8", buffering=1) as log:
        for line in proc.stdout:
            log.write(line)
            line = line.rstrip("\r\n")
            if line.startswith("READY "):
                ready = line
            elif line.startswith("EXIT_OK "):
                exit_ok = line
            else:
                m = RESULT_RE.match(line)
                if m:
                    rid, input_tokens, output_tokens, eos, seconds, text_hex = m.groups()
                    try:
                        text = bytes.fromhex(text_hex).decode("utf-8")
                    except (ValueError, UnicodeDecodeError) as exc:
                        text = f"<DECODE_ERROR:{exc}>"
                    item = {
                        "id": rid,
                        "input_tokens": int(input_tokens),
                        "output_tokens": int(output_tokens),
                        "eos": eos == "1",
                        "seconds": float(seconds),
                        "text": text,
                    }
                    parsed.append(item)
                    partial = {
                        "schema":"rudy.e33f.full-answer-run.v1",
                        "status":"RUNNING",
                        "split":args.split,
                        "expected":len(selected),
                        "completed":len(parsed),
                        "results":parsed,
                    }
                    args.output.write_text(json.dumps(partial, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    code = proc.wait()
    expected_ids = ids
    got_ids = [r["id"] for r in parsed]
    complete = (code == 0 and got_ids == expected_ids and exit_ok == f"EXIT_OK served={len(selected)} model_loads=1")
    result = {
        "schema":"rudy.e33f.full-answer-run.v1",
        "status":"PASS_NATIVE_RUN_COMPLETE" if complete else "NO_GO_INCOMPLETE_NATIVE_RUN",
        "split":args.split,
        "expected":len(selected),
        "completed":len(parsed),
        "runner_exit_code":code,
        "ready_line":ready,
        "exit_line":exit_ok,
        "elapsed_wall_seconds":round(time.time()-started,3),
        "dataset_sha256":sha256(dataset),
        "policy_sha256":sha256(policy_path),
        "runner_sha256":sha256(exe),
        "model_sha256":sha256(model),
        "system_policy":policy["system_text"],
        "max_new_tokens":max_new,
        "workers":policy["workers"],
        "q6_direct_dot":policy["experimental_q6_direct_dot"],
        "results":parsed,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(result["status"], f"{len(parsed)}/{len(selected)}", f"exit={code}", flush=True)
    return 0 if complete else 1

if __name__ == "__main__":
    raise SystemExit(main())
