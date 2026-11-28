"""RML12 432 TRAIN-only native streaming text -> 22-layer -> logits validation.

Python is the offline dataset carrier and verifier only. Inference itself is the
C binary, with Rust tokenizer and Rust model loader/forward, no Python model ops.
No sample text or logits copied into the report; TEST/DEV never loaded.
"""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools/ai"))
from rml10_mmbert_native_differential import training_rows
BIN=ROOT/"build/rml12-mmbert/native-pipeline/Release/rml12_native_stream_driver.exe"
TOKENIZER=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json")
MODEL=TOKENIZER.parent.parent/"model.safetensors"
OUT=ROOT/"build/rml12-mmbert/native-432-train-forward.json"
def run():
    start=time.perf_counter()
    data=training_rows()
    if len(data)!=432 or len({rid for rid,_,_ in data})!=432:
        raise ValueError("INVALID_TRAIN_SPLIT")
    payload=bytearray()
    for rid,text,expected in data:
        encoded=text.encode("utf-8",errors="strict")
        if not (0<len(encoded)<=262144):raise ValueError("bad train text")
        payload.extend(struct.pack("<I",len(encoded)))
        payload.extend(encoded)
    payload.extend(struct.pack("<I",0))
    command=[str(BIN),str(TOKENIZER),str(MODEL)]
    r=subprocess.run(command,input=bytes(payload),capture_output=True,timeout=240)
    if r.returncode!=0:
        raise RuntimeError(f"NATIVE_432_PROCESS_FAILED:{r.returncode}, {r.stderr[-1500:].decode(errors='replace')}")
    lines=r.stdout.decode("utf-8",errors="strict").splitlines()
    if len(lines)!=len(data):raise ValueError("NATIVE_TRAIN_OUTPUT_COUNT_MISMATCH")
    count_diffs=[]
    nonfinite=0
    classes=set()
    for i,((rid,_,expected),line) in enumerate(zip(data,lines)):
        got=json.loads(line)
        ids_count=got["token_count"]
        if got["sample"]!=i:raise ValueError("sample sequence mismatch")
        if ids_count!=len(expected):count_diffs.append({"row":rid,"expected":len(expected),"actual":ids_count})
        logits=got["logits"]
        if not (1<=len(logits)<=64):raise ValueError("missing logits")
        classes.add(len(logits))
        if any(not isinstance(x,(int,float)) or abs(x)>1e20 for x in logits):nonfinite+=1
    report={
      "schema":"rudy.rml12.native-train-only-432-forward.v1",
      "cases":432,
      "unique_train_ids":432,
      "native_binary_sha256":hashlib.sha256(BIN.read_bytes()).hexdigest(),
      "verified_against_pinned_train_token_lengths":len(data)-len(count_diffs),
      "count_mismatch":count_diffs[:8],
      "nonfinite_or_invalid_logits_rows":nonfinite,
      "logit_class_counts":sorted(classes),
      "elapsed_seconds":round(time.perf_counter()-start,2),
      "uses_native_rust_tokenizer":True,
      "uses_native_rust_encoder":True,
      "uses_python_for_native_inference":False,
      "dataset":"train_only",
      "optimizer_step_executed":False,
      "release_approved":False,
      "pass":len(count_diffs)==0 and nonfinite==0,
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    return 0 if report["pass"] else 1
if __name__=="__main__":sys.exit(run())
