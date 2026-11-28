"""RML12 native last-4 LoRA segmented full-TRAIN runner.

Checkpoints and their receipts are immutable. Each segment is a fresh Rudy native
process, so resumability is exercised in real executions. Cika checkpoint and
tokenizer are read-only SHA-pinned. 432 TRAIN only; no DEV/TEST.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/"build/rml12-mmbert"
BASE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5")
EXE=B/"native-lora-cargo/release/rudy-mmbert-native-lora-train.exe"
DATA=B/"native-train-text-432.local.jsonl"
MANIFEST=B/"native-train-text-432.receipt.json"
MODEL=BASE/"model.safetensors"
TOKEN=BASE/"tokenizer/tokenizer.json"
MODEL_SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
TOKEN_SHA="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):d.update(chunk)
    return d.hexdigest()

def check_state(path,expected,manifest):
    v=json.loads(path.read_text(encoding="utf-8"))
    if (v["schema"]!="rudy.rml12.native-mmbert-last4-lora-adamw.v1" or
        v["training_mode"]!="native_last4_Wqkv_Wo_LoRA_r8" or
        v["step"]!=expected or v["train_rows_completed"]!=expected or
        v["trainable_parameter_count"]!=73728 or v["trainable_lora_tensors"]!=16 or
        v["source_sha256"]!=MODEL_SHA or v["tokenizer_sha256"]!=TOKEN_SHA or
        v["dataset_sha256"]!=manifest["dataset_sha256"] or
        v["DEV_TEST_used"]!=False or v["production_approved"]!=False or
        v["human_gold"]!=False or len(v["adapters"])!=4):
        raise ValueError(f"RML12_STAGE_{expected}_STATE_INVALID")
    for layer,item in enumerate(v["adapters"],18):
        if item["layer"]!=layer:raise ValueError("MODULE_ORDER_DRIFT")
        for key,bsz in (("Wqkv",9216),("Wo",3072)):
            if len(item[key]["a"])!=3072 or len(item[key]["b"])!=bsz:
                raise ValueError("LORA_PARAM_SIZE_DRIFT")
    return v

def run(start,end):
    if not (start%36==0 and end%36==0 and 36<=start<end<=432):
        raise ValueError("RML12_STAGE_BOUNDARIES_MUST_BE_MULTIPLES_OF_36")
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest["count"]!=432 or manifest["family_count"]!=36 or
        manifest["dev_test_consumed"]!=False or
        manifest["dataset_sha256"]!=sha(DATA) or
        manifest["model_sha256"]!=MODEL_SHA or manifest["tokenizer_sha256"]!=TOKEN_SHA):
        raise ValueError("RML12_INVALID_TRAIN_SOURCE")
    if sha(MODEL)!=MODEL_SHA or sha(TOKEN)!=TOKEN_SHA:raise ValueError("PINNED_CHECKPOINT_CHANGED")
    exe_sha=sha(EXE)
    prev=B/f"lora-step{start}.json"
    check_state(prev,start,manifest)
    for step in range(start+36,end+1,36):
        out=B/f"lora-step{step}.json"
        receipt=B/f"lora-step{step}.receipt.json"
        if out.exists() or receipt.exists() or out.with_suffix(".pending").exists():
            raise FileExistsError(f"RML12_CHECKPOINT_OR_RECEIPT_ALREADY_EXISTS_{step}")
        prev_sha=sha(prev)
        t=time.perf_counter()
        cmd=[str(EXE),str(TOKEN),str(MODEL),str(DATA),str(MANIFEST),
             str(out),"36",str(prev)]
        env=os.environ.copy()
        env["RAYON_NUM_THREADS"]="4"  # Controlled shared-machine CPU budget.
        proc=subprocess.run(cmd,capture_output=True,text=True,
                            errors="replace",timeout=180,cwd=ROOT,env=env)
        elapsed=round(time.perf_counter()-t,3)
        if proc.returncode or f"RML12_NATIVE_FULL22_LORA_TRAIN_PASS step={step} " not in proc.stdout:
            raise RuntimeError(f"RML12_STEP_{step}_FAILED {proc.returncode} {proc.stderr[-800:]}")
        state=check_state(out,step,manifest)
        result={
            "schema":"rudy.rml12.native-lora-train-segment-receipt.v1",
            "from_step":step-36,"to_step":step,
            "source_sha256":MODEL_SHA,"tokenizer_sha256":TOKEN_SHA,
            "TRAIN_dataset_sha256":manifest["dataset_sha256"],
            "runtime_sha256":exe_sha,
            "previous_checkpoint_sha256":prev_sha,
            "current_checkpoint_sha256":sha(out),
            "trainable_params":73728,"trainable_lora_tensors":16,
            "sum_train_cross_entropy":state["sum_train_ce"],
            "elapsed_seconds":elapsed,
            "rayon_threads":4,
            "checkpoint_atomic":True,
            "TRAIN_only":True,"DEV_TEST_used":False,
            "independent_human_gold":False,"production_approved":False,
        }
        with receipt.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2);f.write("\n")
        print(f"RML12_NATIVE_LORA_SEGMENT_PASS {step}/432 wall={elapsed}s sha={result['current_checkpoint_sha256'][:20]}",flush=True)
        prev=out
    assert sha(MODEL)==MODEL_SHA and sha(TOKEN)==TOKEN_SHA
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    a=p.parse_args()
    run(a.start,a.end)
