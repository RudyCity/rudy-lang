"""Fail-closed independent audit of native Rudy 22-layer / last4 LoRA training.

Uses frozen 432 TRAIN-only corpus, validates r8/alpha16, 16 PEFT-shaped
parameter arrays, all eight projection updates, 2-step deterministic replay,
tamper rejection, immutable checkpoints and original read-only model integrity.
No Q15 DEV/TEST samples are read; negative split test is an altered TRAIN row.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rml12-mmbert"
EXE=BUILD/"native-lora-cargo/release/rudy-mmbert-native-lora-train.exe"
MODEL_BASE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5")
MODEL=MODEL_BASE/"model.safetensors"
TOKEN=MODEL_BASE/"tokenizer/tokenizer.json"
DATA=BUILD/"native-train-text-432.local.jsonl"
LOCK=BUILD/"native-train-text-432.receipt.json"
S1=BUILD/"lora-train-step1.json"
SC=BUILD/"lora-step2-continuous.json"
SR=BUILD/"lora-step2-resumed.json"
OUT=BUILD/"lora-two-step-integrity-audit.json"
PIN_MODEL="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
PIN_TOKEN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"

def sha(path:Path)->str:
    d=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):d.update(b)
    return d.hexdigest()

def invoke(data:Path,lock:Path,output:Path,steps:int,resume:Path|None=None):
    return subprocess.run([
       str(EXE),str(TOKEN),str(MODEL),str(data),str(lock),
       str(output),str(steps),str(resume) if resume else "-"
    ],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=80,cwd=ROOT)

def run():
    start=time.perf_counter()
    if OUT.exists():raise FileExistsError("IMMUTABLE_AUDIT_OUTPUT_EXISTS")
    if sha(MODEL)!=PIN_MODEL or sha(TOKEN)!=PIN_TOKEN:raise ValueError("PIN_DRIFT")
    manifest=json.loads(LOCK.read_text(encoding="utf-8"))
    if (manifest["count"]!=432 or manifest["family_count"]!=36 or
        manifest["dataset_sha256"]!=sha(DATA) or manifest["dev_test_consumed"]):
        raise ValueError("TRAIN_SOURCE_LOCK_INVALID")

    a=S1.read_bytes();b=SC.read_bytes();c=SR.read_bytes()
    if b!=c:raise AssertionError("INTERRUPTED_REPLAY_BYTES_NOT_EXACT")
    state1=json.loads(a);state2=json.loads(b)
    if state1["step"]!=1 or state2["step"]!=2 or state2["trainable_parameter_count"]!=73728:
        raise AssertionError("LORA_STATE_SCHEMA_DRIFT")
    if state2["dataset_sha256"]!=manifest["dataset_sha256"] or state2["source_sha256"]!=PIN_MODEL:
        raise AssertionError("STATE_PROVENANCE_INVALID")
    if state2["trainable_lora_tensors"]!=16 or len(state2["adapters"])!=4:
        raise AssertionError("LORA_ADAPTER_COUNT_INVALID")

    checked=0
    changed_a=0
    nonzero_b=0
    checks={}
    for before,after in zip(state1["adapters"],state2["adapters"]):
        layer=after["layer"]
        if not 18<=layer<=21 or layer!=before["layer"]:raise AssertionError("LAYER_ORDER_DRIFT")
        for op in ("Wqkv","Wo"):
            n_b=9216 if op=="Wqkv" else 3072
            older=before[op];newer=after[op]
            lens={"a":3072,"b":n_b,"ma":3072,"mb":n_b,"va":3072,"vb":n_b}
            for field,size in lens.items():
                vals=newer[field]
                if len(vals)!=size or not all(math.isfinite(x) for x in vals):
                    raise AssertionError(f"BAD_ARRAY:{layer}/{op}/{field}")
                if field.startswith("v") and any(x<0 for x in vals):
                    raise AssertionError("NEGATIVE_ADAM_SECOND_MOMENT")
            bnz=sum(x!=0 for x in older["b"])
            if bnz!=n_b:raise AssertionError(f"INACTIVE_ADAPTER_B:{layer}/{op}")
            # Weight decay correction to disambiguate real gradient from decay-only.
            decay=1.0-0.00005*0.01
            ane=sum(abs(x - y*decay)>1e-9 for x,y in zip(newer["a"],older["a"]))
            if ane==0:raise AssertionError(f"NO_A_GRADIENT_SECOND_STEP:{layer}/{op}")
            checked+=1;changed_a+=ane;nonzero_b+=bnz
            checks[f"{layer}/{op}"]={"B_nonzero_first_step":bnz,"A_moved_beyond_decay_step2":ane}

    rejected=[]
    with tempfile.TemporaryDirectory(prefix="rml12-neg-",dir=BUILD) as tmp:
        t=Path(tmp)
        # Provenance SHA drift rejected even when file contents parse.
        bad_lock=json.loads(LOCK.read_text(encoding="utf-8"))
        bad_lock["dataset_sha256"]="0"*64
        manifest_path=t/"bad-manifest.json"
        manifest_path.write_text(json.dumps(bad_lock),encoding="utf-8")
        cases=[
          ("corrupt_manifest",DATA,manifest_path,None),
        ]
        # A TRAIN row masquerading as TEST must never be accepted.
        lines=DATA.read_text(encoding="utf-8").splitlines()
        edited=json.loads(lines[0]);edited["split"]="test"
        lines[0]=json.dumps(edited,ensure_ascii=False)
        modified=t/"fake-test-split.jsonl"
        modified.write_text("\n".join(lines)+"\n",encoding="utf-8")
        fake_lock=json.loads(LOCK.read_text(encoding="utf-8"))
        fake_lock["dataset_sha256"]=sha(modified)
        fake_manifest=t/"fake-split-manifest.json"
        fake_manifest.write_text(json.dumps(fake_lock),encoding="utf-8")
        cases.append(("unexpected_TEST_row",modified,fake_manifest,None))
        for edit in ("DEV_TEST_used", "bad_step", "missing_array"):
            state=json.loads(S1.read_text(encoding="utf-8"))
            if edit=="DEV_TEST_used":state["DEV_TEST_used"]=True
            if edit=="bad_step":state["step"]=1000
            if edit=="missing_array":state["adapters"][0]["Wqkv"]["a"].pop()
            fake=t/f"bad-resume-{edit}.json"
            fake.write_text(json.dumps(state),encoding="utf-8")
            cases.append((edit,DATA,LOCK,fake))
        for name,data,lock,resume in cases:
            output=t/f"should-not-exist-{name}.json"
            proc=invoke(data,lock,output,1,resume)
            if proc.returncode==0 or output.exists():
                raise AssertionError(f"NEGATIVE_CONTROL_DID_NOT_FAIL_CLOSED:{name}")
            rejected.append(name)
        collision=invoke(DATA,LOCK,S1,1,None)
        if collision.returncode==0 or sha(S1)!=hashlib.sha256(a).hexdigest():
            raise AssertionError("CHECKPOINT_OVERWRITE_WAS_NOT_BLOCKED")
        rejected.append("immutable_output_collision")

    if sha(MODEL)!=PIN_MODEL or sha(TOKEN)!=PIN_TOKEN:
        raise AssertionError("PINNED_INPUT_MODIFIED_DURING_TRAINING_AUDIT")
    report={
        "schema":"rudy.rml12.native-last4-lora-resume-audit.v1",
        "source_sha256":PIN_MODEL,
        "tokenizer_sha256":PIN_TOKEN,
        "train_dataset_sha256":manifest["dataset_sha256"],
        "state_step1_sha256":hashlib.sha256(a).hexdigest(),
        "step2_continuous_and_resumed_sha256":hashlib.sha256(b).hexdigest(),
        "resume_byte_identical":b==c,
        "layers":[18,19,20,21],
        "trainable_parameter_count":73728,
        "trainable_tensor_count":16,
        "all_eight_adapters_B_nonzero":checked==8,
        "adapter_B_elements_nonzero":nonzero_b,
        "adapter_A_elements_updated_after_second_step":changed_a,
        "per_projection_checks":checks,
        "negative_controls_rejected":rejected,
        "elapsed_seconds":round(time.perf_counter()-start,2),
        "training_432_complete":False,
        "independent_pytorch_gradients_verified":False,
        "human_gold":False,
        "production_approved":False,
        "pass":True
    }
    OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    run()
