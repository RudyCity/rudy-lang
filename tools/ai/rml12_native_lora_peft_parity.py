"""Independent Q15 native LoRA PEFT export verification (offline, no training).

Check every F32 element against the sealed native JSON state, check standard
PEFT A/B shape and key naming, rank+alpha, original model immutability, and
rejection of incomplete state. Never touches TEST/DEV for metrics.
"""
from __future__ import annotations
import hashlib, json, math, subprocess, sys, tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build/rml12-mmbert"
SOURCE=BUILD/"lora-step432.json"
ADAPTER=BUILD/"lora-step432.peft.safetensors"
RECEIPT=BUILD/"lora-step432-peft-parity.json"
EXPORTER=BUILD/"native-lora-cargo/release/export_peft.exe"
MODEL=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
MODEL_SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"

def sha(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):d.update(x)
    return d.hexdigest()

def main():
    import torch
    import numpy as np
    from safetensors import safe_open
    if RECEIPT.exists():raise FileExistsError("PEFT_PARITY_RECEIPT_IMMUTABLE")
    state=json.loads(SOURCE.read_text(encoding="utf-8"))
    tensors={}
    metas={}
    with safe_open(str(ADAPTER),framework="pt",device="cpu") as handle:
        metas=handle.metadata()
        keys=list(handle.keys())
        for key in keys:tensors[key]=handle.get_tensor(key)
    if len(tensors)!=16:raise ValueError("EXPECTED_16_STANDARD_PEFT_TENSORS")
    if (metas["format"]!="pt" or metas["lora_rank"]!="8" or
        metas["lora_alpha"]!="16" or metas["train_rows"]!="432" or
        metas["production_approved"]!="false" or
        metas["frozen_parent_sha256"]!=MODEL_SHA or
        metas["native_training_state_sha256"]!=sha(SOURCE)):
        raise ValueError("PEFT_PIN_OR_METADATA_INVALID")
    mismatches=[]
    counts=0
    for a in state["adapters"]:
        layer=a["layer"]
        for projection,outdim in [("Wqkv",1152),("Wo",384)]:
            for side,shape in [("A",(8,384)),("B",(outdim,8))]:
                key=f"base_model.model.layers.{layer}.attn.{projection}.lora_{side}.weight"
                t=tensors.get(key)
                if t is None or tuple(t.shape)!=shape or t.dtype!=torch.float32:
                    raise ValueError(f"INVALID_STANDARD_PEFT_SHAPE:{key}")
                original=np.asarray(a[projection][side.lower()],dtype=np.float32).reshape(shape)
                actual=t.numpy()
                if not np.array_equal(actual,original):
                    mismatches.append(key)
                if not np.isfinite(actual).all():raise ValueError("NONFINITE_PEFT_WEIGHT")
                counts+=actual.size
    if mismatches or counts!=73728:
        raise AssertionError(f"PEFT_EXACT_F32_MISMATCHES:{mismatches}")
    if sha(MODEL)!=MODEL_SHA:raise AssertionError("PRETRAINED_MODEL_CHANGED")
    negative=[]
    with tempfile.TemporaryDirectory(prefix="rml12-peft-negative-",dir=BUILD) as tmp:
        d=Path(tmp)
        path=d/"incomplete.safetensors"
        r=subprocess.run([str(EXPORTER),str(BUILD/"lora-step2-continuous.json"),str(path)],
                         capture_output=True,text=True,timeout=45,cwd=ROOT)
        if r.returncode==0 or path.exists():raise AssertionError("EXPORTED_INCOMPLETE_CHECKPOINT")
        negative.append("incomplete_step2_export_rejected")
        artifact_before=sha(ADAPTER)
        r=subprocess.run([str(EXPORTER),str(SOURCE),str(ADAPTER)],
                         capture_output=True,text=True,timeout=45,cwd=ROOT)
        if r.returncode==0 or sha(ADAPTER)!=artifact_before:
            raise AssertionError("PEFT_IMMUTABLE_COLLISION_NOT_REJECTED")
        negative.append("immutable_output_collision_rejected")
    result={
      "schema":"rudy.rml12.native-lora-standard-peft-f32-exact-parity.v1",
      "peft_sha256":sha(ADAPTER),
      "native_state_sha256":sha(SOURCE),
      "original_model_sha256":MODEL_SHA,
      "train_rows_completed":432,
      "lora_rank":8,"lora_alpha":16,
      "peft_tensor_count":len(tensors),
      "f32_elements_compared":counts,
      "f32_mismatches":0,
      "all_tensors_loadable_through_standard_safetensors":True,
      "negative_controls":negative,
      "human_gold":False,
      "model_production_approved":False,
      "pass":True,
    }
    RECEIPT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":sys.exit(main() or 0)
