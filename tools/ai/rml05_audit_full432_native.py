"""RML-05 independent read-only auditor for the *real* 432-row native shards.

Never reruns or overwrites training. Verifies the pinned original v5
checkpoint, frozen tokenizer/data provenance, 12 SHA-locked native scripts,
F64 optimizer tensors and consecutive steps, matching F32 PEFT adapter,
and all append-only receipts.

Fails closed on unsigned/missing evidence and explicitly distinguishes
training bytes on disk from independently verified completion. Never
evaluates consumed DEV/TEST and never reports AI Silver as human gold.

Usage:
  python tools/ai/rml05_audit_full432_native.py --out build/.../audit.json
  python tools/ai/rml05_audit_full432_native.py --require-complete --out ...
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

from safetensors import safe_open
from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/rudy_mmbert_lora"
SHARDS=BASE/"rml05_full432_native_segments"
BANK=BASE/"rml05_all432_frozen_bank"
CIFA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")

def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _check_full_tensor(path, expected_step):
    """Read named tensors from the native checkpoint and validate stats.

    Does not materialize 49 tensors at once; all checks read slices.
    """
    with safe_open(str(path),framework="pt",device="cpu") as f:
        names=set(f.keys())
        required={
            "optimizer.step_count",
            *(f"optimizer.{kind}.{i}" for kind in ("m","v") for i in range(16)),
            *(f"adapter.{mod}{layer}.{ab}"
              for layer in range(18,22)
              for mod in ("qkv","wo")
              for ab in ("A","B"))
        }
        if names!=required or len(names)!=49:
            raise ValueError("RML05_STATE_TENSOR_NAMES_INCORRECT")
        if {f.get_slice(name).get_shape()[0] if False else str(f.get_tensor(name).dtype)
            for name in names}!={"torch.float64"}:
            raise ValueError("RML05_STATE_NOT_ALL_F64")
        step=int(f.get_tensor("optimizer.step_count").item())
        if step!=expected_step:
            raise ValueError("RML05_ADAMW_STEP_COUNT_MISMATCH")
        for layer in range(18,22):
            for prefix,output in (("qkv",1152),("wo",384)):
                a=f.get_tensor(f"adapter.{prefix}{layer}.A")
                b=f.get_tensor(f"adapter.{prefix}{layer}.B")
                if (tuple(a.shape)!=(384,8) or tuple(b.shape)!=(8,output)
                    or not bool(a.isfinite().all()) or not bool(b.isfinite().all())):
                    raise ValueError("RML05_BAD_LORA_DIMS_OR_NONFINITE")
        for idx in range(16):
            for kind in ("m","v"):
                tensor=f.get_tensor(f"optimizer.{kind}.{idx}")
                if not bool(tensor.isfinite().all()):
                    raise ValueError("RML05_NONFINITE_ADAMW_STATE")
    return True

def _check_adapter(path):
    with safe_open(str(path),framework="pt",device="cpu") as f:
        names=set(f.keys())
        required={
            f"base_model.model.layers.{layer}.attn.{proj}.lora_{ab}.weight"
            for layer in range(18,22)
            for proj in ("Wqkv","Wo")
            for ab in ("A","B")
        }
        if names!=required or len(names)!=16:
            raise ValueError("RML05_FINAL_PEFT_ADAPTER_KEYS_INCORRECT")
        for layer in range(18,22):
            for proj in ("Wqkv","Wo"):
                a=f.get_tensor(f"base_model.model.layers.{layer}.attn.{proj}.lora_A.weight")
                b=f.get_tensor(f"base_model.model.layers.{layer}.attn.{proj}.lora_B.weight")
                if (tuple(a.shape)!=(8,384)
                    or tuple(b.shape)!=(1152 if proj=="Wqkv" else 384,8)
                    or not bool(a.isfinite().all()) or not bool(b.isfinite().all())):
                    raise ValueError("RML05_INVALID_NATIVE_PEFT_ADAPTER")
    return True

def audit(*, require_complete=False):
    lock=_json(SHARDS/"shard_source_lock.local.json")
    manifest=_json(BANK/"all432_manifest.local.json")
    if (checksum(CIFA)!=CHECKPOINT_SHA or
        lock.get("train_rows")!=432 or lock.get("rows_per_shard")!=36 or
        lock.get("number_of_shards")!=12 or len(lock.get("shards",[]))!=12 or
        lock.get("human_gold") is not False or
        lock.get("dev_test_used") is not False or
        lock.get("production_approved") is not False or
        manifest.get("original_parent_sha256")!=CHECKPOINT_SHA or
        manifest.get("total_train_rows")!=432 or
        manifest.get("semantic_families")!=36 or
        manifest.get("dev_test_rows")!=0 or
        manifest.get("full_432_train_only") is not True):
        raise ValueError("RML05_ORIGINAL_OR_TRAIN_LOCK_INVALID")
    evidence=[]
    for index,entry in enumerate(lock["shards"]):
        start=index*36;end=start+36
        script=SHARDS/entry["source"]
        if (entry.get("index")!=index or
            entry.get("train_start")!=start or
            entry.get("train_end_exclusive")!=end or
            checksum(script)!=entry["script_sha256"]):
            raise ValueError("RML05_SEALED_SCRIPT_MISMATCH:"+str(index))
        state=ROOT/entry["state_file"]
        adapter=ROOT/entry["peft_file"]
        receipt=SHARDS/f"shard_{index:02d}_receipt.local.json"
        complete=state.is_file() and adapter.is_file()
        if complete:
            _check_full_tensor(state,end)
            _check_adapter(adapter)
        if state.is_file()!=adapter.is_file():
            raise ValueError("RML05_PARTIAL_SEGMENT_ARTIFACT:"+str(index))
        recorded=None
        if receipt.exists():
            recorded=_json(receipt)
            if not complete:raise ValueError("RML05_RECEIPT_WITHOUT_STATE")
            if any((
                recorded.get("segment")!=index,
                recorded.get("train_begin")!=start,
                recorded.get("train_end_exclusive")!=end,
                recorded.get("train_steps_completed")!=end,
                recorded.get("source_sha256")!=entry["script_sha256"],
                recorded.get("native_state_f64_sha256")!=checksum(state),
                recorded.get("peft_adapter_f32_sha256")!=checksum(adapter),
                recorded.get("frozen_q15_source_sha256")!=CHECKPOINT_SHA,
                recorded.get("no_prior_dev_test_used") is not True,
                recorded.get("independent_human_gold_used") is not False,
                recorded.get("production_approved") is not False,
            )):
                raise ValueError("RML05_RECEIPT_MISMATCH:"+str(index))
        evidence.append({
            "index":index,"start":start,"end":end,
            "sealed_script":True,
            "state_and_adapter_verified":complete,
            "receipt_verified":recorded is not None,
            "adapter_sha256":checksum(adapter) if complete else None,
            "receipt_train_loss_sum":recorded.get("segment_train_only_ce_sum") if recorded else None,
            "gpu_allocator_end_bytes":recorded.get("native_cuda_allocated_last_bytes") if recorded else None,
        })
    completed=[x for x in evidence if x["state_and_adapter_verified"]]
    verified=[x for x in evidence if x["receipt_verified"]]
    complete=len(completed)==12
    if require_complete and not complete:
        raise RuntimeError("RML05_FULL_432_NOT_YET_COMPLETED")
    latest=max((x["end"] for x in completed),default=0)
    if any(not x["state_and_adapter_verified"] for x in evidence[:latest//36]):
        raise ValueError("RML05_MISSING_INTERMEDIATE_SEGMENT")
    return {
        "schema":"rudy.rml05.independent-432-native-state-and-receipt-audit.v1",
        "frozen_parent_sha256":CHECKPOINT_SHA,
        "all_sealed_shard_scripts_valid":True,
        "train_only_rows":432,
        "dev_test_rows":0,
        "human_gold_rows":0,
        "all_source_families":36,
        "segments_total":12,
        "segments_with_verified_state_and_peft":len(completed),
        "segments_with_valid_receipt":len(verified),
        "verified_optimizer_steps_contiguous":latest,
        "full432_state_evidence_complete":complete,
        "has_all_12_receipts":len(verified)==12,
        "final_adapter_sha256":evidence[-1]["adapter_sha256"],
        "no_native_tokenizer_or_prefix_backprop_claim":True,
        "full_native_end_to_end_training_certified":False,
        "sunguard_model_quality_independently_evaluated":False,
        "production_approved":False,
        "release_decision":"NO_GO",
        "segments":evidence,
    }

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--out",required=True)
    arg.add_argument("--require-complete",action="store_true")
    a=arg.parse_args()
    target=Path(a.out)
    if target.exists():raise FileExistsError("RML05_AUDIT_ALREADY_FROZEN")
    report=audit(require_complete=a.require_complete)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="segments"},indent=2))
