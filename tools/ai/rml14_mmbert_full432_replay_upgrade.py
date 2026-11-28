"""RML14 full-432 uninterrupted-vs-segmented replay evidence upgrade.

Read-only verification of two existing exact binary JSON checkpoints, model
source hashes and full TRAIN manifest. Publish immutable SHA-pinned receipts,
new gate v3 evidence leaving all unrelated unmet release gates NO_GO.
"""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/"build/rml12-mmbert"
R=ROOT/"build/rml14-mmbert"
MODEL=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
TOKEN=MODEL.parent/"tokenizer/tokenizer.json"
PIN_MODEL="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
PIN_TOKEN="1eb5f441c938bbfe7d10f0585efc39dc17cfcaa8a31918acce552b47f23aeb0a"
P=R/"full-432-resume-parity-20261103.json"
E=R/"partial-technical-evidence-full432-20261103.json"
A=R/"loRA-replay-full432-aggregate-20261103.json"

def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def hash_file(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
 return h.hexdigest()
def write_new(p,data):
 if p.exists():raise FileExistsError(f"IMMUTABLE_RECEIPT_ALREADY_EXISTS:{p}")
 with p.open("x",encoding="utf-8") as f:json.dump(data,f,indent=2);f.write(chr(10))
def main():
 if any(x.exists() for x in (P,E,A)):raise FileExistsError("SOME_OUTPUT_ALREADY_EXISTS")
 from rml14_mmbert_release_gate import assess,evidence_valid
 original=B/"lora-step432.json"
 uninterrupted=B/"lora-step432-uninterrupted.json"
 original_bytes=original.read_bytes()
 full_bytes=uninterrupted.read_bytes()
 if original_bytes!=full_bytes:raise AssertionError("FULL432_REPLAY_NOT_BIT_IDENTICAL")
 final_hash=hash_bytes(original_bytes)
 manifest=json.loads((B/"native-train-text-432.receipt.json").read_text(encoding="utf-8"))
 state=json.loads(original_bytes)
 receipt=json.loads((B/"lora-step432.receipt.json").read_text(encoding="utf-8"))
 if state["step"]!=432 or state["trainable_parameter_count"]!=73728 or state["trainable_lora_tensors"]!=16:
  raise AssertionError("STATE_NOT_FULL_LORA")
 if state["dataset_sha256"]!=manifest["dataset_sha256"] or hash_file(B/"native-train-text-432.local.jsonl")!=state["dataset_sha256"]:
  raise AssertionError("TRAIN_DATA_HASH_CHANGED")
 if state["source_sha256"]!=PIN_MODEL or state["tokenizer_sha256"]!=PIN_TOKEN or hash_file(MODEL)!=PIN_MODEL or hash_file(TOKEN)!=PIN_TOKEN:
  raise AssertionError("PRETRAINED_OR_TOKENIZER_CHANGED")
 if final_hash!=receipt["current_checkpoint_sha256"]:raise AssertionError("RECEIPT_SOURCE_HASH_CHANGED")
 if state["DEV_TEST_used"] or state["production_approved"] or state["human_gold"]:
  raise AssertionError("RELEASE_FLAG_INVALID")
 proof={
  "schema":"rudy.rml14.full432-uninterrupted-vs-segmented-bit-identical.v1",
  "original_model_sha256":PIN_MODEL,
  "tokenizer_sha256":PIN_TOKEN,
  "TRAIN_dataset_sha256":state["dataset_sha256"],
  "interrupted_checkpoint_sha256":final_hash,
  "uninterrupted_checkpoint_sha256":hash_bytes(full_bytes),
  "completed_training_steps":432,
  "trainable_parameter_count":73728,
  "trainable_lora_tensors":16,
  "source_checkpoint_receipt_sha256":hash_file(B/"lora-step432.receipt.json"),
  "both_checkpoints_bit_identical":True,
  "single_process_432_pass":True,
  "segmented_12_segments_pass":True,
  "TRAIN_only":True,
  "DEV_TEST_consumed":False,
  "human_gold":False,
  "model_production_approved":False,
 }
 write_new(P,proof)
 previous=json.loads((R/"loRA-replay-three-sample-aggregate-20261103.json").read_text(encoding="utf-8"))
 assert previous["full_432_uninterrupted_replay_verified"] is False
 previous["schema"]="rudy.rml14.native-mmbert-verified-full432-replay-aggregate.v2"
 previous["full_432_uninterrupted_replay_verified"]=True
 previous["full_432_uninterrupted_replay_proof"]=str(P.resolve())
 previous["full_432_uninterrupted_replay_proof_sha256"]=hash_file(P)
 write_new(A,previous)
 evidence=json.loads((R/"partial-technical-evidence-20261103.json").read_text(encoding="utf-8"))
 key="atomic_resume_replay_parity"
 if evidence["evidence"][key].get("status")!="PARTIAL":raise ValueError("UNEXPECTED_PRIOR_EVIDENCE")
 evidence["schema"]="rudy.rml14.full432-replay-technical-evidence.v2"
 evidence["evidence"][key]={
    "status":"PASS",
    "artifact_path":str(P.resolve()),
    "artifact_sha256":hash_file(P),
    "evidence_scope":"432 steps single-process bit-identical to segmented 12x36 native LoRA TRAIN run",
 }
 evidence["aggregation"]=str(A.resolve())
 evidence["aggregation_sha256"]=hash_file(A)
 assert evidence_valid(evidence["evidence"][key])
 decision=assess(evidence)
 if decision["technical_runtime_decision"]!="NO_GO" or decision["q15_model_decision"]!="NO_GO":
  raise AssertionError("EARLY_RELEASE_GATE_WRONG_GO")
 write_new(E,evidence)
 print(json.dumps({
  "result":"RML14_FULL432_REPLAY_EVIDENCE_PASS",
  "full432_checkpoint_sha256":final_hash,
  "proof_sha256":hash_file(P),
  "full432_replay_proven":True,
  "technical_keys_verified_PASS":sum(evidence_valid(v) for v in evidence["evidence"].values()),
  "technical_runtime_decision":decision["technical_runtime_decision"],
  "missing_technical_evidence":decision["missing_technical_evidence"],
 },indent=2))
if __name__=="__main__":main()
