"""Operator-only receipt runner for frozen-encoder, HEAD-ONLY native experiment.

It does not train in Python. Actual text->tokenizer->22 layers->CE->AdamW
runs inside rudy-mmbert-native-head-train.exe. Never touches DEV/TEST.
Never overwrites a checkpoint, receipt, pretrained model, or tokenizer.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5")
BUILD=ROOT/"build/rml12-mmbert"
EXE=BUILD/"train-cargo/release/rudy-mmbert-native-head-train.exe"
CORPUS=BUILD/"native-train-text-432.local.jsonl"
MANIFEST=BUILD/"native-train-text-432.receipt.json"

def sha(path:Path)->str:
 d=hashlib.sha256()
 with path.open("rb") as f:
  for x in iter(lambda:f.read(1<<20),b""):d.update(x)
 return d.hexdigest()

def execute(start:int,end:int):
 if start%36 or end%36 or not 36<=start<end<=432:
  raise ValueError("RML12_HEAD_ONLY_STEPS_MUST_BE_MULTIPLES_OF_36")
 if not EXE.is_file() or not CORPUS.is_file() or not MANIFEST.is_file():
  raise FileNotFoundError("NATIVE_INPUTS_MISSING")
 lock=json.loads(MANIFEST.read_text(encoding="utf-8"))
 if (lock["count"]!=432 or lock["family_count"]!=36 or lock["dev_test_consumed"]
     or lock["independent_human_gold"] or sha(CORPUS)!=lock["dataset_sha256"]):
  raise RuntimeError("TRAIN_ONLY_SOURCE_LOCK_DRIFT")
 prev=BUILD/f"headtrain-step{start}.json"
 if not prev.is_file() or json.loads(prev.read_text(encoding="utf-8"))["step"]!=start:
  raise ValueError("PREVIOUS_HEAD_ONLY_STATE_INVALID")
 for step in range(start+36,end+1,36):
  out=BUILD/f"headtrain-step{step}.json"
  receipt=BUILD/f"headtrain-step{step}.receipt.json"
  if out.exists() or receipt.exists():
   raise FileExistsError(f"NO_OVERWRITE_CHECKPOINT_OR_RECEIPT_{step}")
  begin=time.monotonic()
  run=subprocess.run([str(EXE),str(BASE/"tokenizer/tokenizer.json"),
      str(BASE/"model.safetensors"),str(CORPUS),str(MANIFEST),
      str(out),"36",str(prev),str(MANIFEST)],
      cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
      encoding="utf-8",errors="replace",timeout=220)
  elapsed=time.monotonic()-begin
  if run.returncode!=0 or f"RML12_NATIVE_HEAD_TRAIN_PASS step={step} " not in run.stdout:
   raise RuntimeError(f"RML12_HEAD_TRAIN_STAGE_{step}_FAILED stderr={run.stderr[-600:]}")
  state=json.loads(out.read_text(encoding="utf-8"))
  if (state["step"]!=step or state["training_mode"]!="head_only_NOT_LORA"
      or state["production_approved"] or state["human_gold"]
      or state["dataset_sha256"]!=lock["dataset_sha256"]
      or len(state["heads"])!=3):
   raise RuntimeError("RML12_INVALID_HEAD_CHECKPOINT")
  result={
    "schema":"rudy.rml12.native-head-only-segment-receipt.v1",
    "trainer_sha256":sha(EXE),
    "checkpoint_sha256":sha(out),
    "checkpoint_previous_sha256":sha(prev),
    "original_model_sha256":lock["model_sha256"],
    "tokenizer_sha256":lock["tokenizer_sha256"],
    "TRAIN_dataset_sha256":lock["dataset_sha256"],
    "completed_train_rows":step,
    "added_rows":36,
    "wall_seconds":round(elapsed,3),
    "sum_train_ce":state["sum_train_ce"],
    "training_mode":"head_only_NOT_LORA",
    "research_only":True,"DEV_TEST_used":False,
    "technical_release_approved":False,
    "model_production_approved":False,
  }
  receipt.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
  print(f"RML12_NATIVE_HEAD_ONLY_RECEIPT {step}/432 elapsed={elapsed:.2f}s sha={result['checkpoint_sha256'][:16]}",flush=True)
  prev=out

if __name__=="__main__":
 p=argparse.ArgumentParser()
 p.add_argument("--start",type=int,required=True)
 p.add_argument("--end",type=int,required=True)
 a=p.parse_args()
 execute(a.start,a.end)
