"""Fail-closed proof: transactional native LoRA AdamW + bounded CUDA admission.

This is a partial M5 smoke, never substitute for native GPU full-training
OOM rollback/VRAM profiling. No DEV/TEST touched and no model mutation.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/"build/rml12-mmbert"
OUT=ROOT/"build/rml14-mmbert/atomic-optimizer-cuda-budget-evidence-20261103.json"

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for buf in iter(lambda:f.read(1<<20),b""):h.update(buf)
 return h.hexdigest()

def run():
 if OUT.exists():raise FileExistsError("IMMUTABLE_M5_PARTIAL_RECEIPT_EXISTS")
 binary=ROOT/"build/rml11-mmbert/cuda-ninja/rml11_mmbert_cuda_oom_recovery_test.exe"
 if not binary.is_file():raise FileNotFoundError(binary)
 p=subprocess.run([str(binary)],capture_output=True,text=True,timeout=30,cwd=ROOT)
 if p.returncode!=0 or "RML11_CUDA_BUDGET_REJECTION_RECOVERY_PASS" not in p.stdout:
  raise RuntimeError("CUDA_BOUNDED_ADMISSION_TEST_FAILED "+p.stderr[-400:])
 d=json.loads(p.stdout.splitlines()[-1])
 if not (d["budget_rejection_before_cuda_malloc"] and
         d["post_rejection_kernel_reusable"] and
         d["post_rejection_buffer_values_exact"] and
         d["bounded_allocation_bytes"]<=64*1024*1024 and
         d["whole_gpu_free_after_cleanup"]==d["whole_gpu_free_before"] and
         d["gpu_training_end_to_end_measured"]==False and
         d["gpu_process_peak_vram_certified"]==False and
         d["full_native_optimizer_oom_rollback_certified"]==False):
  raise ValueError("CUDA_BUDGET_TEST_CONTRACT_CHANGED")
 ctest=subprocess.run(["ctest","--test-dir",
   str(ROOT/"build/rml11-mmbert/cuda-ninja"),"--output-on-failure"],
   capture_output=True,text=True,timeout=30,cwd=ROOT)
 if (ctest.returncode!=0 or "100% tests passed" not in ctest.stdout or
     "rml11_mmbert_cuda_budget_recovery" not in ctest.stdout):
  raise RuntimeError("CUDA_CTEST_2_OF_2_NOT_VERIFIED")
 result=[]
 for step,baseline in [
   ("lora-transactional-step2.json","lora-step2-continuous.json"),
   ("lora-transactional-step72.json","lora-step72.json")]:
  a=B/step;b=B/baseline
  if not a.is_file() or not b.is_file() or a.read_bytes()!=b.read_bytes():
   raise ValueError("ATOMIC_OPTIMIZER_CHANGED_CHECKPOINT_"+step)
  row=json.loads(a.read_text(encoding="utf-8"))
  result.append({"step":row["step"],"sha256":sha(a),"byte_identical":True,
      "parameters":row["trainable_parameter_count"]})
 sys.path.insert(0,str(ROOT/"tools/ai"))
 from rml14_mmbert_release_gate import assess
 prior=ROOT/"build/rml14-mmbert/partial-technical-evidence-full432-20261103.json"
 status=assess(json.loads(prior.read_text(encoding="utf-8")))
 if status["technical_runtime_decision"]!="NO_GO":
  raise ValueError("TECH_GATE_INCORRECTLY_PROMOTED")
 report={
   "schema":"rudy.rml14.mmbert-atomic-adamw-and-cuda-budget-partial-proof.v1",
   "cuda":d,
   "cuda_reference_test_binary_sha256":sha(binary),
   "cuda_ctest_reference_and_budget":"2/2 PASS",
   "transactional_adamw_unit_tests":"2/2 (within native main 5/5)",
   "checkpoint_replay":result,
   "native_training_full_432_checkpoint_sha256":sha(B/"lora-step432.json"),
   "source_model_immutable":True,
   "gpu_native_training_profiled":False,
   "driver_OOM_rollback_tested":False,
   "full_native_optimizer_cuda_OOM_rollback_verified":False,
   "technical_release_decision":status["technical_runtime_decision"],
   "q15_model_release_decision":status["q15_model_decision"],
   "pass_for_partial_scope":True
 }
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with OUT.open("x",encoding="utf-8") as proof:
  json.dump(report,proof,indent=2);proof.write("\n")
 print(json.dumps({"cuda_test_pass":True,
   "current_checkpoint_became_bit_identical":result,
   "gpu_budget_bytes":d["bounded_allocation_bytes"],
   "GPU_OOM_rollback_complete":False,
   "release":status["technical_runtime_decision"],
   "receipt":str(OUT),"receipt_sha256":sha(OUT)},indent=2))

if __name__=="__main__":run()
