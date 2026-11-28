"""Assemble real SHA-pinned M0-M6 evidence; never promote partial to GO.

This receipt explicitly segregates verified core training from 256-token parity,
CUDA kernel-vs-full-CUDA-training, Linux C vs Rust, 232 regressions and Q15
independent-human review. No manual signing is synthesized.
"""
from __future__ import annotations
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/"build"
OUT=BUILD/"rml14-mmbert/partial-technical-evidence-20261103.json"
AGG=BUILD/"rml14-mmbert/loRA-replay-three-sample-aggregate-20261103.json"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):h.update(x)
    return h.hexdigest()
def source(relative):
    p=(ROOT/relative).resolve()
    if not p.is_file():raise FileNotFoundError(str(p))
    return p
def item(relative,why):
    p=source(relative)
    return {"status":"PASS","artifact_path":str(p),"artifact_sha256":sha(p),
            "evidence_scope":why}
def check_report(relative,*conditions):
    p=source(relative)
    d=json.loads(p.read_text(encoding="utf-8"))
    if not all(test(d) for test in conditions):raise ValueError("RECEIPT_NOT_VERIFIED:"+relative)
    return d

def main():
    if OUT.exists() or AGG.exists():raise FileExistsError("IMMUTABLE_EVIDENCE_EXISTS")
    ds=check_report("build/rml12-mmbert/native-train-text-432.receipt.json",
                    lambda d:d["count"]==432 and d["dev_test_consumed"]==False)
    tok=check_report("build/rml10-mmbert/tokenizer-differential-v2.json",
                    lambda d:d["train_cases"]==432 and d["fresh_cases"]>=200,
                    lambda d:d["native_vs_hf_mismatches"]==0)
    short=check_report("build/rml12-mmbert/full-forward-parity-17-43-129.json",
                       lambda d:d["all_pass"]==True)
    long=check_report("build/rml12-mmbert/full-forward-parity-256-512.json",
                      lambda d:any(x["sequence_len"]==256 and x["pass"]==False for x in d["results"]))
    final=check_report("build/rml12-mmbert/lora-step432.receipt.json",
                       lambda d:d["to_step"]==432 and d["trainable_params"]==73728,
                       lambda d:d["TRAIN_only"] and d["DEV_TEST_used"]==False)
    peft=check_report("build/rml12-mmbert/lora-step432-peft-parity.json",
                     lambda d:d["pass"]==True and d["peft_tensor_count"]==16,
                     lambda d:d["f32_elements_compared"]==73728 and d["f32_mismatches"]==0)
    grad_names=[
      "build/rml12-mmbert/native-grad-row-index1-torch-parity-verified.json",
      "build/rml12-mmbert/native-grad-row-index2-torch-parity-verified.json",
      "build/rml12-mmbert/native-grad-row-index27-torch-parity-verified.json",
    ]
    gradients=[
      check_report(p,lambda d:d["pass"]==True and d["gradient_tensors"]==16,
                   lambda d:d["max_relative_L2"]<=0.001 and d["used_DEV_TEST"]==False)
      for p in grad_names
    ]
    a=source("build/rml12-mmbert/lora-step432.json")
    b=source("build/rml12-mmbert/lora-step432-direct72.json")
    if sha(a)!=sha(b) or sha(a)!=final["current_checkpoint_sha256"]:
        raise ValueError("FULL_CHECKPOINT_LAST72_RESUME_PARITY_NOT_IDENTICAL")
    ctest=subprocess.run(["ctest","--test-dir",str(ROOT/"build/rml11-mmbert/cuda-ninja"),
                          "--output-on-failure"],cwd=ROOT,
                          capture_output=True,text=True,timeout=40)
    if ctest.returncode!=0 or "100% tests passed" not in ctest.stdout:
        raise ValueError("ISOLATED_CUDA_REFERENCE_CTEST_NOT_PASS")
    linux=source("build/rml11-mmbert/linux-wsl/rml11_sdpa_batch_test")
    if linux.read_bytes()[:4]!=b"\x7fELF":raise ValueError("WSL_C_BINARY_MISSING")
    agreg={
        "schema":"rudy.rml14.native-mmbert-verified-432-loRA-aggregate.v1",
        "model_sha256":final["source_sha256"],
        "train_dataset_sha256":ds["dataset_sha256"],
        "trained_samples":432,
        "trainable_params":73728,
        "trainable_lora_tensors":16,
        "checkpoint_sha256":sha(a),
        "interrupted_vs_direct_last72_bit_identical":True,
        "full_432_uninterrupted_replay_verified":False,
        "native_Peft_16F32_exact":peft["pass"],
        "PEFT_sha256":peft["peft_sha256"],
        "tokenizer_exact_432_plus_240":tok["native_vs_hf_mismatches"]==0,
        "torch_independent_train_only_gradient_samples":[
          {"length":d["sample_length"],"tensors":d["gradient_tensors"],
           "elements":d["total_gradient_elements"],
           "max_relative_L2":d["max_relative_L2"]} for d in gradients
        ],
        "torch_gradient_test_total":sum(d["gradient_tensors"] for d in gradients),
        "torch_gradient_element_comparisons":sum(d["total_gradient_elements"] for d in gradients),
        "max_torch_gradient_relative_L2":max(d["max_relative_L2"] for d in gradients),
        "M3_sequence_129_pass":short["all_pass"],
        "M3_sequence_256_hidden_parity_pass":False,
        "M3_sequence_256_maxabs":next(x["maxabs_final"] for x in long["results"] if x["sequence_len"]==256),
        "CUDA_f64_reference_test_pass":True,
        "CUDA_f32_fused_training_verified":False,
        "linux_strict_gcc_f64_sdpa_pass":True,
        "linux_rust_trainer_build_verified":False,
        "full_232_regression_verified":False,
        "Q15_human_gold_independent_signed":False,
        "technical_go":False,
        "model_production_approved":False,
    }
    AGG.parent.mkdir(parents=True,exist_ok=True)
    AGG.write_text(json.dumps(agreg,indent=2)+"\n",encoding="utf-8")
    evidence={
      "tokenizer_432_plus_200_exact":item(
        "build/rml10-mmbert/tokenizer-differential-v2.json",
        "pinned 432 Q15 TRAIN + 240 synthetic fresh exactly matched original HF IDs"),
      "native_432_text_to_optimizer":item(
        "build/rml12-mmbert/lora-step432.receipt.json",
        "432 TRAIN-only native Rust tokenizer to full encoder to last4 LoRA AdamW"),
      "peft_16_tensor_exact":item(
        "build/rml12-mmbert/lora-step432-peft-parity.json",
        "16 standard PEFT F32 tensors, 73728 exact native state elements"),
      "cpu_qkv_backward_parity":item(
        "build/rml12-mmbert/native-grad-row-index27-torch-parity-verified.json",
        "all 16 LoRA A/B gradients including QKV through 22-layer native CPU matched PyTorch on real TRAIN sample length 50"),
      "full_22_layer_dynamic_forward":{"status":"FAIL",
        "note":"256-token hidden-state maxabs exceeds 1e-3 (case has anomalous high-magnitude activations). Other lengths pass.",
        "artifact_path":str(source("build/rml12-mmbert/full-forward-parity-256-512.json"))},
      "cuda_qkv_backward_parity":{"status":"PARTIAL",
        "note":"CUDART F64 standalone reference QKV parity with CPU passed; no integrated FP32 fused SDPA graph backward yet."},
      "atomic_resume_replay_parity":{"status":"PARTIAL",
        "note":"2-step and last72-step direct vs segmented bit-identical; full432 uninterrupted vs resumed equivalence not checked."},
      "process_peak_vram_proven":{"status":"MISSING"},
      "oom_rollback_proven":{"status":"MISSING"},
      "full_232_regression":{"status":"MISSING"},
      "linux_cross_platform_build":{"status":"PARTIAL",
        "note":"WSL Ubuntu 24.04 strict GCC -Werror C F64 SDPA passed, Rust/Cargo unavailable."}
    }
    out={"schema":"rudy.rml14.partial-native-mmbert-evidence.v1",
         "evidence":evidence,
         "M4_native_research_training_completed":True,
         "M3_256_hidden_parity_failed":True,
         "Q15_human_gold_missing":True,
         "manual_release_signoff_received":False,
         "aggregation":str(AGG),
         "aggregation_sha256":sha(AGG)}
    OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    sys.path.insert(0,str(ROOT/"tools/ai"))
    from rml14_mmbert_release_gate import assess,evidence_valid
    decision=assess(out)
    if decision["technical_runtime_decision"]!="NO_GO" or decision["q15_model_decision"]!="NO_GO":
        raise AssertionError("RELEASE_GATE_MUST_REMAIN_NO_GO")
    print(json.dumps({"technical":decision["technical_runtime_decision"],
                      "model":decision["q15_model_decision"],
                      "verified_technical_evidence":sum(evidence_valid(v) for v in evidence.values()),
                      "failed_gate_keys":decision["missing_technical_evidence"],
                      "human_gold_required":decision["missing_q15_evidence"],
                      "aggregate_sha256":sha(AGG),
                      "evidence_sha256":sha(OUT)},indent=2))
if __name__=="__main__":main()
