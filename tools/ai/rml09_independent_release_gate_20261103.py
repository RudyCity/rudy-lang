"""RML09 independent evidence-based native mmBERT training release ledger.

Read-only, fail-closed inspection of the 432-step Rudy training checkpoint,
first-shard replay, actual PEFT interoperability, isolated CUDA kernel
benchmarks, and independent human-gold evidence. Deliberately distinguishes
- 432 Q15 TRAIN examples completed in native Rudy last-four layers
- pretrained layer0..17 activations/tokenizer extracted in Python offline
- full native tokenizer/22-layer backward and fused SDPA NOT certified
- test gold packet empty (human identity/licensing not attested)
- only audited CUDA softmax, not GPU-wide kernel residency or 8GB peak

Never invent earlier segment-00 receipt or promote AI Silver as human gold.
No filesystem mutation except an optional immutable local JSON receipt.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

from rudy_mmbert_checkpoint_contract import checksum,CHECKPOINT_SHA
from rml05_audit_full432_native import audit

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/rudy_mmbert_lora"
SHARD=BASE/"rml05_full432_native_segments"
ORIGINAL=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd/build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors")
PEFT=BASE/"rml05_full432_final_peft_20261103/rml03_peft_oracle.local.json"
CUDA=BASE/"rml07_fullshard11_cuda_softmax_20261103.local.json"
GOLD=BASE/"rml08_external_human_gold_packet.local"
REPLAY={
    "state":SHARD/"shard_00_replay_20261103_state_f64.local.safetensors",
    "state_original":SHARD/"shard_00_state_f64.local.safetensors",
    "adapter":SHARD/"shard_00_replay_20261103_adapter_f32.local.safetensors",
    "adapter_original":SHARD/"shard_00_adapter_f32.local.safetensors",
}

def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def calculate(*,audit_override=None,peft_override=None,cuda_override=None,gold_dir=None):
    if checksum(ORIGINAL)!=CHECKPOINT_SHA:
        raise RuntimeError("RML09_PARENT_CHECKPOINT_MISMATCH")
    state = audit_override if audit_override is not None else audit(require_complete=True)
    peft = peft_override if peft_override is not None else _json(PEFT)
    cuda = cuda_override if cuda_override is not None else _json(CUDA)
    gold = Path(gold_dir) if gold_dir is not None else GOLD
    replay_hashes={}
    for purpose,original in (("state","state_original"),("adapter","adapter_original")):
        candidate=REPLAY[purpose]
        source=REPLAY[original]
        if not candidate.is_file() or not source.is_file():
            raise RuntimeError("RML09_FIRST_SEGMENT_REPLAY_MISSING:"+purpose)
        replay_hashes[purpose]=checksum(candidate)
        if replay_hashes[purpose]!=checksum(source):
            raise RuntimeError("RML09_FIRST_SEGMENT_REPLAY_DIVERGENCE:"+purpose)
    full432=(
        state.get("train_only_rows")==432
        and state.get("dev_test_rows")==0
        and state.get("human_gold_rows")==0
        and state.get("segments_total")==12
        and state.get("segments_with_verified_state_and_peft")==12
        and state.get("verified_optimizer_steps_contiguous")==432
        and state.get("full432_state_evidence_complete") is True
        and state.get("all_sealed_shard_scripts_valid") is True
        and state.get("production_approved") is False
    )
    if not full432:raise RuntimeError("RML09_FULL432_NOT_INDEPENDENTLY_VERIFIED")
    receipt0=(SHARD/"shard_00_receipt.local.json").exists()
    if receipt0 and state.get("segments_with_valid_receipt")!=12:
        raise RuntimeError("RML09_RECEIPT_COUNT_MISMATCH")
    if not receipt0 and state.get("segments_with_valid_receipt")!=11:
        raise RuntimeError("RML09_RECEIPT_MISSING_NOT_DISCLOSED")
    final_adapter=SHARD/"shard_11_adapter_f32.local.safetensors"
    final_sha=checksum(final_adapter)
    peft_valid=(
       final_sha==state.get("final_adapter_sha256")
       and final_sha==peft.get("native_adapter_sha256")
       and final_sha==peft.get("peft_adapter_sha256")
       and peft.get("peft_loaded_all_tensors_exactly") is True
       and peft.get("peft_forward_all_8_target_modules_effective") is True
       and peft.get("trainable_encoder_lora_parameters")==73728
       and peft.get("production_approved") is False
    )
    if not peft_valid:raise RuntimeError("RML09_PEPT_ROUNDTRIP_NOT_AUTHENTIC")
    cuda_valid=(
       cuda.get("source_optimizer_step")==396
       and cuda.get("final_optimizer_step")==432
       and cuda.get("real_train_examples")==36
       and cuda.get("train_only") is True
       and cuda.get("all_four_layer_cuda_softmax_is_cuda_assertions_passed") is True
       and cuda.get("cuda_adapter_byte_exact") is True
       and cuda.get("cuda_final_adapter_sha256")==final_sha
       and cuda.get("native_cuda_allocator_highest_sampled_bytes",0)<8192*1024*1024
       and cuda.get("not_a_gpu_kernel_timeline") is True
       and cuda.get("process_specific_nvidia_smi_max_sample_mib") is None
    )
    if not cuda_valid:raise RuntimeError("RML09_CUDA_CONTRACT_UNVERIFIED")
    # Structural reviewer/public-key checks are in RML08's separate gate;
    # unknown/nonempty packets are NEVER auto-approved.
    case_path=gold/"cases.jsonl"
    reviews_path=gold/"signed_reviews.jsonl"
    trust_path=gold/"trusted_public_reviewers.json"
    sizes={
      "cases":case_path.stat().st_size if case_path.is_file() else None,
      "reviews":reviews_path.stat().st_size if reviews_path.is_file() else None,
      "trust":trust_path.stat().st_size if trust_path.is_file() else None,
    }
    real_external_gold_present=bool(
        sizes["cases"] and sizes["reviews"] and sizes["trust"])
    # No cryptographic structure can prove real identity or licensing;
    # even a nonempty packet must go through independent approval.
    gates={
      "native_432_train_last_four_layers":True,
      "tokenizer_source_contract_and_offline_token_ids":True,
      "full_native_tokenizer":False,
      "native_end_to_end_layer0_to21_autograd":False,
      "native_full_22_layer_model_training":False,
      "native_fused_sdpa_backward_integrated":False,
      "native_cuda_softmax_f64_numeric_tested":True,
      "isolated_last36_cuda_attention_parity":True,
      "full_cuda_kernel_residency_timeline":False,
      "process_attributed_peak_vram_under_8gb":False,
      "actual_human_gold_provenance_verified":False,
      "new_independent_human_gold_test_results":False,
      "clean_build_full_rudy_regression":False,
      "all_original_segment_receipts":receipt0,
    }
    blockers=[name for name,passed in gates.items() if not passed]
    if not blockers:raise RuntimeError("RML09_NEVER_AUTOPROMOTE")
    return {
        "schema":"rudy.rml09.independent-q15-native-training-evidence-gate.v1",
        "model_sha256":CHECKPOINT_SHA,
        "source_of_truth":"local original checkpoints and independently verified training artifacts",
        "training_samples":432,
        "training_shards":12,
        "optimizer_steps":432,
        "first_shard_original_receipt_present":receipt0,
        "first_shard_replay_separate_attestation_verified":True,
        "first_shard_replay_hashes":replay_hashes,
        "final_adapter_sha256":final_sha,
        "peft_exact_interoperability":True,
        "cuda_last36_original_adapter_byte_exact":True,
        "cuda_last36_sampled_native_allocator_bytes":
              cuda["native_cuda_allocator_highest_sampled_bytes"],
        "cuda_process_vram_peak_known":False,
        "gold_packet_bytes":sizes,
        "gold_packet_nonempty_unverified":real_external_gold_present,
        "gates":gates,
        "blockers":blockers,
        "model_quality_test_accuracy":None,
        "independent_human_review_count_verified":0,
        "complete_native_mmbert_implementation":False,
        "production_approved":False,
        "release_decision":"NO_GO",
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    path=Path(args.out)
    if path.exists():raise FileExistsError("RML09_LEDGER_ALREADY_EXISTS")
    report=calculate()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
