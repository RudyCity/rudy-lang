"""RML-05 432-case frozen TRAIN activation bank with shared RoPE by length.

Offline PyTorch does original Q15 v5 frozen encoder layers0..17 ONLY,
and emits layer17 activations, 3 frozen task-head reference logits, label
indices and byte-verified mmBERT token IDs into immutable local safetensors.

This is NOT PyTorch training; Rudy native trains only last four layers.
No DEV/TEST, no fabricated human gold. 36 shared RoPE length matrices
rather than ~5GiB of one-per-case duplicates.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file,load_file

from rudy_mmbert_checkpoint_contract import CHECKPOINT_SHA,checksum
from rml02_two_token_attention_oracle import rope_matrix

C=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
ROOT=Path(__file__).resolve().parents[2]

def write(token_manifest,common_source,outputs):
    token_manifest=Path(token_manifest)
    common_source=Path(common_source)
    outputs=Path(outputs)
    if outputs.exists():raise FileExistsError("RML05_COMPLETE_432_ACTIVATIONS_ALREADY_FROZEN")
    data=json.loads(token_manifest.read_text(encoding="utf-8"))
    if (data["schema"]!="rudy.rml05.frozen-real-q15-train-tokens.v1"
        or data["rows"]!=432 or data["family_count"]!=36
        or data["test_rows"] or data["dev_rows"] or data["human_gold_rows"]):
        raise ValueError("RML05_UNTRUSTED_TRAIN_CORPUS")
    parent=C/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
    if checksum(parent)!=CHECKPOINT_SHA:
        raise RuntimeError("RML05_ORIGINAL_CHECKPOINT_DRIFT")
    tokenizer_file=C/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer/tokenizer.json"
    if checksum(tokenizer_file)!=data["tokenizer_json_sha256"]:
        raise RuntimeError("RML05_ORIGINAL_TOKENIZER_DRIFT")
    oracle_pilot=load_file(str(common_source))
    common={k:v.contiguous() for k,v in oracle_pilot.items()
            if not k.startswith("case") and not k.endswith(".rope.matrix")}
    if not (all(f"layer{i}.base.qkv" in common and
                 f"layer{i}.base.wo" in common for i in range(18,22))
        and len(common)>15):
        raise RuntimeError("RML05_MISSING_LAST_FOUR_PRETRAINED_WEIGHTS")
    outputs.mkdir(parents=True,exist_ok=False)
    common_path=outputs/"base_4layer_weights.local.safetensors"
    data_path=outputs/"q15_432_frozen_17layer_activations.local.safetensors"
    rope_dir=outputs/"rope_by_seq_len"
    rope_dir.mkdir(parents=True,exist_ok=False)
    save_file(common,str(common_path))
    # Offline frozen prefill oracle; when available, use GPU to avoid
    # costly CPU run, but no gradient and never optimizer steps.
    sys.path.insert(0,str(C))
    from q15m_export_and_validate import load_candidate
    torch.set_num_threads(4)
    model,_,_=load_candidate()
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=model.to(device).eval()
    tokenizer_pad=0
    try:
        tok=__import__("transformers").AutoTokenizer.from_pretrained(
            str(C/"build/q15a-mmbert-headonly-reflex-guardian-v5/tokenizer"),
            local_files_only=True,use_fast=True)
        if tok.pad_token_id is not None:tokenizer_pad=tok.pad_token_id
    except Exception as e:
        raise RuntimeError("RML05_CANNOT_VALIDATE_LOCAL_TOKENIZER") from e
    received={}
    def callback(_module,_inputs,out):
        received["hidden"]=out[0].detach().float().cpu()
    hook=model.base.encoder.layers[17].register_forward_hook(callback)
    sample_tensors={}
    try:
        for start in range(0,432,8):
            subset=data["data"][start:start+8]
            size=max(x["length"] for x in subset)
            token_batch=torch.full((len(subset),size),tokenizer_pad,
                                   dtype=torch.long,device=device)
            mask=torch.zeros_like(token_batch)
            for j,row in enumerate(subset):
                if (row["split"]!="train" or row["human_gold"] or
                    row["index"]!=start+j or row["length"]!=len(row["input_ids"])
                    or row["length"]>50):
                    raise RuntimeError("RML05_FORBIDDEN_NONTRAIN_ROW")
                length=row["length"]
                token_batch[j,:length]=torch.tensor(row["input_ids"],
                                                     dtype=torch.long,device=device)
                mask[j,:length]=1
            with torch.inference_mode():
                model_out=model.base(token_batch,mask)
            hidden=received.pop("hidden",None)
            if hidden is None or hidden.shape[:2]!=(len(subset),size):
                raise RuntimeError("RML05_HOOK_STALE_OR_MISSING")
            for j,row in enumerate(subset):
                k=f"case{row['index']}."
                length=row["length"]
                sample_tensors[k+"input.layer17"]=hidden[j,:length].contiguous()
                sample_tensors[k+"pool"]=torch.full(
                    (1,length),1./length,dtype=torch.float32)
                sample_tensors[k+"label.verdict"]=torch.tensor(
                    [row["sunguard_indices"]["verdict"]],dtype=torch.float32)
                sample_tensors[k+"label.threat"]=torch.tensor(
                    [row["sunguard_indices"]["threat"]],dtype=torch.float32)
                sample_tensors[k+"label.severity"]=torch.tensor(
                    [row["sunguard_indices"]["severity"]],dtype=torch.float32)
                for key in ("verdict","threat","severity"):
                    sample_tensors[k+"reference."+key]=model_out[
                        "sunguard__"+key][j:j+1].detach().float().cpu().contiguous()
    finally:
        hook.remove()
    if len(sample_tensors)!=432*8:
        raise RuntimeError("RML05_EXPECTED_3456_CASE_TENSORS")
    save_file(sample_tensors,str(data_path))
    del model,sample_tensors,oracle_pilot
    if torch.cuda.is_available():torch.cuda.empty_cache()
    lengths=sorted(set(row["length"] for row in data["data"]))
    rope_hashes={}
    for length in lengths:
        path=rope_dir/f"rope_{length}.safetensors"
        save_file({"rope":rope_matrix(length,160000)},str(path))
        rope_hashes[str(length)]=checksum(path)
    if len(lengths)!=36:
        raise RuntimeError("RML05_UNEXPECTED_ROPE_UNIQUE_LENGTHS")
    report={
       "schema":"rudy.rml05.432-only-frozen-real-q15-encoder-lastfour-training.v1",
       "original_parent_sha256":CHECKPOINT_SHA,
       "token_manifest_sha256":checksum(token_manifest),
       "tokenizer_sha256":data["tokenizer_json_sha256"],
       "full_432_train_only":True,
       "total_train_rows":432,
       "semantic_families":36,
       "all_real_label_origins":"AI Silver, not independently human reviewed",
       "dev_test_rows":0,
       "frozen_original_0_to_17_extracted_with":"PyTorch offline oracle NO training",
       "offline_oracle_device":device,
       "native_rudy_only_trainable_layers":[18,19,20,21],
       "native_training_not_yet_completed":True,
       "activation_sha256":checksum(data_path),
       "shared_weight_sha256":checksum(common_path),
       "rope_unique_lengths":len(lengths),
       "rope_cache_sha256":rope_hashes,
       "rope_disk_bytes":sum((rope_dir/f"rope_{n}.safetensors").stat().st_size for n in lengths),
       "training_dataloader_format":"two frozen safetensors plus per-seq shared RoPE cache",
       "production_approved":False,
    }
    with (outputs/"all432_manifest.local.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items()
       if k in ("total_train_rows","semantic_families","offline_oracle_device",
                "rope_unique_lengths","rope_disk_bytes","activation_sha256",
                "shared_weight_sha256")},indent=2))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--tokens",required=True)
    a.add_argument("--common",required=True)
    a.add_argument("--out",required=True)
    v=a.parse_args()
    write(v.tokens,v.common,v.out)
