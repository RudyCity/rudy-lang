#!/usr/bin/env python3
"""Read-only R8-E6 official LiquidAI source/weight parity preflight.

Never downloads model weights, executes remote code or modifies the HF cache.
This checks source availability and architecture metadata only; status PASS
means metadata compatibility, NOT verified official PyTorch output logits.
"""
from __future__ import annotations
import json
from pathlib import Path
import importlib.metadata
import gguf

GGUF=Path("G:/project/cika/build/lfm3_rudy/LFM3-1.7B-Q4_K_M.gguf")
HF=Path.home()/".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
OUT=Path("docs/audits/2026-11-02-rudy-r8e6-official-reference-preflight.json")
EXPECTED_LAYERS=["conv" if i == 0 or i % 2 == 1 else
                 ("sliding_attention" if i % 4 == 0 else "full_attention") for i in range(24)]

def main():
    cfg=json.loads((HF/"config.json").read_text(encoding="utf-8"))
    required={
        "num_hidden_layers":24,
        "hidden_size":2048,
        "intermediate_size":7680,
        "num_attention_heads":16,
        "num_key_value_heads":4,
        "head_dim":128,
        "vocab_size":128000,
        "conv_L_cache":7,
        "sliding_window":256,
        "max_position_embeddings":262144,
        "tie_word_embeddings":True,
        "use_sandwich_norm":True,
    }
    mismatch={key:{"required":value,"cached":cfg.get(key)}
              for key,value in required.items() if cfg.get(key)!=value}
    if cfg.get("layer_types")!=EXPECTED_LAYERS:
        mismatch["layer_types"]="24-layer Conv/GQA SWA/Global schedule mismatches"
    reader=gguf.GGUFReader(str(GGUF))
    keys={
        "lfm3.block_count":24,
        "lfm3.embedding_length":2048,
        "lfm3.feed_forward_length":7680,
        "lfm3.attention.head_count":16,

        "lfm3.context_length":262144,
    }
    gguf_mismatches={}
    for key,expected in keys.items():
        f=reader.get_field(key)
        observed=f.contents() if f else None
        if observed != expected:
            gguf_mismatches[key]={"required":expected,"gguf":str(observed)}
    # GGUF encodes KV-head count as a 24-entry per-layer array,
    # with zero for the 13 ShortConv blocks. Do not misread it as scalar.
    kv_field=reader.get_field("lfm3.attention.head_count_kv")
    kv_observed=list(kv_field.contents()) if kv_field else None
    kv_expected=[0 if i==0 or i%2==1 else 4 for i in range(24)]
    if kv_observed!=kv_expected:
        gguf_mismatches["lfm3.attention.head_count_kv"]={
            "required":kv_expected,"gguf":kv_observed}
    weights=sorted(str(x.name) for x in HF.glob("*.safetensors"))
    weights+=sorted(str(x.name) for x in HF.glob("*.safetensors.index.json"))
    installed=importlib.metadata.version("transformers")
    target=cfg.get("transformers_version")
    result={
      "reference":"Cached upstream LiquidAI/LFM3-1.7B source snapshot and original read-only GGUF",
      "upstream_cache_snapshot":HF.name,
      "cached_source_files":{x:(HF/x).exists() for x in
         ("config.json","modeling_lfm3.py","configuration_lfm3.py","lfm3_conv.py","tokenizer.json","chat_template.jinja")},
      "cached_pytorch_weights":weights,
      "installed_transformers_version":installed,
      "config_transformers_version":target,
      "versions_exact_match":installed==target,
      "gguf_path":str(GGUF),"gguf_size":GGUF.stat().st_size,
      "architecture_matches":not bool(mismatch or gguf_mismatches),
      "config_mismatches":mismatch,"gguf_metadata_mismatches":gguf_mismatches,
      "official_pytorch_weighted_logits_ready":bool(weights) and installed==target and not mismatch and not gguf_mismatches,
      "release_note":"Official model source and tokenizer available, but official safetensors absent and transformers version mismatch. Cannot assert official PyTorch token/logit parity; independent GGUF+NumPy tests are separate evidence."
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("architecture matches:",result["architecture_matches"])
    print("official PyTorch weighted parity ready:",result["official_pytorch_weighted_logits_ready"])
    print("transformers versions:",installed,"vs",target)
    print("cached weights:",len(weights),"GGUF source tensors:",len(reader.tensors))
    if not result["architecture_matches"]:
        raise SystemExit("Architectural mismatch: abort model release")
if __name__=="__main__":
    main()
