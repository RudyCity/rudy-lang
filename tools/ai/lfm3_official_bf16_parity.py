#!/usr/bin/env python3
"""R8-E8: actual upstream LiquidAI BF16 Lfm3ForCausalLM parity trace.

Runs an *unmodified* downloaded 3,457,635,448-byte official safetensors
checkpoint in a dedicated Transformers 5.22.1 / torch 2.6 CUDA environment.
Obtains input IDs from the independent real upstream Jinja oracle. Compares
the produced greedy IDs/logit scores with native Q4_K_M trace if supplied.

Expected BF16 vs GGUF Q4 quantization difference: exact token agreement is
an observation to measure, not an assertion. Conditional logits are only
comparable while contexts match. No model weights are copied into Git.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

MODEL_DIR=Path("build/lfm3_r8e8_official")
SNAPSHOT=Path.home()/".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
ORACLE=Path("docs/audits/2026-11-02-rudy-r8e7-upstream-jinja-chat-oracle.json")
CUSTOMER_ORACLE=Path("docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json")
# Verified actual lfs.oid from HuggingFace /api/models/.../tree/main
SHA256="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
BYTES=3457635448
UPSTREAM_SOURCE_FILES=[
 "config.json","configuration_lfm3.py","lfm3_conv.py",
 "modeling_lfm3.py","generation_config.json",
 "tokenizer.json","tokenizer_config.json",
 "chat_template.jinja",
]

def prepare_snapshot():
    checkpoint=MODEL_DIR/"model.safetensors"
    if not checkpoint.is_file() or checkpoint.stat().st_size!=BYTES:
        raise RuntimeError("Verified official BF16 checkpoint absent; no weight download in this script")
    # Download helper checks SHA256 before moving the .partial into place.
    for name in UPSTREAM_SOURCE_FILES:
        src=SNAPSHOT/name
        if not src.is_file():
            raise RuntimeError(f"Missing locally cached source {name}")
        dest=MODEL_DIR/name
        if dest.exists():
            if hashlib.sha256(src.read_bytes()).digest()!=hashlib.sha256(dest.read_bytes()).digest():
                raise RuntimeError(f"Cached official source mismatches prepared file: {name}")
        else:
            shutil.copyfile(src,dest)
    return checkpoint

def main():
    import torch
    from transformers import AutoModelForCausalLM, __version__ as version
    ap=argparse.ArgumentParser()
    ap.add_argument("--tokens",type=int,choices=[1,8,32,128,256],default=8)
    ap.add_argument("--case",choices=["hi","math_id","utf8_system","system_halo","multiline","empty_system",
                    "id_shipping","id_refund","id_stock","id_checkout","id_cancel","id_payment",
                    "en_shipping","en_refund","en_stock","en_checkout","en_cancel","en_payment"],
                    default="hi")
    ap.add_argument("--layer-vectors-file",type=Path,default=None,
                    help="Binary 24x2048 little-endian F32 last prompt-token activations, build/ only")
    ap.add_argument("--layer-trace",action="store_true",
                    help="Capture last-prompt-token L2 after each official decoder layer")
    ap.add_argument("--stop-on-eos",action="store_true",
                    help="Stop after token 124900, inclusive; model's chat EOS")
    ap.add_argument("--native-trace",type=Path,default=None,
                    help="If supplied, a missing native trace is an error, never silently ignored")
    ap.add_argument("--output",type=Path,
        default=Path("docs/audits/2026-11-02-rudy-r8e8-official-bf16-vs-gguf-chat8.json"))
    opts=ap.parse_args()
    # Upstream cached modeling_lfm3.py imports a kernel fallback introduced
    # after 5.12.1. 5.22.1 + torch 2.6 CUDA is the isolated tested pairing.
    if version!="5.22.1":
        raise RuntimeError(f"Transformers 5.22.1 required, got {version}; use isolated venv")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    chk=prepare_snapshot()
    if not torch.cuda.is_available():
        raise RuntimeError("Dedicated comparison demands CUDA; cannot spill 3.46 GB BF16 into busy host RAM")
    gpu_free,gpu_total=torch.cuda.mem_get_info(0)
    if gpu_free<4.5*2**30:
        raise RuntimeError(f"Insufficient free GPU VRAM ({gpu_free/2**30:.2f}GiB)")
    customer_cases={"id_shipping","id_refund","id_stock","id_checkout","id_cancel","id_payment",
                    "en_shipping","en_refund","en_stock","en_checkout","en_cancel","en_payment"}
    if opts.case in customer_cases:
        customer=json.loads(CUSTOMER_ORACLE.read_text(encoding="utf-8"))
        if customer.get("official_bf16_sha256_reverified")!=SHA256:
            raise RuntimeError("Customer BF16 oracle checkpoint identity mismatch")
        source=next(x for x in customer["cases"] if x["id"]==opts.case)
        case={"name":opts.case,"user":source["user_prompt"],"thinking":False,
              "token_ids":source["official_prompt_token_ids"]}
    else:
        official=json.loads(ORACLE.read_text(encoding="utf-8"))
        case=next(x for x in official["cases"] if x["name"]==opts.case)
    prompt_ids=case["token_ids"]
    if not (0<len(prompt_ids)<=512) or (opts.case=="hi" and len(prompt_ids)!=12):
        raise ValueError("Official prompt changed; refuse to compare")
    torch.set_num_threads(4)
    began=time.monotonic()
    print("loading OFFICIAL BF16 24-layer LiquidAI checkpoint",chk,flush=True)
    model=AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),trust_remote_code=True,local_files_only=True,
        dtype=torch.bfloat16,device_map="cuda:0",attn_implementation="eager")
    model.eval()
    if opts.layer_vectors_file and not opts.layer_trace:
        raise ValueError("Full layer vectors require --layer-trace")
    if opts.layer_vectors_file and "build" not in opts.layer_vectors_file.parts:
        raise ValueError("Refuse writing full vectors outside build/")
    layer_l2=[None]*24
    layer_vectors=[None]*24
    hook_handles=[]
    if opts.layer_trace:
        def make_hook(index):
            def observe(module, args, output):
                hidden=output[0] if isinstance(output,(tuple,list)) else output
                if not hasattr(hidden,"shape") or hidden.ndim!=3 or hidden.shape[-1]!=2048:
                    raise RuntimeError(f"Unexpected official decoder output at layer {index}")
                last=hidden[0,-1].detach().float()
                layer_l2[index]=float(last.double().norm().item())
                if opts.layer_vectors_file is not None:
                    layer_vectors[index]=last.cpu().numpy().copy()
            return observe
        for i,layer in enumerate(model.model.layers):
            hook_handles.append(layer.register_forward_hook(make_hook(i)))
    print("loaded",type(model).__name__,"seconds",round(time.monotonic()-began,2),flush=True)
    ctx=torch.tensor([prompt_ids],dtype=torch.long,device="cuda:0")
    record=[]
    with torch.inference_mode():
        cache=None
        for step in range(opts.tokens):
            kwargs={"input_ids":ctx,"use_cache":True,"logits_to_keep":1}
            if cache is not None:kwargs["past_key_values"]=cache
            out=model(**kwargs)
            if opts.layer_trace and step==0:
                for handle in hook_handles:
                    handle.remove()
                hook_handles=[]
                if len(layer_l2)!=24 or any(v is None for v in layer_l2):
                    raise RuntimeError("Incomplete official decoder hook capture")
                print("BF16_PROMPT_LAST_TOKEN_LAYER_L2",layer_l2,flush=True)
                if opts.layer_vectors_file is not None:
                    import numpy as np
                    if any(x is None for x in layer_vectors):
                        raise RuntimeError("Missing BF16 layer vector")
                    stack=np.stack(layer_vectors).astype("<f4")
                    if stack.shape!=(24,2048) or not np.isfinite(stack).all():
                        raise RuntimeError("Invalid 24x2048 BF16 tensor")
                    opts.layer_vectors_file.parent.mkdir(parents=True,exist_ok=True)
                    stack.tofile(opts.layer_vectors_file)
                    print("BF16_LAYER_VECTOR_FILE",opts.layer_vectors_file,flush=True)
            logits=out.logits[0,-1].float()
            if logits.numel()!=128000 or not torch.isfinite(logits).all():
                raise RuntimeError("Invalid official vocabulary logits")
            score,token=logits.max(dim=-1)
            next_id=int(token.item())
            top_scores,top_ids=torch.topk(logits,min(5,logits.numel()))
            record.append({
                "step":step,"token_id":next_id,
                "best_logit":float(score.item()),
                "logit_0":float(logits[0].item()),
                "logit_1":float(logits[1].item()),
                "logit_EOS":float(logits[124900].item()),
                "top5_ids":[int(v) for v in top_ids.tolist()],
                "top5_logits":[float(v) for v in top_scores.tolist()],
                "candidate_logits":{
                    str(i):float(logits[i].item()) for i in (873,24359,124900)},
            })
            print(f"step={step} official_token_id={next_id} logit={float(score.item()):.7f}",flush=True)
            cache=out.past_key_values
            ctx=token.reshape(1,1)
            if opts.stop_on_eos and next_id==124900:
                print("STOP_EOS_AT_STEP",step+1,flush=True)
                break
    output={
        "reference":"ACTUAL pretrained LiquidAI/LFM3-1.7B BF16 safetensors via official source code",
        "checkpoint_sha256":SHA256,"checkpoint_bytes":BYTES,
        "transformers":version,"torch":torch.__version__,
        "gpu":torch.cuda.get_device_name(0),
        "case":opts.case,"prompt":case["user"],
        "thinking":case["thinking"],"prompt_token_ids":prompt_ids,
        "stop_on_eos":opts.stop_on_eos,
        "generations":record,
        "elapsed_seconds":time.monotonic()-began,
        "gpu_peak_allocated_mib":round(torch.cuda.max_memory_allocated(0)/1024**2,2),
        "official_last_prompt_layer_l2":layer_l2 if opts.layer_trace else None,
        "limitations":["BF16 vs GGUF Q4_K_M quantization may alter token ranking",
                       "Models compared only on same prefix until the first token mismatch",
                       "Single prompt is not complete production/generation certification"],
    }
    if opts.native_trace is not None:
        if not opts.native_trace.is_file():
            raise FileNotFoundError(f"Required native trace absent: {opts.native_trace}")
        nat=json.loads(opts.native_trace.read_text(encoding="utf-8"))
        if nat["prompt_token_ids"]!=prompt_ids:
            raise ValueError("Native prompt tokenizer does not exactly match official Jinja IDs")
        nids=nat["generated_token_ids"]
        nd=nat["greedy_best_logits"]
        common=0
        for i,item in enumerate(record):
            if i>=len(nids) or nids[i]!=item["token_id"]:break
            common+=1
        output["native_comparison"]={
            "native_source":str(opts.native_trace),
            "native_generated_token_ids":nids,
            "official_generated_token_ids":[x["token_id"] for x in record],
            "common_prefix_token_count":common,
            "full_id_match":len(nids)==len(record) and common==len(record),
            "logit_diff_same_context":[
                abs(float(nd[i])-float(record[i]["best_logit"])) for i in range(common)],
            "note":"Logits at divergence are not comparable after token contexts diverge; BF16 vs Q4 differences are expected.",
        }
        probe=nat.get("native_first_step_probe")
        if probe and record:
            official_first=record[0].get("candidate_logits",{})
            if all(k in probe and k in official_first for k in ("873","24359")):
                official_margin=float(official_first["24359"])-float(official_first["873"])
                native_margin=float(probe["24359"])-float(probe["873"])
                output["native_comparison"]["first_step_candidate_ranking"]={
                    "ids":[873,24359],
                    "official_logits":{k:official_first[k] for k in ("873","24359")},
                    "native_logits":{k:probe[k] for k in ("873","24359")},
                    "bf16_margin_24359_minus_873":official_margin,
                    "native_margin_24359_minus_873":native_margin,
                    "margin_shift":native_margin-official_margin,
                    "rank_flip":(official_margin*native_margin<0),
                    "interpretation":"Rank reversal is consistent with GGUF quantization, not proof of sole cause.",
                }
        print("COMMON_PREFIX",common,"of",len(record),flush=True)
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    opts.output.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print("TRACE_SAVED",opts.output,flush=True)

if __name__=="__main__":
    main()
