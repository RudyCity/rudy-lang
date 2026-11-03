#!/usr/bin/env python3
"""Official BF16 offline-only full-vocab export, never used for Rudy inference.
Recorded BF16 head-output and auxiliary FP32 dot with BF16 checkpoint weights.
The latter is NOT an FP32 original checkpoint, only head-rounding diagnostic.
"""
from __future__ import annotations
import argparse,hashlib,json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MODEL=ROOT/"build/lfm3_r8e8_official"
ORACLE=ROOT/"docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json"
BF16_SHA="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
TOKENIZER_SHA="7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"
JINJA_SHA="f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
CASES=("id_refund","id_cancel","en_shipping","en_payment","id_stock","en_stock")

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=ROOT/"build/e33f_full_vocab_evidence/official")
    p.add_argument("--cases",nargs="+",default=list(CASES))
    args=p.parse_args()
    output=args.output_dir.resolve()
    if not output.is_relative_to((ROOT/"build").resolve()):p.error("research vectors restricted to build/")
    if sha(MODEL/"model.safetensors")!=BF16_SHA or sha(MODEL/"tokenizer.json")!=TOKENIZER_SHA or sha(MODEL/"chat_template.jinja")!=JINJA_SHA:
        p.error("official model/tokenizer/template hash changed")
    oracle=json.loads(ORACLE.read_text("utf-8"))
    if oracle["official_bf16_sha256_reverified"]!=BF16_SHA:p.error("stale oracle BF16 identity")
    cases={c["id"]:c for c in oracle["cases"]}
    if len(set(args.cases))!=len(args.cases) or any(cid not in CASES or cid not in cases for cid in args.cases):
        p.error("invalid/unpinned case")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    from transformers import AutoModelForCausalLM,__version__
    if __version__!="5.22.1":p.error("requires Transformers 5.22.1")
    if not torch.cuda.is_available():p.error("CUDA unavailable")
    free,total=torch.cuda.mem_get_info(0)
    if free < int(4.5*2**30):p.error(f"insufficient free CUDA VRAM: {free}")
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),trust_remote_code=True,
        local_files_only=True,dtype=torch.bfloat16,device_map="cuda:0",attn_implementation="eager")
    model.eval()
    head=model.get_output_embeddings()
    if head is None or tuple(head.weight.shape)!=(128000,2048):raise RuntimeError("unexpected official head")
    captured=[]
    hook=head.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0][:,-1].detach()))
    entries=[]
    try:
        with torch.inference_mode():
            for cid in args.cases:
                case=cases[cid]; ids=case["official_prompt_token_ids"]
                inp=torch.tensor([ids],dtype=torch.long,device="cuda:0")
                captured.clear()
                out=model(input_ids=inp,logits_to_keep=1,use_cache=False)
                logits=out.logits[0,-1].float()
                if logits.numel()!=128000 or not torch.isfinite(logits).all() or len(captured)!=1:
                    raise RuntimeError("invalid logits/head-capture")
                hidden=captured[0][0].float()
                old_tf32=torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32=False
                try:
                    head_fp32=torch.nn.functional.linear(hidden,head.weight.float())
                finally:
                    torch.backends.cuda.matmul.allow_tf32=old_tf32
                if head_fp32.numel()!=128000 or not torch.isfinite(head_fp32).all():
                    raise RuntimeError("invalid auxiliary head FP32 logits")
                import numpy as np
                paths={}
                for kind,tensor in (("bf16",logits),("bf16_weight_fp32_head",head_fp32)):
                    dest=output/f"{cid}.{kind}.f32"
                    arr=tensor.detach().cpu().numpy().astype("<f4")
                    if arr.shape!=(128000,):raise RuntimeError("incorrect full-vocab size")
                    arr.tofile(dest)
                    paths[kind]={"path":str(dest.relative_to(ROOT)),"sha256":sha(dest)}
                score,idx=torch.topk(logits,5)
                item={"case_id":cid,"prompt_token_ids":ids,"prompt_sha256":hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
                    "bf16_top5":idx.tolist(),"bf16_top5_logits":score.tolist(),"saved_bf16_top5":case["official_top5_ids"],
                    "vectors":paths}
                entries.append(item)
                print("BF16_FULL_OK",cid,"top5",idx.tolist(),flush=True)
    finally:hook.remove()
    result={"schema":"rudy.e33f2.bf16-full-vocab.v1","status":"COMPLETE","checkpoint_sha256":BF16_SHA,
        "tokenizer_sha256":TOKENIZER_SHA,"jinja_sha256":JINJA_SHA,
        "weights_precision":"BF16","auxiliary_head":"F32 matmul of BF16 checkpoint head weights and BF16 activation (NOT original FP32 model)",
        "torch":torch.__version__,"transformers":__version__,"gpu":torch.cuda.get_device_name(0),
        "cases":entries}
    (output/"manifest.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n","utf-8")
    print("BF16_MANIFEST_OK",len(entries),flush=True)
if __name__=="__main__":main()
