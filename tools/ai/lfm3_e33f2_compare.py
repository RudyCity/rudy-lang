#!/usr/bin/env python3
"""E33-F2 full-vocab evidence comparator; strictly observational, no gate rewrite."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/e33f_full_vocab_evidence"
N=128000
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()
def checked(path,expected_sha):
    path=ROOT/path
    if not path.is_file() or path.stat().st_size!=N*4:raise ValueError(f"invalid 128k logits file {path}")
    if sha(path)!=expected_sha:raise ValueError(f"SHA mismatch {path}")
    a=np.fromfile(path,dtype="<f4")
    if a.shape!=(N,) or not np.isfinite(a).all():raise ValueError("non-finite/incomplete logits")
    return a.astype(np.float64)
def reported_top1_and_exact_ties(ref,reported_top5):
    if ref.shape!=(N,) or not isinstance(reported_top5,list) or len(reported_top5)!=5:
        raise ValueError("invalid BF16 reference top5")
    tie_ids=np.flatnonzero(ref==np.max(ref)).tolist()
    official_id=int(reported_top5[0])
    if official_id not in tie_ids:
        raise ValueError("official Torch top1 not among BF16 maximum logits")
    return official_id,tie_ids
def softmax(a):
    x=a-np.max(a);p=np.exp(x);return p/p.sum()
def metrics(ref,candidate):
    if ref.shape!=(N,) or candidate.shape!=(N,):raise ValueError("invalid vocabulary")
    diff=candidate-ref
    p=softmax(ref);q=softmax(candidate)
    # finite, stable logsumexp from original logits, not clipped top-k.
    lr=ref-np.max(ref)-np.log(np.sum(np.exp(ref-np.max(ref))))
    lq=candidate-np.max(candidate)-np.log(np.sum(np.exp(candidate-np.max(candidate))))
    v={
        "top1_ref":int(np.argmax(ref)),"top1_candidate":int(np.argmax(candidate)),
        "top1_match":bool(np.argmax(ref)==np.argmax(candidate)),
        "top5_overlap":int(len(set(np.argsort(ref)[-5:]) & set(np.argsort(candidate)[-5:]))),
        "kl_ref_candidate_nats":float(np.sum(p*(lr-lq))),
        "tv_distance":float(0.5*np.abs(p-q).sum()),
        "max_abs_logit_error":float(np.max(np.abs(diff))),
        "mean_abs_logit_error":float(np.mean(np.abs(diff))),
        "max_scaled_logit_error":float(np.max(np.abs(diff)/(1+np.abs(ref)))),
        "ref_top2_margin":float(np.sort(ref)[-1]-np.sort(ref)[-2]),
        "candidate_top2_margin":float(np.sort(candidate)[-1]-np.sort(candidate)[-2]),
    }
    if v["kl_ref_candidate_nats"]< -1e-8 or not 0<=v["tv_distance"]<=1.000001:
        raise ValueError("invalid distribution metrics")
    return v

def run(base=BASE):
    org=json.loads((base/"official/manifest.json").read_text("utf-8"))
    q6=json.loads((base/"Q6_K/manifest.json").read_text("utf-8"))
    q8=json.loads((base/"Q8_0/manifest.json").read_text("utf-8"))
    for doc,variant in ((q6,"Q6_K"),(q8,"Q8_0")):
        if doc["status"]!="COMPLETE" or doc["quant"]!=variant or doc["observed"]!=doc["expected"]:
            raise ValueError(f"incomplete {variant} native manifest")
    if org["status"]!="COMPLETE" or len(org["cases"])!=6:
        raise ValueError("incomplete official full-vocabulary manifest")
    official={x["case_id"]:x for x in org["cases"]}
    quant={q:{x["case_id"]:x for x in data["cases"]} for q,data in (("Q6_K",q6),("Q8_0",q8))}
    if set(official)!=set(quant["Q6_K"]) or set(official)!=set(quant["Q8_0"]):
        raise ValueError("case populations do not match")
    out=[]
    for cid in sorted(official):
        r=official[cid]
        ref=checked(r["vectors"]["bf16"]["path"],r["vectors"]["bf16"]["sha256"])
        head=checked(r["vectors"]["bf16_weight_fp32_head"]["path"],r["vectors"]["bf16_weight_fp32_head"]["sha256"])
        canonical,ties=reported_top1_and_exact_ties(ref,r["bf16_top5"])
        if r["bf16_top5"]!=r["saved_bf16_top5"]:
            raise ValueError(f"BF16 reference tie/topk identity mismatch {cid}")
        row={"case_id":cid,"official_bf16_reported_top1":canonical,
             "official_bf16_max_tied_ids":ties,
             "bf16_recorded_top1_tie_count":len(ties),
             "official_bf16_head_rounding_vs_f32_with_bf16_weights":metrics(head,ref),
             "native":{}}
        for k in ("Q6_K","Q8_0"):
            n=quant[k][cid]
            if n["prompt_token_ids"]!=r["prompt_token_ids"]:
                raise ValueError(f"prompt mismatch {cid} {k}")
            cand=checked(n["native_file"],n["sha256"])
            stat=metrics(ref,cand)
            if stat["top1_candidate"]!=n["top1"]:
                raise ValueError(f"native top1 summary mismatch {cid} {k}")
            stat["top1_match_official_torch_topk"]=bool(n["top1"]==canonical)
            stat["top1_matches_any_exact_bf16_max_tie"]=bool(n["top1"] in ties)
            row["native"][k]=stat
        out.append(row)
    return {"schema":"rudy.e33f2.full-vocab-comparison.v2","status":"DESCRIPTIVE_DIAGNOSTIC",
        "original_gate":"E33-F Q6=FAIL 9/12 Q8=FAIL 9/12 minimum=10/12; unchanged",
        "cases":out,
        "aggregate":{k:{
             "top1_official_torch_topk":sum(x["native"][k]["top1_match_official_torch_topk"] for x in out),
             "top1_numeric_numpy_argmax":sum(x["native"][k]["top1_match"] for x in out),
             "top1_any_exact_bf16_max_tie":sum(x["native"][k]["top1_matches_any_exact_bf16_max_tie"] for x in out),
             "mean_kl_nats":float(np.mean([x["native"][k]["kl_ref_candidate_nats"] for x in out])),
             "mean_tv":float(np.mean([x["native"][k]["tv_distance"] for x in out])),
             "mean_max_abs_logit_error":float(np.mean([x["native"][k]["max_abs_logit_error"] for x in out]))}
             for k in ("Q6_K","Q8_0")},
        "limitations":[
             "Only six selected synthetic cases; no preregistered promotion threshold or independent holdout.",
             "Official model is BF16; auxiliary FP32 head uses BF16 weights and BF16 activations, not an FP32 pretrained checkpoint.",
             "Entire vocabulary compared at the first prompt step; long teacher-forced sequences and task-level quality are separate.",
             "Native full-logit C binary is a research-only runner and not evidence of a production change."]}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=BASE)
    ap.add_argument("--output",type=Path,default=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f2-full-vocab-comparison.json")
    a=ap.parse_args()
    d=run(a.base)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n","utf-8")
    print("F2_FULL_VOCAB",d["status"],d["aggregate"],flush=True)
if __name__=="__main__":main()
