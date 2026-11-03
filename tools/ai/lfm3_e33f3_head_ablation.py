#!/usr/bin/env python3
"""E33-F3: native-C BF16 tied-head precision ablation on frozen native states.

This is an offline DEVELOPMENT experiment, not a production replacement,
not preregistered on an independent holdout, not a release-promotion test.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from lfm3_e33f2_compare import checked,metrics
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"build/e33f3_head_evidence"
OFFICIAL=ROOT/"build/e33f_full_vocab_evidence/official/manifest.json"

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def run(out_dir=BASE):
 head_doc=json.loads((out_dir/"head_manifest.json").read_text("utf-8"))
 head=ROOT/head_doc["file"]
 if not head.is_file() or sha(head)!=head_doc["file_sha256"] or head.stat().st_size!=128000*2048*2:
  raise ValueError("BF16 tied head missing/hash differs")
 official={r["case_id"]:r for r in json.loads(OFFICIAL.read_text("utf-8"))["cases"]}
 exe=ROOT/"build/e33f3_head_precision/Release/rudy_e33f3_head_precision.exe"
 if not exe.is_file():raise ValueError("missing native BF16 head C binary")
 exe_sha=sha(exe)
 results=[]
 for quant in ("Q6_K","Q8_0"):
  m=json.loads((out_dir/quant/"manifest.json").read_text("utf-8"))
  if m["status"]!="COMPLETE" or not m.get("dump_norm") or len(m["cases"])!=6:
   raise ValueError(f"native norm manifest incomplete {quant}")
  if set(c["case_id"] for c in m["cases"])!=set(official):
   raise ValueError("incorrect case population")
  for row in m["cases"]:
   cid=row["case_id"];ref=official[cid]
   if row["prompt_token_ids"]!=ref["prompt_token_ids"]:raise ValueError("prompt parity failed")
   norm=ROOT/row["norm_file"]
   if norm.stat().st_size!=2048*4 or sha(norm)!=row["norm_sha256"]:
    raise ValueError("norm mismatch")
   destination=out_dir/quant/(cid+".bf16_head.f32")
   started=time.monotonic()
   p=subprocess.run([str(exe),str(head),str(norm),str(destination)],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                    timeout=420,cwd=ROOT)
   wall=time.monotonic()-started
   if p.returncode!=0 or "HEAD_ABLATION_PASS" not in p.stdout:
    raise RuntimeError(f"native C high precision head failed {quant}/{cid}: {p.stdout[:700]}")
   original=checked(row["native_file"],row["sha256"])
   hybrid=checked(str(destination.relative_to(ROOT)),sha(destination))
   teacher=checked(ref["vectors"]["bf16"]["path"],ref["vectors"]["bf16"]["sha256"])
   base=metrics(teacher,original);new=metrics(teacher,hybrid)
   canonical=int(ref["bf16_top5"][0])
   if base["top1_candidate"]!=row["top1"]:raise ValueError("baseline native token mismatch")
   item={"case_id":cid,"quant":quant,"bf16_torch_top1":canonical,
         "original_top1":base["top1_candidate"],"bf16_tied_head_top1":new["top1_candidate"],
         "original_matches_bf16_torch_top1":base["top1_candidate"]==canonical,
         "hybrid_matches_bf16_torch_top1":new["top1_candidate"]==canonical,
         "baseline_kl_nats":base["kl_ref_candidate_nats"],
         "hybrid_kl_nats":new["kl_ref_candidate_nats"],
         "baseline_tv":base["tv_distance"],"hybrid_tv":new["tv_distance"],
         "hybrid_max_abs_logit_error":new["max_abs_logit_error"],
         "delta_kl_nats":new["kl_ref_candidate_nats"]-base["kl_ref_candidate_nats"],
         "delta_tv":new["tv_distance"]-base["tv_distance"],
         "hybrid_sha256":sha(destination),
         "norm_sha256":row["norm_sha256"],"c_head_elapsed_wall_seconds":round(wall,3)}
   print("F3_HEAD",quant,cid,"match",item["original_matches_bf16_torch_top1"],
         "=>",item["hybrid_matches_bf16_torch_top1"],
         "KL",round(item["baseline_kl_nats"],6),"=>",round(item["hybrid_kl_nats"],6),flush=True)
   results.append(item)
 aggregate={}
 for q in ("Q6_K","Q8_0"):
  rs=[r for r in results if r["quant"]==q]
  aggregate[q]={"original_top1_matches":sum(r["original_matches_bf16_torch_top1"] for r in rs),
     "hybrid_top1_matches":sum(r["hybrid_matches_bf16_torch_top1"] for r in rs),
     "mean_baseline_kl":sum(r["baseline_kl_nats"] for r in rs)/len(rs),
     "mean_hybrid_kl":sum(r["hybrid_kl_nats"] for r in rs)/len(rs),
     "mean_baseline_tv":sum(r["baseline_tv"] for r in rs)/len(rs),
     "mean_hybrid_tv":sum(r["hybrid_tv"] for r in rs)/len(rs)}
 report={"schema":"rudy.e33f3.precision-head-ablation.v1",
   "status":"EXPERIMENT_COMPLETED_NO_RELEASE_PROMOTION",
   "production":"NO_GO","original_E33F_12case":"Q6 9/12 FAIL; Q8 9/12 FAIL; minimum 10/12 unchanged",
   "one_factor":"replace quantized GGUF tied output-head weights with original BF16 tied head; same fixed native backbone activation; F32 accumulation",
   "experimental_head_extra_weight_bytes":head.stat().st_size,
   "head_sha256":head_doc["file_sha256"],"c_executable_sha256":exe_sha,
   "rows":results,"aggregate":aggregate,
   "limitations":[
     "Six non-independent previously diagnosed cases selected by mismatch status; not an unbiased holdout.",
     "BF16 head comes from pinned original checkpoint but is fed *quantized* Rudy hidden states, not official BF16 hidden states.",
     "Head-only postprocessing is separate from native production inference; wall timings are NOT TTFT or throughput comparisons.",
     "No head substitution in production, no automatic promotion; 4-vCPU/8-GiB deploy unknown.",
     "Do not reuse these six cases to tune a new release acceptance gate."]}
 dest=ROOT/"docs/audits/2026-11-03-rudy-lfm3-e33f3-bf16-tied-head-precision-ablation.json"
 dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n","utf-8")
 print("F3_COMPLETE",aggregate,flush=True)
 return report
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--base",type=Path,default=BASE)
 a=p.parse_args();run(a.base)
