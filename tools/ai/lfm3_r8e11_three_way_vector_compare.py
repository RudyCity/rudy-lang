#!/usr/bin/env python3
"""Fail-closed R8-E11 24x2048 activation triage: independent GGUF vs Rudy vs BF16.

Valid inputs have 24 * 2048 little-endian F32, authenticated official SHA,
matching 21 prompt tokens, and norms matching their origin trace. Numeric
criterion for exact GGUF operator parity: all elements within 2e-4*(1+abs)
of the independent NumPy GGUF math. If failed: kernel parity is NOT certified.
This is not a general performance or production classifier.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

SHA="135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"
N=24
D=2048

def raw(path):
    if path.stat().st_size!=N*D*4:
        raise ValueError(f"Corrupt 24x2048 F32 shape or wrong file size {path}")
    x=np.fromfile(path,dtype="<f4").reshape(N,D)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite activation in {path}")
    return x

def compare(ref,other):
    a=ref.astype(np.float64)
    b=other.astype(np.float64)
    norms=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    cos=np.sum(a*b,axis=1)/norms
    rmse=np.sqrt(np.mean((a-b)**2,axis=1))
    diff=np.max(np.abs(a-b),axis=1)
    good=np.all(np.abs(a-b) <=2e-4*(1+np.abs(a)),axis=1)
    return {
       "cosine_by_layer":[float(x) for x in cos],
       "rmse_by_layer":[float(x) for x in rmse],
       "max_abs_diff_by_layer":[float(x) for x in diff],
       "all_components_within_2e4_relative_absolute_tolerance_by_layer":[bool(x) for x in good],
       "min_cosine":float(np.min(cos)),
       "max_rmse":float(np.max(rmse)),
       "max_abs_diff":float(np.max(diff)),
       "all_layers_component_parity":bool(np.all(good)),
    }

def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gguf-oracle",type=Path,required=True)
    p.add_argument("--gguf-vectors",type=Path,required=True)
    p.add_argument("--native-trace",type=Path,required=True)
    p.add_argument("--native-vectors",type=Path,required=True)
    p.add_argument("--official-trace",type=Path,required=True)
    p.add_argument("--bf16-vectors",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    gg=read_json(args.gguf_oracle)
    na=read_json(args.native_trace)
    bf=read_json(args.official_trace)
    if bf.get("checkpoint_sha256")!=SHA:
        raise ValueError("Official checkpoint signature mismatch")
    if gg.get("case")!="math_id" or na.get("case")!="math_id" or bf.get("case")!="math_id":
        raise ValueError("Cases mismatch")
    ids=na.get("prompt_token_ids")
    if not isinstance(ids,list) or len(ids)!=21 or ids!=bf.get("prompt_token_ids") or gg.get("tokens")!=len(ids):
        raise ValueError("Identical 21-token prefix required")
    got_hash=hashlib.sha256(np.asarray(ids,dtype="<u8").tobytes()).hexdigest()
    if gg.get("token_ids_sha256")!=got_hash:
        raise ValueError("Independent GGUF input prefix mismatch")
    x=raw(args.gguf_vectors)
    y=raw(args.native_vectors)
    z=raw(args.bf16_vectors)
    if hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()!=gg.get("last_prompt_layer_vectors_sha256"):
        raise ValueError("Independent GGUF vector file hash mismatch")
    if len(gg.get("layer_outputs",[]))!=24:
        raise ValueError("Missing independent layer norms")
    gn=[r["l2"] for r in gg["layer_outputs"]]
    nn=na.get("native_last_prompt_layer_l2")
    bn=bf.get("official_last_prompt_layer_l2")
    if not nn or not bn or len(nn)!=24 or len(bn)!=24:
        raise ValueError("Missing source layer norms")
    for matrix,norms,name in ((x,gn,"GGUF NumPy"),(y,nn,"Native"),(z,bn,"BF16")):
        norms_computed=np.linalg.norm(matrix.astype(np.float64),axis=1)
        if not np.allclose(norms_computed,norms,rtol=2e-5,atol=2e-5):
            raise ValueError(f"{name} layer norm mismatch against origin trace")
    parity=compare(x,y)
    bf_to_gg=compare(z,x)
    bf_to_native=compare(z,y)
    probes=na.get("native_first_step_probe",{})
    independent=gg.get("logits_gguf_candidates",{})
    probe_errors={k:float(independent[k])-float(probes[k]) for k in ("873","24359","124900")}
    report={
        "scope":"Real 21-token math_id full vector 24x2048 cross-check",
        "official_checkpoint_sha256":SHA,
        "all_input_tokens_identical":True,
        "prefix_tokens":len(ids),
        "gguf_independent_vs_rudy_native":parity,
        "bf16_official_vs_independent_gguf":bf_to_gg,
        "bf16_official_vs_rudy_native":bf_to_native,
        "gguf_independent_candidate_logits":independent,
        "native_candidate_logits":probes,
        "gguf_reference_minus_native_candidate_logit":probe_errors,
        "verdict_gguf_native_component_parity":parity["all_layers_component_parity"],
        "root_cause_statement":(
           "For this prefix: if independent GGUF math matches Rudy across all 24x2048 components and "
           "candidate logits while true BF16 differs, BF16-vs-Q4_K_M weight precision is the dominant "
           "explained source of token-rank divergence; still do not generalize to every prompt."
           if parity["all_layers_component_parity"] else
           "Full independent GGUF-vs-native component parity FAILED; investigate operator discrepancies before blaming quantization."
        ),
        "limitations":"F32 vs F64 reference arithmetic differs, tolerances are bounded. No full-vocab independent ranking or real Instabox production test.",
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("GGUF_NUMPY_VS_NATIVE_PASS",parity["all_layers_component_parity"],
          "MIN_COS",parity["min_cosine"],"MAX_ABS",parity["max_abs_diff"],flush=True)
    print("BF16_VS_GGUF_MAX_RMSE",bf_to_gg["max_rmse"],flush=True)
    print("CANDIDATE_ERRORS",probe_errors,flush=True)
    if not parity["all_layers_component_parity"]:
        raise SystemExit("GGUF versus native component parity not certified")
if __name__=="__main__":
    main()
