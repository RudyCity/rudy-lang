"""Independent frozen Q15 native 22-layer forward parity.

Uses Python+PyTorch only as independent oracle; native inference is via Rust
cdylib C ABI and original SHA-pinned read-only safetensors. Synthetic token IDs.
"""
import argparse
import ctypes as C
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CIKA=Path("G:/project/cika/apps/smartseller_senopati_rgs_rlcd")
MODEL=CIKA/"build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors"
SHA="cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6"
DLL=ROOT/"build/rml12-mmbert/cargo/debug/rudy_mmbert_safetensors.dll"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--lengths",default="1,2,8")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dll",type=Path,default=DLL)
    a=p.parse_args()
    lengths=[int(x) for x in a.lengths.split(",")]
    if not lengths or any(n<1 or n>512 for n in lengths):raise ValueError("BAD_LEN")
    start=time.perf_counter()
    import numpy as np
    import torch
    sys.path.insert(0,str(CIKA))
    from q15m_export_and_validate import load_candidate
    model,_,_=load_candidate()
    enc=model.base.encoder.eval()
    enc.config._attn_implementation="eager"
    torch.set_num_threads(4)

    lib=C.CDLL(str(a.dll.resolve()))
    lib.rudy_mmbert_model_load.argtypes=[C.c_char_p,C.c_char_p]
    lib.rudy_mmbert_model_load.restype=C.c_void_p
    lib.rudy_mmbert_model_free.argtypes=[C.c_void_p]
    lib.rudy_mmbert_encoder_forward_cpu_f32.argtypes=[
       C.c_void_p,C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),
       C.c_size_t,C.POINTER(C.c_float),C.c_size_t,C.POINTER(C.c_float),C.c_size_t]
    lib.rudy_mmbert_encoder_forward_cpu_f32.restype=C.c_int32
    lib.rudy_mmbert_head_logits_cpu_f32.argtypes=[
       C.c_void_p,C.c_char_p,C.POINTER(C.c_float),C.POINTER(C.c_uint32),
       C.c_size_t,C.POINTER(C.c_float),C.c_size_t,C.POINTER(C.c_size_t)]
    lib.rudy_mmbert_head_logits_cpu_f32.restype=C.c_int32

    handle=lib.rudy_mmbert_model_load(str(MODEL).encode(),SHA.encode())
    if not handle:raise RuntimeError("NATIVE_MODEL_LOAD_FAILED")
    results=[]
    try:
        for n in lengths:
            # Independent seeded synthetic token sequence; not Q15 human gold.
            import numpy as np
            rng=np.random.default_rng(8112026+n)
            ids=[64573]+[int(z) for z in rng.integers(3,255998,n-1)]
            mask=[1 for _ in range(n)]
            if n>=8:mask[-1]=0
            iid=(C.c_uint32*n)(*ids);msk=(C.c_uint32*n)(*mask)
            output=(C.c_float*(n*384))()
            trace=(C.c_float*(24*n*384))()
            native_start=time.perf_counter()
            rc=lib.rudy_mmbert_encoder_forward_cpu_f32(handle,iid,msk,n,output,len(output),trace,len(trace))
            native_s=time.perf_counter()-native_start
            if rc!=0:raise RuntimeError(f"NATIVE_FORWARD_ERROR_{n}:{rc}")
            device_trace=np.ctypeslib.as_array(trace).reshape(24,n,384)
            device_output=np.ctypeslib.as_array(output).reshape(n,384)
            with torch.inference_mode():
                out=enc(input_ids=torch.tensor([ids],dtype=torch.long),
                      attention_mask=torch.tensor([mask],dtype=torch.long),
                      output_hidden_states=True)
            frames=[t[0].detach().cpu().float().numpy() for t in out.hidden_states]
            frames.append(out.last_hidden_state[0].detach().cpu().float().numpy())
            if len(frames)!=24:raise RuntimeError("ORACLE_TRACE_FRAMES")
            errors=[float(np.max(np.abs(v-w))) for v,w in zip(device_trace,frames)]
            final_err=float(np.max(np.abs(device_output-frames[-1])))
            valid_rows=np.asarray(mask,dtype=bool)
            valid_final_err=float(np.max(np.abs(device_output[valid_rows]-frames[-1][valid_rows])))
            pad_final_err=(float(np.max(np.abs(device_output[~valid_rows]-frames[-1][~valid_rows])))
                           if (~valid_rows).any() else 0.0)
            worst_frames={str(ix):{
                "maxabs_valid":float(np.max(np.abs(device_trace[ix,valid_rows]-frames[ix][valid_rows]))),
                "maxabs_padding":(float(np.max(np.abs(device_trace[ix,~valid_rows]-frames[ix][~valid_rows])))
                                   if (~valid_rows).any() else 0.0),
                "worst_row":int(np.unravel_index(np.argmax(np.abs(device_trace[ix]-frames[ix])),(n,384))[0])
            } for ix in (0,10,11,12,18,19,22,23)}
            head_errors={}
            pooled=(out.last_hidden_state[0]*torch.tensor(mask,dtype=torch.float32)[:,None]).sum(0)/sum(mask)
            with torch.inference_mode():
                for name,head in model.base.heads.items():
                    pt=head(pooled).cpu().numpy().reshape(-1)
                    buf=(C.c_float*64)()
                    count=C.c_size_t()
                    rc=lib.rudy_mmbert_head_logits_cpu_f32(handle,
                       ("heads."+name).encode(),output,msk,n,buf,64,C.byref(count))
                    if rc!=0:raise RuntimeError(f"HEAD_ERROR_{name}_{rc}")
                    got=np.ctypeslib.as_array(buf)[:count.value]
                    head_errors[name]=float(np.max(np.abs(pt-got)))
            results.append({
               "sequence_len":n,"padding_last":n>=8,
               "native_forward_seconds":round(native_s,3),
               "maxabs_embedding":errors[0],
               "maxabs_layer":[round(x,7) for x in errors[1:23]],
               "maxabs_final":final_err,
               "maxabs_final_valid":valid_final_err,
               "maxabs_final_padding":pad_final_err,
               "trace_diagnostics":worst_frames,
               "maxabs_head":max(head_errors.values()),
               "head_errors":head_errors,
               "threshold_fp32_final":1e-3,
               "pass":final_err<=1e-3 and max(head_errors.values())<=1e-3,
            })
    finally:
        lib.rudy_mmbert_model_free(handle)
    report={
      "schema":"rudy.rml22.seeded-synthetic-numerical-parity.v1",
      "diagnostic_seed_formula":"8112026 + sequence_length",
      "evaluation_cases":"independent_synthetic_not_human_gold",
      "model_sha256":SHA,
      "independent_torch_oracle":True,
      "native_python_runtime_fallback":False,
      "tested_lengths":lengths,
      "results":results,
      "all_pass":all(x["pass"] for x in results),
      "duration_seconds":round(time.perf_counter()-start,2),
      "native_training_complete":False,
      "release_approved":False,
    }
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():raise FileExistsError("RML12_PARITY_RECEIPT_IMMUTABLE")
    a.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0 if report["all_pass"] else 1
if __name__=="__main__":raise SystemExit(main())
