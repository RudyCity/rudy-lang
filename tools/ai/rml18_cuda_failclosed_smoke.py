"""RML18 direct C ABI fail-closed validation for normal CUDA FP32 DLL."""
from pathlib import Path
import ctypes as C,hashlib,json,math,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
DLL=ROOT/"build/rml15-mmbert/cuda-msvc/rudy_mmbert_sdpa_fp32.dll"
OUTPUT=ROOT/"build/rml18-parity/cuda-negative-api-evidence.json"
if OUTPUT.exists():raise RuntimeError("IMMUTABLE_RECEIPT_ALREADY_EXISTS")
lib=C.CDLL(str(DLL))
FLOAT=C.POINTER(C.c_float)
UINT32=C.POINTER(C.c_uint32)
SIZE=C.POINTER(C.c_size_t)
lib.rudy_mmbert_cuda_attn_forward_host_f32.argtypes=[FLOAT,UINT32,C.c_size_t,C.c_int,FLOAT,SIZE,SIZE]
lib.rudy_mmbert_cuda_attn_forward_host_f32.restype=C.c_int
lib.rudy_mmbert_cuda_attn_backward_host_f32.argtypes=[FLOAT,UINT32,FLOAT,C.c_size_t,C.c_int,FLOAT,SIZE,SIZE]
lib.rudy_mmbert_cuda_attn_backward_host_f32.restype=C.c_int
rnd=np.random.default_rng(13203)
n=17
qkv=rnd.normal(0,.2,(n,3*384)).astype(np.float32)
mask=np.ones(n,dtype=np.uint32);mask[-1]=0
dout=rnd.normal(0,.2,(n,384)).astype(np.float32)
results=[]
def call(name,a=qkv,m=mask,dl=dout,layer=18,back=False,expected=-1):
    out=np.full((n,1152 if back else 384),3.25,dtype=np.float32)
    p=C.c_size_t(98765);delta=C.c_size_t(54321)
    if back:
        rc=lib.rudy_mmbert_cuda_attn_backward_host_f32(
            a.ctypes.data_as(FLOAT),m.ctypes.data_as(UINT32),
            dl.ctypes.data_as(FLOAT),len(m),layer,out.ctypes.data_as(FLOAT),
            C.byref(p),C.byref(delta))
    else:
        rc=lib.rudy_mmbert_cuda_attn_forward_host_f32(
            a.ctypes.data_as(FLOAT),m.ctypes.data_as(UINT32),
            len(m),layer,out.ctypes.data_as(FLOAT),
            C.byref(p),C.byref(delta))
    sentinel=bool(np.all(out==3.25))
    status=rc==expected and (sentinel if expected else bool(np.isfinite(out).all()))
    row=dict(name=name,return_code=rc,expected_return=expected,
         result_unmodified_on_invalid=sentinel if expected else None,
         success_finite_output=bool(np.isfinite(out).all()) if not expected else None,
         telemetry_unchanged_on_invalid=(p.value==98765 and delta.value==54321) if expected else None,
         pass_=status)
    results.append(row)
    if not status:raise AssertionError(row)
call("invalid_mask_2",m=np.full(n,2,np.uint32))
call("no_valid_keys",m=np.zeros(n,np.uint32))
a=qkv.copy();a[3,9]=np.nan
call("nonfinite_qkv_nan",a=a)
a=qkv.copy();a[3,9]=np.inf
call("nonfinite_qkv_inf",a=a)
dd=dout.copy();dd[4,3]=np.nan
call("nonfinite_backward_gradient",dl=dd,back=True)
call("invalid_layer_index",layer=22)
call("valid_forward_recovers",expected=0)
call("valid_backward_recovers",expected=0,back=True)
report=dict(schema="rudy.rml18.cuda-f32-invalid-input-ffi-v1",
   timestamp="2026-11-03",dll_sha256=hashlib.sha256(DLL.read_bytes()).hexdigest(),
   cases=results,case_count=len(results),all_pass=all(x["pass_"] for x in results),
   synthetic_only=True,driver_oom_exercised=False,release_approved=False)
OUTPUT.parent.mkdir(parents=True,exist_ok=True)
with OUTPUT.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write("\n")
print(json.dumps({"case_count":len(results),"all_pass":report["all_pass"],"cases":[(x["name"],x["return_code"],x["pass_"]) for x in results]},indent=2))
