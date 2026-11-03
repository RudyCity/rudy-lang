"""RML15 independent NumPy SDPA FP32 CUDA bridge smoke (no TRAIN/TEST data)."""
import ctypes as C,hashlib,json,sys,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
DLL=ROOT/"build/rml15-mmbert/cuda-msvc/rudy_mmbert_sdpa_fp32.dll"
lib=C.CDLL(str(DLL))
f=lib.rudy_mmbert_cuda_attn_forward_host_f32
f.argtypes=[C.POINTER(C.c_float),C.POINTER(C.c_uint32),C.c_size_t,C.c_int,
            C.POINTER(C.c_float),C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)]
f.restype=C.c_int
b=lib.rudy_mmbert_cuda_attn_backward_host_f32
b.argtypes=[C.POINTER(C.c_float),C.POINTER(C.c_uint32),C.POINTER(C.c_float),C.c_size_t,C.c_int,
            C.POINTER(C.c_float),C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)]
b.restype=C.c_int
rng=np.random.default_rng(101)
results=[]
for n,layer in [(17,18),(129,19),(129,18)]:
    qkv=rng.normal(0,0.15,(n,3,6,64)).astype('float32')
    mask=np.ones(n,dtype=np.uint32)
    mask[-1]=0
    dout=rng.normal(0,0.1,(n,6,64)).astype('float32')
    qo=qkv.reshape(-1)
    output=np.zeros((n,6,64),np.float32)
    backward=np.zeros_like(qkv)
    own=C.c_size_t();delta=C.c_size_t()
    rc=f(qo.ctypes.data_as(C.POINTER(C.c_float)),mask.ctypes.data_as(C.POINTER(C.c_uint32)),
         n,layer,output.ctypes.data_as(C.POINTER(C.c_float)),C.byref(own),C.byref(delta))
    if rc:raise RuntimeError(f'CUDA_FORWARD_FAILED: {rc}')
    rc=b(qo.ctypes.data_as(C.POINTER(C.c_float)),mask.ctypes.data_as(C.POINTER(C.c_uint32)),
         dout.reshape(-1).ctypes.data_as(C.POINTER(C.c_float)),n,layer,
         backward.reshape(-1).ctypes.data_as(C.POINTER(C.c_float)),C.byref(own),C.byref(delta))
    if rc:raise RuntimeError(f'CUDA_BACKWARD_FAILED:{rc}')
    expected_out=np.zeros_like(output)
    expected_grad=np.zeros_like(qkv)
    for h in range(6):
        q=qkv[:,0,h,:];k=qkv[:,1,h,:];v=qkv[:,2,h,:];g=dout[:,h,:]
        scores=(q@k.T)*np.float32(0.125)
        scores[:,mask==0]=-np.inf
        if layer%3!=0:
            idx=np.arange(n)
            scores[np.abs(idx[:,None]-idx[None,:])>64]=-np.inf
        rowmax=np.max(scores,axis=1,keepdims=True)
        p=np.exp(scores-rowmax)
        p/=np.sum(p,axis=1,keepdims=True)
        expected_out[:,h,:]=p@v
        dp=g@v.T
        ds=p*(dp-(p*dp).sum(axis=1,keepdims=True))*np.float32(0.125)
        expected_grad[:,0,h,:]=ds@k
        expected_grad[:,1,h,:]=ds.T@q
        expected_grad[:,2,h,:]=p.T@g
    out_diff=float(np.max(np.abs(output-expected_out)))
    grad_rel=float(np.linalg.norm((backward-expected_grad).ravel().astype('float64'))/
                   max(1e-10,np.linalg.norm(expected_grad.ravel().astype('float64'))))
    passed=out_diff<=1e-4 and grad_rel<=1e-3 and own.value<=8589934592
    results.append(dict(length=n,layer=layer,mode='global' if layer%3==0 else 'local',
        output_maxabs=out_diff,grad_rel_l2=grad_rel,owned_allocator_peak_bytes=own.value,
        whole_gpu_free_delta_bytes=delta.value,pass_=passed))
out={"schema":"rudy.rml15.cuda-f32-hybrid-sdpa-independent-smoke.v1",
     "cuda_dll_sha256":hashlib.sha256(DLL.read_bytes()).hexdigest(),
     "device_owned_cuda_allocation_only":True,"process_peak_vram_certified":False,
     "full_training_graph_gpu_resident":False,"all_pass":all(v['pass_'] for v in results),
     "results":results}
report=Path(os.environ.get("RUDY_MMBERT_PARITY_RECEIPT",str(ROOT/"build/rml15-mmbert/cuda-fp32-independent-smoke.json")))
report.parent.mkdir(parents=True,exist_ok=True)
if report.exists():raise RuntimeError('IMMUTABLE_RECEIPT_ALREADY_EXISTS')
report.write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
sys.exit(0 if out['all_pass'] else 1)
