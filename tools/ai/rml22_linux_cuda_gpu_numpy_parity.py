"""RML21 real WSL GPU FP32 attention parity against independent NumPy.
No Cika/PRIVATE data, NumPy only oracle; requires validated native Linux Rust
GPU test binary results produced by rml21_linux_cuda_gpu_exec.rs.
"""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path('G:/project/rudy-lang')
ROOT=R/'build/rml22-parity/linux-real-gpu'
OUT=ROOT/'rml22-linux-real-cuda-fp32-deterministic-parity.json'
if OUT.exists():raise RuntimeError('IMMUTABLE_RECEIPT_ALREADY_EXISTS')
rows=[]
for n,layer in ((17,18),(129,19),(129,18)):
    p=ROOT/f'cuda-{n}-l{layer}'
    def read(ext,dtype,shape):
        path=p.with_suffix('.'+ext)
        if not path.exists():raise RuntimeError(f'MISSING_REAL_GPU_RESULT {path}')
        return np.fromfile(path,dtype).reshape(shape)
    qkv=read('qkv.bin','float32',(n,3,6,64))
    mask=read('mask.bin','uint32',(n,))
    dout=read('dout.bin','float32',(n,6,64))
    actual_out=read('out.bin','float32',(n,6,64))
    actual_grad=read('grad.bin','float32',(n,3,6,64))
    expected_out=np.zeros_like(actual_out)
    expected_grad=np.zeros_like(actual_grad)
    for h in range(6):
        q=qkv[:,0,h,:];k=qkv[:,1,h,:];v=qkv[:,2,h,:]
        g=dout[:,h,:]
        scores=(q@k.T)*np.float32(0.125)
        scores[:,mask==0]=-np.inf
        if layer%3!=0:
            idx=np.arange(n)
            scores[np.abs(idx[:,None]-idx[None,:])>64]=-np.inf
        soft=np.exp(scores-scores.max(axis=1,keepdims=True))
        soft/=soft.sum(axis=1,keepdims=True)
        expected_out[:,h,:]=soft@v
        dp=g@v.T
        ds=soft*(dp-(soft*dp).sum(axis=1,keepdims=True))*np.float32(0.125)
        expected_grad[:,0,h,:]=ds@k
        expected_grad[:,1,h,:]=ds.T@q
        expected_grad[:,2,h,:]=soft.T@g
    out_maxabs=float(np.max(np.abs(actual_out-expected_out)))
    relative_l2=float(np.linalg.norm((actual_grad-expected_grad).ravel().astype(np.float64))
       /max(1e-10,np.linalg.norm(expected_grad.ravel().astype(np.float64))))
    passed=(out_maxabs<=1e-4 and relative_l2<=1e-3)
    rows.append({
      'n':n,'layer':layer,'mode':'global' if layer%3==0 else 'local',
      'real_linux_cuda_gpu':True,
      'forward_maxabs':out_maxabs,'backward_relative_l2':relative_l2,
      'pass':passed,
      'actual_out_sha256':hashlib.sha256(p.with_suffix('.out.bin').read_bytes()).hexdigest(),
      'actual_grad_sha256':hashlib.sha256(p.with_suffix('.grad.bin').read_bytes()).hexdigest(),
    })
report={
 'schema':'rudy.rml22.real-wsl-linux-cuda-fp32-deterministic-sdpa-v1',
 'linux_cuda_driver':'WSL NVIDIA device via libcuda.so',
 'backend':'Linux CUDA Driver API and NVRTC 12.6 from isolated wheels',
 'gpu_backend_source':'canonical CUDA FP32 kernel extracted without math changes',
 'independent_oracle':'NumPy FP32 matmul and softmax',
 'cases':rows,'count':len(rows),'passed':sum(x['pass'] for x in rows),
 'all_pass':all(x['pass'] for x in rows),
 'full_model_gpu_training_certified':False,
 'driver_oom_certified':False,
 'production_approved':False
}
with OUT.open('x',encoding='utf8') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report,indent=2))
