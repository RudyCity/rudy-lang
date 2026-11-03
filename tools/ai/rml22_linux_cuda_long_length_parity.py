"""RML22 CUDA FP32 attention long-length differential at 256/512 tokens.
Generate immutable synthetic QKV/mask/grad fixtures, then use independently
computed NumPy FP32 oracle for Linux CUDA GPU binary outputs.
"""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
ROOT=Path('G:/project/rudy-lang')
OUT=ROOT/'build/rml22-parity/linux-long-sdpa'
OUT.mkdir(parents=True,exist_ok=True)
CASES=[(256,18),(256,19),(512,18),(512,19)]
def fixture_paths(n,layer):
  base=OUT/f'cuda-{n}-l{layer}'
  return {name:base.with_suffix('.'+name+'.bin') for name in ('qkv','mask','dout','out','grad')}
def generate():
  rng=np.random.default_rng(22022)
  for n,layer in CASES:
    paths=fixture_paths(n,layer)
    qkv=rng.normal(0,0.14,(n,3,6,64)).astype(np.float32)
    mask=np.ones(n,np.uint32);mask[-1]=0;mask[::47]=0
    dout=rng.normal(0,0.07,(n,6,64)).astype(np.float32)
    for name,data in (('qkv',qkv),('mask',mask),('dout',dout)):
      p=paths[name]
      if p.exists():raise RuntimeError(f'IMMUTABLE_FIXTURE_EXISTS {p}')
      p.write_bytes(data.tobytes())
  print('RML22_LONG_CUDA_FIXTURES_READY',len(CASES))
def verify():
  rows=[]
  for n,layer in CASES:
    f=fixture_paths(n,layer)
    def read(name,dtype,shape):
      p=f[name]
      if not p.exists():raise RuntimeError(f'MISSING_REAL_CUDA_RESULT {p}')
      return np.fromfile(p,dtype=dtype).reshape(shape)
    qkv=read('qkv','float32',(n,3,6,64))
    mask=read('mask','uint32',(n,))
    dout=read('dout','float32',(n,6,64))
    got=read('out','float32',(n,6,64))
    grad=read('grad','float32',(n,3,6,64))
    expected=np.zeros_like(got);dexpected=np.zeros_like(grad)
    for h in range(6):
      q=qkv[:,0,h,:];k=qkv[:,1,h,:];v=qkv[:,2,h,:]
      g=dout[:,h,:]
      scores=(q@k.T)*np.float32(0.125)
      scores[:,mask==0]=-np.inf
      if layer%3:
        ids=np.arange(n)
        scores[np.abs(ids[:,None]-ids[None,:])>64]=-np.inf
      # Max is finite for each query because valid keys remain reachable.
      m=np.max(scores,axis=1,keepdims=True)
      if not np.all(np.isfinite(m)):raise AssertionError('MASK_WOULD_ZERO_ALL_KEYS')
      p=np.exp(scores-m);p/=p.sum(axis=1,keepdims=True)
      expected[:,h,:]=p@v
      dp=g@v.T
      ds=p*(dp-(p*dp).sum(axis=1,keepdims=True))*np.float32(0.125)
      dexpected[:,0,h,:]=ds@k
      dexpected[:,1,h,:]=ds.T@q
      dexpected[:,2,h,:]=p.T@g
    maxabs=float(np.max(np.abs(got-expected)))
    rel=float(np.linalg.norm((grad-dexpected).ravel().astype('float64'))
                / max(np.linalg.norm(dexpected.ravel().astype('float64')),1e-12))
    ok=bool(maxabs<=1e-4 and rel<=1e-3 and np.isfinite(got).all() and np.isfinite(grad).all())
    rows.append(dict(n=n,layer=layer,mode='global' if layer%3==0 else 'local',
      masked_keys=int(np.count_nonzero(mask==0)),forward_maxabs=maxabs,grad_rel_l2=rel,
      pass_=ok,output_sha256=hashlib.sha256(f['out'].read_bytes()).hexdigest(),
      grad_sha256=hashlib.sha256(f['grad'].read_bytes()).hexdigest()))
    print('RML22_LONG_SDPA',n,layer,maxabs,rel,'PASS' if ok else 'FAIL',flush=True)
  result={'schema':'rudy.rml22.real-linux-cuda-long-256-512-sdpa.v1',
    'gpu_backend':'Rudy NVRTC deterministic two-pass backward; actual WSL CUDA 12.6 GPU',
    'oracle':'Independent NumPy FP32','model_corpus_used':False,
    'scope':'operator-only, NOT full 22-layer encoder parity',
    'results':rows,'all_pass':all(r['pass_'] for r in rows),'release_approved':False}
  receipt=OUT/'rml22-real-linux-cuda-256-512-operator-parity.json'
  if receipt.exists():raise RuntimeError('IMMUTABLE_RECEIPT_EXISTS')
  receipt.write_text(json.dumps(result,indent=2)+'\n')
  print('RECEIPT',receipt)
  if not result['all_pass']:raise SystemExit(1)
if __name__=='__main__':
  if len(sys.argv)!=2 or sys.argv[1] not in ('generate','verify'):
    raise SystemExit('expected generate or verify')
  (generate if sys.argv[1]=='generate' else verify)()
