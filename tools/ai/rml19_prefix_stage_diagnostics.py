"""RML19 differential per-operator for same-input Rust/PyTorch, layer0-11.
Nonshipping DLL trace slots 0..8, original Rust forward stays unchanged.
"""
from pathlib import Path
import ctypes as C, hashlib,json,os,sys,time
import numpy as np, torch
R=Path('G:/project/rudy-lang')
BASE=Path('G:/project/cika/apps/smartseller_senopati_rgs_rlcd')
MODEL=BASE/'build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors'
SHA='cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6'
NORMAL=R/'build/rml17-parity/target-balanced/debug/rudy_mmbert_safetensors.dll'
DIAG=R/'build/rml19-parity/target-debug/debug/rudy_mmbert_safetensors.dll'
OUT=R/'build/rml19-parity/prefix-layer-operator-diagnostics-v1.json'
if OUT.exists():raise RuntimeError('IMMUTABLE_RECEIPT_ALREADY_EXISTS')
torch.set_num_threads(3)
sys.path.insert(0,str(BASE))
from q15m_export_and_validate import load_candidate
model,_,_=load_candidate()
enc=model.base.encoder.eval()
enc.config._attn_implementation='eager'
def load(path):
 lib=C.CDLL(str(path))
 lib.rudy_mmbert_model_load.argtypes=[C.c_char_p,C.c_char_p];lib.rudy_mmbert_model_load.restype=C.c_void_p
 lib.rudy_mmbert_model_free.argtypes=[C.c_void_p]
 lib.rudy_mmbert_encoder_forward_cpu_f32.argtypes=[C.c_void_p,C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),C.c_size_t,C.POINTER(C.c_float),C.c_size_t,C.POINTER(C.c_float),C.c_size_t]
 lib.rudy_mmbert_encoder_forward_cpu_f32.restype=C.c_int32
 handle=lib.rudy_mmbert_model_load(str(MODEL).encode(),SHA.encode())
 if not handle:raise RuntimeError('MODEL_LOAD_FAIL')
 return lib,handle
L1,H1=load(NORMAL);L2,H2=load(DIAG)
def native(lib,handle,ids,mask):
 n=len(ids);o=np.zeros((n,384),dtype=np.float32);trace=np.zeros((24,n,384),dtype=np.float32)
 rc=lib.rudy_mmbert_encoder_forward_cpu_f32(handle,(C.c_uint32*n)(*ids),(C.c_uint32*n)(*mask),n,o.ctypes.data_as(C.POINTER(C.c_float)),o.size,trace.ctypes.data_as(C.POINTER(C.c_float)),trace.size)
 if rc:raise RuntimeError(f'NATIVE_ERROR_{rc}')
 return trace
def compare(a,b):
 assert a.shape==b.shape
 d=np.abs(a.astype(np.float64)-b.astype(np.float64));where=np.unravel_index(np.argmax(d),d.shape)
 return dict(maxabs=float(d.max()),rel_l2=float(np.linalg.norm(d)/max(np.linalg.norm(b.astype(np.float64)),1e-12)),row=int(where[0]),dim=int(where[1]),oracle=float(b[where]),native=float(a[where]))
stages=[('attn_norm',0,'attn_norm'),('q_pre_rope',1,'q'),('k_pre_rope',2,'k'),('v_pre_rope',3,'v'),
 ('attn_before_Wo',4,'attn_before_Wo'),('attn_Wo',5,'attn.Wo'),
 ('post_attn_residual',6,'post_attn'),('mlp_norm',7,'mlp_norm'),
 ('mlp_Wo',8,'mlp.Wo'),('layer_output',None,'layer')]
results=[];start=time.monotonic()
try:
 for n in (256,512):
  ids=[64573]+[(9155+7919*i)%255997+3 for i in range(n-1)]
  mask=[1]*n;mask[-1]=0
  base=native(L1,H1,ids,mask)
  for layer_idx in (0,5,9,10,11):
   os.environ['RUDY_DIAG_LAYER']=str(layer_idx)
   diag=native(L2,H2,ids,mask)
   gold={}
   lay=enc.layers[layer_idx]
   def save(name):
    def fn(module,args,out):
     val=out[0] if isinstance(out,(tuple,list)) else out
     gold[name]=val.detach().cpu().float().numpy()[0].copy()
     if name=='attn.Wo':
      gold['attn_before_Wo']=args[0].detach().cpu().float().numpy()[0].copy()
     if name=='mlp_norm':
      gold['post_attn']=args[0].detach().cpu().float().numpy()[0].copy()
    return fn
   handles=[]
   handles.append(lay.attn_norm.register_forward_hook(save('attn_norm')))
   handles.append(lay.attn.Wqkv.register_forward_hook(save('qkv')))
   handles.append(lay.attn.Wo.register_forward_hook(save('attn.Wo')))
   handles.append(lay.mlp_norm.register_forward_hook(save('mlp_norm')))
   handles.append(lay.mlp.Wo.register_forward_hook(save('mlp.Wo')))
   handles.append(lay.register_forward_hook(save('layer')))
   fixed=torch.from_numpy(base[layer_idx].copy()).unsqueeze(0)
   def inject(mod,args,kwargs):
    if args:return ((fixed,)+args[1:]),kwargs
    kw=dict(kwargs);kw['hidden_states']=fixed;return args,kw
   handles.append(lay.register_forward_pre_hook(inject,with_kwargs=True))
   try:
    with torch.inference_mode():
     enc(input_ids=torch.tensor([ids],dtype=torch.long),attention_mask=torch.tensor([mask],dtype=torch.long))
   finally:
    for h in handles:h.remove()
   gold['q']=gold['qkv'][:,:384];gold['k']=gold['qkv'][:,384:768];gold['v']=gold['qkv'][:,768:1152]
   row=dict(length=n,layer=layer_idx,native_input_trace_frame=layer_idx,
            input_absmax=float(np.abs(base[layer_idx]).max()),stages=[])
   for name,slot,gname in stages:
    if slot is None:
     # The diagnostic scratch trace retains the true layer result at frame layer+1 if frame >=9.
     if layer_idx+1<9:continue
     actual=diag[layer_idx+1]
    else:actual=diag[slot]
    expected=gold[gname]
    row['stages'].append(dict(name=name,**compare(actual,expected)))
   row['worst_same_input']=max(row['stages'],key=lambda x:x['maxabs'])['name']
   row['worst_same_input_maxabs']=max(x['maxabs'] for x in row['stages'])
   results.append(row)
   with (R/'build/rml19-parity/prefix-progress-v1.jsonl').open('a',encoding='utf8') as receipt:
    receipt.write(json.dumps(row)+chr(10))
   print(f'length={n} layer={layer_idx} worst={row["worst_same_input"]} maxabs={row["worst_same_input_maxabs"]:.6g}',flush=True)
finally:
 L1.rudy_mmbert_model_free(H1);L2.rudy_mmbert_model_free(H2)
receipt=dict(schema="rudy.rml19.mmbert-multilayer-256-512-stage-numeric.v1",
   model_sha256=SHA,
   normal_dll_sha256=hashlib.sha256(NORMAL.read_bytes()).hexdigest(),
   diagnostic_dll_sha256=hashlib.sha256(DIAG.read_bytes()).hexdigest(),
   independent_torch_oracle=True,synthetic_fixture_only=True,
   main_runtime_unchanged=True,results=results,duration_seconds=round(time.monotonic()-start,2),
   production_approved=False)
with OUT.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2);f.write('\n')
print('REPORT',OUT)
