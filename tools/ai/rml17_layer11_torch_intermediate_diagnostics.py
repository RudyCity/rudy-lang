"""Compare RML17 native layer 11 intermediates against PyTorch on identical input.
The native Rust DLL is a *diagnostic-only* scratch build, trace frames 0..8 are
repurposed as intermediate snapshots. No model source modified or trained.
"""
from pathlib import Path
import ctypes as C,hashlib,json,sys,time
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2]
BASE=Path('G:/project/cika/apps/smartseller_senopati_rgs_rlcd')
MODEL=BASE/'build/q15a-mmbert-headonly-reflex-guardian-v5/model.safetensors'
HASH='cff7069f6308a4de749347e20d29f6f570d90387753bd69853269662b4295fb6'
DLL=ROOT/'build/rml17-parity/target-node-debug/debug/rudy_mmbert_safetensors.dll'
REPORT=ROOT/'build/rml17-parity/layer11-256-intermediate-diagnostics.json'
if REPORT.exists():raise RuntimeError('IMMUTABLE_RECEIPT_ALREADY_EXISTS')
n=256;h=384
ids=[64573]+[(9155+7919*i)%255997+3 for i in range(n-1)]
mask=[1]*n;mask[-1]=0
lib=C.CDLL(str(DLL))
lib.rudy_mmbert_model_load.argtypes=[C.c_char_p,C.c_char_p]
lib.rudy_mmbert_model_load.restype=C.c_void_p
lib.rudy_mmbert_model_free.argtypes=[C.c_void_p]
lib.rudy_mmbert_encoder_forward_cpu_f32.argtypes=[
    C.c_void_p,C.POINTER(C.c_uint32),C.POINTER(C.c_uint32),C.c_size_t,
    C.POINTER(C.c_float),C.c_size_t,C.POINTER(C.c_float),C.c_size_t]
lib.rudy_mmbert_encoder_forward_cpu_f32.restype=C.c_int32
handle=lib.rudy_mmbert_model_load(str(MODEL).encode(),HASH.encode())
if not handle:raise RuntimeError('MODEL_LOAD_FAILED')
out=np.zeros(n*h,'float32');trace=np.zeros(24*n*h,'float32')
try:
    rr=lib.rudy_mmbert_encoder_forward_cpu_f32(
        handle,(C.c_uint32*n)(*ids),(C.c_uint32*n)(*mask),n,
        out.ctypes.data_as(C.POINTER(C.c_float)),out.size,
        trace.ctypes.data_as(C.POINTER(C.c_float)),trace.size)
    if rr:raise RuntimeError(f'NATIVE_FORWARD_{rr}')
finally:lib.rudy_mmbert_model_free(handle)
native=trace.reshape(24,n,h)
sys.path.insert(0,str(BASE))
from q15m_export_and_validate import load_candidate
m,_,_=load_candidate()
enc=m.base.encoder.eval()
enc.config._attn_implementation='eager'
torch.set_num_threads(4)
layer=enc.layers[11]
gold={}
def capture(name):
    def f(module,inputs,output):
        data=output[0] if isinstance(output,(tuple,list)) else output
        gold[name]=data.detach().cpu().float().numpy()[0].copy()
        if name=='attn.Wo':
            gold['attn.Wo_input']=inputs[0].detach().cpu().float().numpy()[0].copy()
        if name=='mlp_norm':
            gold['mlp_norm_input']=inputs[0].detach().cpu().float().numpy()[0].copy()
    return f
hooks=[layer.attn_norm.register_forward_hook(capture('attn_norm')),
       layer.attn.Wqkv.register_forward_hook(capture('attn.Wqkv')),
       layer.attn.Wo.register_forward_hook(capture('attn.Wo')),
       layer.mlp_norm.register_forward_hook(capture('mlp_norm')),
       layer.mlp.Wo.register_forward_hook(capture('mlp.Wo')),
       layer.register_forward_hook(capture('layer_output'))]
replacement=torch.from_numpy(native[11].copy()).unsqueeze(0)
def inject(module,args,kwargs):
    if args:return ((replacement,)+args[1:]),kwargs
    kw=dict(kwargs);kw['hidden_states']=replacement
    return args,kw
hooks.append(layer.register_forward_pre_hook(inject,with_kwargs=True))
start=time.perf_counter()
try:
    with torch.inference_mode():
        enc(input_ids=torch.tensor([ids],dtype=torch.long),
            attention_mask=torch.tensor([mask],dtype=torch.long),output_hidden_states=False)
finally:
    for hndl in hooks:hndl.remove()
spec=[
  ('attention LayerNorm output',0,gold['attn_norm']),
  ('Wqkv Q pre RoPE',1,gold['attn.Wqkv'][:,0:384]),
  ('Wqkv K pre RoPE',2,gold['attn.Wqkv'][:,384:768]),
  ('Wqkv V pre RoPE',3,gold['attn.Wqkv'][:,768:1152]),
  ('Attention output before Wo',4,gold['attn.Wo_input']),
  ('Attention projection Wo output',5,gold['attn.Wo']),
  ('After attention residual',6,gold['mlp_norm_input']),
  ('MLP LayerNorm output',7,gold['mlp_norm']),
  ('MLP projection Wo output',8,gold['mlp.Wo']),
  ('Layer 11 final output',12,gold['layer_output']),
]
rows=[]
for name,index,expected in spec:
    native_arr=native[index]
    assert native_arr.shape==expected.shape,(name,native_arr.shape,expected.shape)
    diff=np.abs(native_arr.astype('float64')-expected.astype('float64'))
    worst=np.unravel_index(np.argmax(diff),diff.shape)
    rows.append(dict(stage=name,trace_slot=index,maxabs=float(diff.max()),
        rel_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(expected.astype('float64')),1e-10)),
        worst_row=int(worst[0]),worst_dim=int(worst[1]),
        oracle_value=float(expected[worst]),native_value=float(native_arr[worst]),
        oracle_max_magnitude=float(np.max(np.abs(expected)))))
result=dict(schema='rudy.rml17.layer11-256-native-vs-pytorch-injected-input.v1',
   model_sha256=HASH,debug_dll_sha256=hashlib.sha256(DLL.read_bytes()).hexdigest(),
   input_trace_frame=11,layer_index=11,seq_len=n,experiment='isolated_scratch',
   torch_runtime_is_only_oracle=True,source_runtime_modified=False,
   forward_secs=round(time.perf_counter()-start,2),
   stage_errors=rows,production_approved=False)
with REPORT.open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result,indent=2))
