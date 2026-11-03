"""RML22 cross-OS Q15 native Rudy CUDA one-step and deterministic replay receipts.
Only pinned TRAIN data. No external gold, model approval, or Cika modifications.
"""
from pathlib import Path
import hashlib,json,numpy as np
R=Path('G:/project/rudy-lang')
W=R/'build/rml22-parity/windows-deterministic-real-train-step1.json'
L=R/'build/rml22-parity/linux-real-gpu/rml22-linux-deterministic-step1.json'
FULL=R/'build/rml22-parity/linux-real-gpu/rml22-linux-deterministic-full12.json'
RESUME=R/'build/rml22-parity/linux-real-gpu/rml22-linux-deterministic-resume-from1-step12.json'
OLD_FULL=R/'build/rml21-parity/linux-real-gpu/rml21-linux-real-gpu-train-step12.json'
OLD_RESUME=R/'build/rml21-parity/linux-real-gpu/rml21-linux-gpu-step12-resume-from1.json'
OUT=R/'build/rml22-parity/rml22-windows-linux-native-gpu-replay-evidence.json'
if OUT.exists():raise RuntimeError('IMMUTABLE_EVIDENCE_ALREADY_EXISTS')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
a=json.loads(W.read_text());b=json.loads(L.read_text())
full=json.loads(FULL.read_text());resume=json.loads(RESUME.read_text())
fa=json.loads(OLD_FULL.read_text());fb=json.loads(OLD_RESUME.read_text())
assert a['step']==b['step']==1
assert full['step']==resume['step']==fa['step']==fb['step']==12
assert all(x['DEV_TEST_used']==False for x in (a,b,full,resume,fa,fb))
def comparison(left,right):
 metrics={}
 for name in ('a','b','ma','mb','va','vb'):
  x=[];y=[]
  for i in range(4):
   for mod in ('Wqkv','Wo'):
    x.extend(left['adapters'][i][mod][name])
    y.extend(right['adapters'][i][mod][name])
  x=np.asarray(x,dtype='float64');y=np.asarray(y,dtype='float64')
  metrics[name]={
    'count':len(x),
    'maxabs':float(np.max(np.abs(x-y))),
    'rel_l2':float(np.linalg.norm(x-y)/max(1e-12,np.linalg.norm(y)))
  }
 return metrics
ml=comparison(a,b)
old=comparison(fa,fb)
new=comparison(full,resume)
ok=(sha(FULL)==sha(RESUME)) and full['sum_train_ce']==resume['sum_train_ce']
record={
 'schema':'rudy.rml22.cuda-fp32-deterministic-linux-train-replay-crossos-v1',
 'dataset':'432 pinned Q15 AI-silver TRAIN only; one-step/12-step smoke',
 'pinned_model_sha256':a['source_sha256'],
 'cuda_windows_step1_checkpoint_sha256':sha(W),
 'cuda_linux_step1_checkpoint_sha256':sha(L),
 'cross_os_train_step1_loss_delta':a['sum_train_ce']-b['sum_train_ce'],
 'cross_os_train_step1_tensor_metrics':ml,
 'prior_atomic_backend':{
  'gpu_linux_full12_sha256':sha(OLD_FULL),
  'gpu_linux_resume12_sha256':sha(OLD_RESUME),
  'loss_delta':fa['sum_train_ce']-fb['sum_train_ce'],
  'same_sha256':sha(OLD_FULL)==sha(OLD_RESUME),
  'max_adapter_b_abs_error':old['b']['maxabs'],
 },
 'deterministic_backend':{
  'gpu_linux_full12_sha256':sha(FULL),
  'gpu_linux_resume12_sha256':sha(RESUME),
  'loss_delta':full['sum_train_ce']-resume['sum_train_ce'],
  'same_sha256':sha(FULL)==sha(RESUME),
  'train_step':full['step'],
  'max_adapter_b_abs_error':new['b']['maxabs'],
  'explicit_cuda_malloc_peak_bytes_step12':596344,
 },
 'success':ok,
 'non_gpu_resident_optimizer':True,
 'full_432step_replay_proven':False,
 'real_driver_oom_proven':False,
 'human_gold_signed':False,
 'production_approved':False
}
OUT.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({
  'prior_atomic_exact_replay':record['prior_atomic_backend']['same_sha256'],
  'prior_atomic_loss_delta':record['prior_atomic_backend']['loss_delta'],
  'after_deterministic_replay_exact':record['deterministic_backend']['same_sha256'],
  'after_deterministic_loss_delta':record['deterministic_backend']['loss_delta'],
  'windows_vs_linux_step1_loss_delta':record['cross_os_train_step1_loss_delta'],
  'windows_vs_linux_step1_adapter_B_maxabs':ml['b']['maxabs'],
  'output':str(OUT)
},indent=2))
if not ok:raise SystemExit(1)
