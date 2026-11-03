"""RML21 real Linux GPU TRAIN-only 1-step parity vs Linux CPU and Windows CUDA."""
from pathlib import Path
import json,hashlib,numpy as np
R=Path('G:/project/rudy-lang')
paths={
 'linux_cuda_real':R/'build/rml21-parity/linux-real-gpu/rml21-linux-real-gpu-train-step1.json',
 'linux_cpu':R/'build/rml16-verification/rml16-linux-native-train-step1.json',
 'windows_cuda':R/'build/rml15-mmbert/gpu-step1-smoke.json'}
states={k:json.loads(p.read_text()) for k,p in paths.items()}
print('adapters',type(states['linux_cuda_real']['adapters']),len(states['linux_cuda_real']['adapters']))
print('first keys',states['linux_cuda_real']['adapters'][0].keys())
for key in ('linux_cpu','windows_cuda'):
 a=states['linux_cuda_real'];b=states[key]
 values={}
 for k in ['a','b','ma','mb','va','vb']:
  va=[];vb=[]
  for i in range(4):
   for sub in ['Wqkv','Wo']:
    va.extend(a['adapters'][i][sub][k])
    vb.extend(b['adapters'][i][sub][k])
  va=np.asarray(va,dtype='float64');vb=np.asarray(vb,dtype='float64')
  values[k]={'count':int(len(va)),'maxabs':float(np.max(abs(va-vb))),'relative_l2':float(np.linalg.norm(va-vb)/max(1e-12,np.linalg.norm(vb)))}
 print('vs',key,'loss_delta',a['sum_train_ce']-b['sum_train_ce'],'maxabs_b',values['b']['maxabs'])
 report={
  'schema':'rudy.rml21.real-linux-cuda-train-step1-parity.v1',
  'compare_to':key,'train_only':a['DEV_TEST_used']==False and b['DEV_TEST_used']==False,
  'training_step_exact':a['step']==b['step']==1,
  'loss_delta':float(a['sum_train_ce']-b['sum_train_ce']),
  'tensor_metrics':values,
  'gpu_checkpoint_sha256':hashlib.sha256(paths['linux_cuda_real'].read_bytes()).hexdigest(),
  'reference_sha256':hashlib.sha256(paths[key].read_bytes()).hexdigest(),
  'same_state_elements':all(x['maxabs']==0 for x in values.values()),
  'production_approved':False}
 dest=R/f'build/rml21-parity/linux-real-gpu/real-linux-cuda-vs-{key}-step1.json'
 if dest.exists():raise RuntimeError('IMMUTABLE_RECEIPT_EXISTS: '+str(dest))
 dest.write_text(json.dumps(report,indent=2)+'\n')
 print('written',dest)
