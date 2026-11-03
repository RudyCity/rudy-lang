"""RML22 update experimental Linux CUDA Driver/NVRTC host for deterministic
two-kernel backward. Memory allocations and API preserve Rust ABI.
"""
from pathlib import Path
p=Path('tools/ai/rml21_cuda_nvrtc_linux_host.cpp')
s=p.read_text()
fixes=[
 ('static CUfunction bwd = nullptr;','static CUfunction bwd = nullptr;\nstatic CUfunction weights = nullptr;'),
 ('if(cuModuleGetFunction(&bwd,module,"backward_kernel")!=CUDA_SUCCESS) return;',
  'if(cuModuleGetFunction(&bwd,module,"backward_kernel")!=CUDA_SUCCESS) return;\n    if(cuModuleGetFunction(&weights,module,"backward_weights_kernel")!=CUDA_SUCCESS) return;'),
 ('CUdeviceptr dqkv=0,dmask=0,ddout=0,dresult=0;',
  'CUdeviceptr dqkv=0,dmask=0,ddout=0,dresult=0,dprob=0,dscore=0;'),
 ('if(dout)ALLOC(ddout,outbytes);',
  'if(dout){ALLOC(ddout,outbytes);ALLOC(dprob,n*n*6*sizeof(float));ALLOC(dscore,n*n*6*sizeof(float));}'),
 ('void *args[]={&dqkv,&dmask,&ddout,&ni,&global,&dresult};\n           launch=cuLaunchKernel(bwd,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,args,nullptr);',
  '''void *weightargs[]={&dqkv,&dmask,&ddout,&ni,&global,&dprob,&dscore};
           launch=cuLaunchKernel(weights,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,weightargs,nullptr);
           if(launch==CUDA_SUCCESS){
              void *args[]={&dqkv,&ddout,&ni,&dprob,&dscore,&dresult};
              launch=cuLaunchKernel(bwd,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,args,nullptr);
           }'''),
 ('cleanup:\n    if(ddout)cuMemFree(ddout);','cleanup:\n    if(dscore)cuMemFree(dscore);\n    if(dprob)cuMemFree(dprob);\n    if(ddout)cuMemFree(ddout);'),
]
for old,new in fixes:
    count=s.count(old)
    if count!=1:raise RuntimeError('RML22_AMBIGUOUS_PATCH '+str(count)+' '+old[:90])
    s=s.replace(old,new)
p.write_text(s)
src=Path('tools/ai/rml21_generate_nvrtc_device_source.py')
s=src.read_text()
assert s.count('rudy_mmbert_sdpa_device_nvrtc_v2.cu')==1
src.write_text(s.replace('rudy_mmbert_sdpa_device_nvrtc_v2.cu','rudy_mmbert_sdpa_device_nvrtc_v3.cu'))
print('RML22_LINUX_TWO_KERNEL_HOST_PATCH_OK')
