// Rudy RML21: experimental NVRTC Linux bridge that compiles the canonical CUDA
// FP32 device kernel source at runtime. Separate from Windows CUDA DLL.
// No CUDA runtime/PyTorch dependency; uses GPU driver and NVRTC libraries.
// Not a performance optimized production kernel.
#include <cuda.h>
#include <nvrtc.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <vector>
#include <string>
#include <mutex>
#include <fstream>
#include <iterator>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static std::once_flag init_once;
static int init_status = -2;
static CUcontext context = nullptr;
static CUmodule module = nullptr;
static CUfunction fwd = nullptr;
static CUfunction bwd = nullptr;
static CUfunction weights = nullptr;
static std::mutex call_lock;
static constexpr size_t H = 384;
static constexpr size_t PACKED = 1152;

static void setup(){
    if (cuInit(0)!=CUDA_SUCCESS) return;
    CUdevice device=0;
    if (cuDeviceGet(&device,0)!=CUDA_SUCCESS) return;
    if (cuCtxCreate(&context,0,device)!=CUDA_SUCCESS) return;
    const char *srcpath=getenv("RUDY_MMBERT_LINUX_NVRTC_DEVICE_SOURCE");
    if (!srcpath) return;
    std::ifstream input(srcpath,std::ios::binary);
    if(!input) return;
    std::string src((std::istreambuf_iterator<char>(input)),std::istreambuf_iterator<char>());
    nvrtcProgram prog=nullptr;
    if(nvrtcCreateProgram(&prog,src.c_str(),"rudy_kernel.cu",0,nullptr,nullptr)!=NVRTC_SUCCESS) return;
    const char *opts[]={"--std=c++17","--gpu-architecture=compute_86"};
    nvrtcResult status=nvrtcCompileProgram(prog,2,opts);
    if(status!=NVRTC_SUCCESS){
        size_t len=0;nvrtcGetProgramLogSize(prog,&len);
        std::string log(len,'\0');nvrtcGetProgramLog(prog,log.data());
        fprintf(stderr,"RML21_NVRTC_ERROR: %s\n",log.c_str());
        nvrtcDestroyProgram(&prog);return;
    }
    size_t ptxsize=0;nvrtcGetPTXSize(prog,&ptxsize);
    std::vector<char> ptx(ptxsize);
    if(nvrtcGetPTX(prog,ptx.data())!=NVRTC_SUCCESS){nvrtcDestroyProgram(&prog);return;}
    nvrtcDestroyProgram(&prog);
    if(cuModuleLoadData(&module,ptx.data())!=CUDA_SUCCESS) return;
    if(cuModuleGetFunction(&fwd,module,"forward_kernel")!=CUDA_SUCCESS) return;
    if(cuModuleGetFunction(&bwd,module,"backward_kernel")!=CUDA_SUCCESS) return;
    if(cuModuleGetFunction(&weights,module,"backward_weights_kernel")!=CUDA_SUCCESS) return;
    init_status=0;
}
static int run(const float *qkv,const uint32_t *mask,const float *dout,size_t n,
               int layer,float *result,size_t *peak,size_t *delta){
    if(!qkv||!mask||!result||n<1||n>512||layer<0||layer>=22)return -1;
    bool any=false;
    for(size_t i=0;i<n;++i){if(mask[i]>1)return -1;any|=mask[i]==1;}
    if(!any)return -1;
    for(size_t i=0;i<n*PACKED;++i)if(!std::isfinite(qkv[i]))return -1;
    if(dout)for(size_t i=0;i<n*H;++i)if(!std::isfinite(dout[i]))return -1;
    std::lock_guard<std::mutex> lock(call_lock);
    std::call_once(init_once,setup);
    if(init_status!=0)return -4;
    if(cuCtxSetCurrent(context)!=CUDA_SUCCESS)return -2;
    const size_t inbytes=n*PACKED*sizeof(float);
    const size_t outbytes=n*H*sizeof(float);
    CUdeviceptr dqkv=0,dmask=0,ddout=0,dresult=0,dprob=0,dscore=0;
    size_t free_start=0,total=0,free_live=0;
    cuMemGetInfo(&free_start,&total);
    int rc=-2;
    size_t owned=0;
#define ALLOC(device_ptr, count) do{\
    if(cuMemAlloc(&(device_ptr),(count))!=CUDA_SUCCESS){rc=-3;goto cleanup;}\
    owned+=(count);\
}while(0)
#define CHECK(op) do{if((op)!=CUDA_SUCCESS)goto cleanup;}while(0)
    ALLOC(dqkv,inbytes);
    ALLOC(dmask,n*sizeof(uint32_t));
    ALLOC(dresult,dout?inbytes:outbytes);
    if(dout){ALLOC(ddout,outbytes);ALLOC(dprob,n*n*6*sizeof(float));ALLOC(dscore,n*n*6*sizeof(float));}
    CHECK(cuMemcpyHtoD(dqkv,qkv,inbytes));
    CHECK(cuMemcpyHtoD(dmask,mask,n*sizeof(uint32_t)));
    CHECK(cuMemsetD8(dresult,0,dout?inbytes:outbytes));
    if(dout)CHECK(cuMemcpyHtoD(ddout,dout,outbytes));
    cuMemGetInfo(&free_live,&total);
    {
        int ni=(int)n;
        int global=layer%3==0;
        CUresult launch=CUDA_SUCCESS;
        if(dout){
           void *weightargs[]={&dqkv,&dmask,&ddout,&ni,&global,&dprob,&dscore};
           launch=cuLaunchKernel(weights,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,weightargs,nullptr);
           if(launch==CUDA_SUCCESS){
              void *args[]={&dqkv,&ddout,&ni,&dprob,&dscore,&dresult};
              launch=cuLaunchKernel(bwd,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,args,nullptr);
           }
        }else{
           void *args[]={&dqkv,&dmask,&ni,&global,&dresult};
           launch=cuLaunchKernel(fwd,(unsigned int)((n*6+63)/64),1,1,64,1,1,0,nullptr,args,nullptr);
        }
        if(launch!=CUDA_SUCCESS)goto cleanup;
    }
    CHECK(cuCtxSynchronize());
    CHECK(cuMemcpyDtoH(result,dresult,dout?inbytes:outbytes));
    if(peak)*peak=owned;
    if(delta)*delta=(free_start>=free_live?free_start-free_live:0);
    rc=0;
cleanup:
    if(dscore)cuMemFree(dscore);
    if(dprob)cuMemFree(dprob);
    if(ddout)cuMemFree(ddout);
    if(dresult)cuMemFree(dresult);
    if(dmask)cuMemFree(dmask);
    if(dqkv)cuMemFree(dqkv);
#undef CHECK
#undef ALLOC
    return rc;
}
extern "C" __attribute__((visibility("default"))) int rudy_mmbert_cuda_attn_forward_host_f32(
   const float *qkv,const uint32_t *mask,size_t n,int layer,
   float *out,size_t *owned,size_t *delta){
    return run(qkv,mask,nullptr,n,layer,out,owned,delta);
}
extern "C" __attribute__((visibility("default"))) int rudy_mmbert_cuda_attn_backward_host_f32(
   const float *qkv,const uint32_t *mask,const float *dout,size_t n,int layer,
   float *grad,size_t *owned,size_t *delta){
    if(!dout)return -1;
    return run(qkv,mask,dout,n,layer,grad,owned,delta);
}
