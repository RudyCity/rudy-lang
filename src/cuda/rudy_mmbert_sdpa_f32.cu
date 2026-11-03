#include <cuda_runtime.h>
#include <math_constants.h>
#include <atomic>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
#if defined(_WIN32)
# define RUDY_MMBERT_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
# define RUDY_MMBERT_EXPORT __attribute__((visibility("default")))
#else
# define RUDY_MMBERT_EXPORT
#endif

/* RML15 opt-in FP32 SDPA training backend.
 * Input QKV is packed [N,3,6,64] (Q,K,V), after RoPE.
 * All CUDA tensors are device-owned for the kernel lifetime. Host ABI is
 * explicitly hybrid CPU/GPU; it does NOT certify whole-graph GPU residency.
 */
enum { H = 384, NH = 6, D = 64 };
static __device__ float score(const float *qkv, const uint32_t *mask,
                              int n,int head,int i,int j,int global) {
    if (!mask[j] || (!global && abs(i-j)>64)) return -CUDART_INF_F;
    const float *q=qkv+(size_t)i*3*H+head*D;
    const float *k=qkv+(size_t)j*3*H+H+head*D;
    float s=0.f;
    for (int d=0;d<D;++d) s+=q[d]*k[d];
    return s*0.125f;
}
__global__ static void forward_kernel(const float *qkv,const uint32_t *mask,
                                      int n,int global,float *out) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n*NH)return;
    int i=r% n, h=r/n;
    float maximum=-CUDART_INF_F;
    for(int j=0;j<n;++j){float s=score(qkv,mask,n,h,i,j,global);maximum=fmaxf(maximum,s);}
    if(maximum==-CUDART_INF_F)return;
    float denom=0.f;
    for(int j=0;j<n;++j){
      float s=score(qkv,mask,n,h,i,j,global);
      if(s!=-CUDART_INF_F)denom+=expf(s-maximum);
    }
    for(int j=0;j<n;++j){
      float s=score(qkv,mask,n,h,i,j,global);
      if(s==-CUDART_INF_F)continue;
      float p=expf(s-maximum)/denom;
      const float *v=qkv+(size_t)j*3*H+2*H+h*D;
      float *o=out+(size_t)i*H+h*D;
      for(int d=0;d<D;++d)o[d]+=p*v[d];
    }
}

/* First pass owns one (query, head) row and computes P and dS.
 * Scratch index is [head, query, key], no atomics. */
__global__ static void backward_weights_kernel(const float *qkv,const uint32_t *mask,
       const float *dout,int n,int global,float *prob,float *dscore) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n*NH)return;
    int i=r%n, h=r/n;
    float maximum=-CUDART_INF_F;
    for(int j=0;j<n;++j){
        float s=score(qkv,mask,n,h,i,j,global);
        maximum=fmaxf(maximum,s);
    }
    if(maximum==-CUDART_INF_F)return;
    float denom=0.f;
    for(int j=0;j<n;++j){
        float s=score(qkv,mask,n,h,i,j,global);
        if(s!=-CUDART_INF_F)denom+=expf(s-maximum);
    }
    const float *up=dout+(size_t)i*H+h*D;
    float expected=0.f;
    for(int j=0;j<n;++j){
        float s=score(qkv,mask,n,h,i,j,global);
        if(s==-CUDART_INF_F)continue;
        const float *v=qkv+(size_t)j*3*H+2*H+h*D;
        float dp=0.f;
        for(int d=0;d<D;++d)dp+=up[d]*v[d];
        expected+=(expf(s-maximum)/denom)*dp;
    }
    for(int j=0;j<n;++j){
        float s=score(qkv,mask,n,h,i,j,global);
        const size_t index=(size_t)r*n+j;
        if(s==-CUDART_INF_F){prob[index]=0.f;dscore[index]=0.f;continue;}
        float pij=expf(s-maximum)/denom;
        const float *v=qkv+(size_t)j*3*H+2*H+h*D;
        float dp=0.f;
        for(int d=0;d<D;++d)dp+=up[d]*v[d];
        prob[index]=pij;
        dscore[index]=pij*(dp-expected)*0.125f;
    }
}
/* Second pass: one thread owns all D components of the Q/K/V gradients
 * for exactly one (token, head), deterministic summation in j=0..n order.
 * No atomicAdd, no cross-thread writes to the same gradient element. */
__global__ static void backward_kernel(const float *qkv,const float *dout,
       int n,const float *prob,const float *dscore,float *dqkv){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=n*NH)return;
    int i=r%n,h=r/n;
    float *dq=dqkv+(size_t)i*3*H+h*D;
    float *dk=dqkv+(size_t)i*3*H+H+h*D;
    float *dv=dqkv+(size_t)i*3*H+2*H+h*D;
    for(int j=0;j<n;++j){
        const float dsq=dscore[(size_t)r*n+j];
        const float dsk=dscore[((size_t)h*n+j)*n+i];
        const float pv=prob[((size_t)h*n+j)*n+i];
        const float *qj=qkv+(size_t)j*3*H+h*D;
        const float *kj=qkv+(size_t)j*3*H+H+h*D;
        const float *up=dout+(size_t)j*H+h*D;
        for(int d=0;d<D;++d){
            dq[d]+=dsq*kj[d];
            dk[d]+=dsk*qj[d];
            dv[d]+=pv*up[d];
        }
    }
}

static int run(const float *qkv,const uint32_t *mask,const float *dout,
               size_t n,int layer,float *result,size_t *peak,size_t *device_delta) {
    if (!qkv||!mask||!result||n==0||n>512||layer<0||layer>=22)return -1;
#if defined(RUDY_MMBERT_TEST_FAULT_INJECTION)
    /* Test-only deterministic failure before CUDA allocation. Compiled OUT
     * of normal builds; no production env flag can activate this path. */
    static std::atomic<unsigned> count{0};
    const char *requested=getenv("RUDY_MMBERT_TEST_FAIL_AT_KERNEL_CALL");
    if(requested && requested[0]){
        char *end=nullptr;
        long at=strtol(requested,&end,10);
        if(end==requested||*end!='\0'||at<1||at>10000) return -8;
        unsigned ordinal=count.fetch_add(1,std::memory_order_relaxed)+1;
        if(ordinal==(unsigned)at)return -7;
    }
#endif
    /* ABI validation is fail-closed for callers outside the Rust wrapper.
     * Do not launch GPU or modify caller-owned outputs on invalid inputs. */
    bool has_unmasked_key=false;
    for(size_t i=0;i<n;++i){
        if(mask[i]>1)return -1;
        if(mask[i])has_unmasked_key=true;
    }
    if(!has_unmasked_key)return -1;
    for(size_t i=0;i<n*3*H;++i)if(!isfinite(qkv[i]))return -1;
    if(dout){
        for(size_t i=0;i<n*H;++i)if(!isfinite(dout[i]))return -1;
    }
    size_t input_bytes=n*3*H*sizeof(float), output_bytes=n*H*sizeof(float);
    float *dqkv=0,*doutbuf=0,*dresult=0,*dprob=0,*dscore=0;
    uint32_t *dmask=0;
    size_t free_before=0,total=0,free_live=0;
    int rc=-2;size_t live=0;
    if(cudaSetDevice(0)!=cudaSuccess || cudaFree(0)!=cudaSuccess)return rc;
    if(cudaMemGetInfo(&free_before,&total)!=cudaSuccess)return rc;
#define ALLOC(ptr,amount) do{ if(cudaMalloc((void**)&(ptr),(amount))!=cudaSuccess){rc=-3;goto done;} live+=(amount); }while(0)
#define CHECK(op) do{if((op)!=cudaSuccess)goto done;}while(0)
    ALLOC(dqkv,input_bytes);
    ALLOC(dmask,n*sizeof(uint32_t));
    ALLOC(dresult,dout?input_bytes:output_bytes);
    if(dout){ALLOC(doutbuf,output_bytes);ALLOC(dprob,n*n*NH*sizeof(float));ALLOC(dscore,n*n*NH*sizeof(float));}
    CHECK(cudaMemcpy(dqkv,qkv,input_bytes,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dmask,mask,n*sizeof(uint32_t),cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dresult,0,dout?input_bytes:output_bytes));
    if(dout)CHECK(cudaMemcpy(doutbuf,dout,output_bytes,cudaMemcpyHostToDevice));
    if(cudaMemGetInfo(&free_live,&total)!=cudaSuccess)goto done;
    if(dout){
        backward_weights_kernel<<<(n*NH+63)/64,64>>>(
            dqkv,dmask,doutbuf,(int)n,layer%3==0,dprob,dscore);
        CHECK(cudaGetLastError());
        backward_kernel<<<(n*NH+63)/64,64>>>(
            dqkv,doutbuf,(int)n,dprob,dscore,dresult);
    }
    else forward_kernel<<<(n*NH+63)/64,64>>>(dqkv,dmask,(int)n,layer%3==0,dresult);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(result,dresult,dout?input_bytes:output_bytes,cudaMemcpyDeviceToHost));
    if(peak)*peak=live; /* attributed CUDA malloc bytes, not entire WDDM process */
    if(device_delta)*device_delta=free_before>=free_live?free_before-free_live:0; /* whole-device delta */
    rc=0;
done:
    if(dscore)cudaFree(dscore);
    if(dprob)cudaFree(dprob);
    if(doutbuf)cudaFree(doutbuf);
    if(dresult)cudaFree(dresult);
    if(dmask)cudaFree(dmask);
    if(dqkv)cudaFree(dqkv);
    return rc;
#undef CHECK
#undef ALLOC
}
extern "C" RUDY_MMBERT_EXPORT int rudy_mmbert_cuda_attn_forward_host_f32(
  const float *qkv,const uint32_t *mask,size_t n,int layer,float *out,
  size_t *owned_peak,size_t *whole_device_delta) {
    return run(qkv,mask,nullptr,n,layer,out,owned_peak,whole_device_delta);
}
extern "C" RUDY_MMBERT_EXPORT int rudy_mmbert_cuda_attn_backward_host_f32(
  const float *qkv,const uint32_t *mask,const float *dout,size_t n,int layer,
  float *dqkv,size_t *owned_peak,size_t *whole_device_delta) {
    if(!dout)return -1;
    return run(qkv,mask,dout,n,layer,dqkv,owned_peak,whole_device_delta);
}
