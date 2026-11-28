#include "rudy/ai/native/mmbert_cuda_sdpa.h"
#include "rudy/ai/native/mmbert_sdpa_batch.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CUDA_OK(expr) do{cudaError_t st=(expr);if(st!=cudaSuccess){ std::fprintf(stderr,"CUDA_FAIL %s:%d: %s\\n",__FILE__,__LINE__,cudaGetErrorString(st)); return 10;}}while(0)
static double max_abs(const std::vector<double>& a,const std::vector<double>& b){
 double x=0;
 for(size_t i=0;i<a.size();i++)x=std::max(x,std::fabs(a[i]-b[i]));
 return x;
}
int main(){
 CUDA_OK(cudaSetDevice(0));
 CUDA_OK(cudaFree(0)); // Explicitly create context before memory baseline.
 size_t baseline_free=0,whole_total=0;
 CUDA_OK(cudaMemGetInfo(&baseline_free,&whole_total));
 const size_t B=2,HQ=2,HK=1,N=129,M=129,D=4,DV=4,R=64;
 const size_t QCOUNT=B*HQ*N*D,KCOUNT=B*HK*M*D,VCOUNT=B*HK*M*DV,
              OCOUNT=B*HQ*N*DV,MCOUNT=N*M;
 double scale=1/std::sqrt((double)D);
 std::vector<double> q(QCOUNT),k(KCOUNT),v(VCOUNT),dout(OCOUNT),
                     cpuout(OCOUNT),cpudq(QCOUNT,0),cpudk(KCOUNT,0),cpudv(VCOUNT,0);
 std::vector<double> mask(MCOUNT,0.0);
 for(size_t i=0;i<QCOUNT;i++)q[i]=0.14*((int)(i%13)-6);
 for(size_t i=0;i<KCOUNT;i++)k[i]=0.10*((int)(i%17)-8);
 for(size_t i=0;i<VCOUNT;i++)v[i]=0.11*((int)(i%11)-5);
 for(size_t i=0;i<OCOUNT;i++)dout[i]=0.09*((int)(i%9)-4);
 // Full masking for query 0, additive negative bias for another row,
 // and local causal mask in the GPU/CPU kernels.
 for(size_t j=0;j<M;j++)mask[j]=-std::numeric_limits<double>::infinity();
 for(size_t j=0;j<M;j++)mask[20*M+j]=(j%7==0)?-0.7:0.0;
 int rc=rudy_mmbert_sdpa_batched_f64(q.data(),k.data(),v.data(),mask.data(),
          B,HQ,HK,N,M,D,DV,scale,R,1, cpuout.data());
 if(rc)return 1;
 rc=rudy_mmbert_sdpa_batched_backward_f64(q.data(),k.data(),v.data(),mask.data(),
          dout.data(),B,HQ,HK,N,M,D,DV,scale,R,1,
          cpudq.data(),cpudk.data(),cpudv.data());
 if(rc)return 2;
 double *gq=nullptr,*gk=nullptr,*gv=nullptr,*gm=nullptr,*go=nullptr,*gdout=nullptr;
 double *gdq=nullptr,*gdk=nullptr,*gdv=nullptr;
 size_t sizes[]={QCOUNT,KCOUNT,VCOUNT,MCOUNT,OCOUNT,OCOUNT,QCOUNT,KCOUNT,VCOUNT};
 double **ptrs[]={&gq,&gk,&gv,&gm,&go,&gdout,&gdq,&gdk,&gdv};
 size_t tracked=0;
 for(int i=0;i<9;i++){
   CUDA_OK(cudaMalloc((void**)ptrs[i],sizes[i]*sizeof(double)));
   tracked+=sizes[i]*sizeof(double);
 }
 CUDA_OK(cudaMemcpy(gq,q.data(),QCOUNT*sizeof(double),cudaMemcpyHostToDevice));
 CUDA_OK(cudaMemcpy(gk,k.data(),KCOUNT*sizeof(double),cudaMemcpyHostToDevice));
 CUDA_OK(cudaMemcpy(gv,v.data(),VCOUNT*sizeof(double),cudaMemcpyHostToDevice));
 CUDA_OK(cudaMemcpy(gm,mask.data(),MCOUNT*sizeof(double),cudaMemcpyHostToDevice));
 CUDA_OK(cudaMemcpy(gdout,dout.data(),OCOUNT*sizeof(double),cudaMemcpyHostToDevice));
 CUDA_OK(cudaMemset(gdq,0,QCOUNT*sizeof(double)));
 CUDA_OK(cudaMemset(gdk,0,KCOUNT*sizeof(double)));
 CUDA_OK(cudaMemset(gdv,0,VCOUNT*sizeof(double)));
 if(rudy_mmbert_cuda_sdpa_f64(gq,gk,gv,gm,B,HQ,HK,N,M,D,DV,scale,R,1,go,nullptr))
    return 3;
 if(rudy_mmbert_cuda_sdpa_backward_f64(gq,gk,gv,gm,gdout,
       B,HQ,HK,N,M,D,DV,scale,R,1,gdq,gdk,gdv,nullptr))return 4;
 CUDA_OK(cudaDeviceSynchronize());
 size_t peak_free=0,total_after=0;
 CUDA_OK(cudaMemGetInfo(&peak_free,&total_after));
 std::vector<double> gpuout(OCOUNT),gpu_dq(QCOUNT),gpu_dk(KCOUNT),gpu_dv(VCOUNT);
 CUDA_OK(cudaMemcpy(gpuout.data(),go,OCOUNT*sizeof(double),cudaMemcpyDeviceToHost));
 CUDA_OK(cudaMemcpy(gpu_dq.data(),gdq,QCOUNT*sizeof(double),cudaMemcpyDeviceToHost));
 CUDA_OK(cudaMemcpy(gpu_dk.data(),gdk,KCOUNT*sizeof(double),cudaMemcpyDeviceToHost));
 CUDA_OK(cudaMemcpy(gpu_dv.data(),gdv,VCOUNT*sizeof(double),cudaMemcpyDeviceToHost));
 const double eo=max_abs(cpuout,gpuout),eq=max_abs(cpudq,gpu_dq),
              ek=max_abs(cpudk,gpu_dk),ev=max_abs(cpudv,gpu_dv);
 if(!(eo<=1e-9 && eq<=1e-9 && ek<=1e-9 && ev<=1e-9)){
    std::fprintf(stderr,"SDPA_CUDA_NUMERIC_FAIL out=%g q=%g k=%g v=%g\\n",eo,eq,ek,ev);
    return 5;
 }
 if(gpuout[0]!=0 || gpuout[1]!=0 || gpuout[2]!=0 || gpuout[3]!=0)return 6;
 if(rudy_mmbert_cuda_sdpa_f64(gq,gk,gv,gm,B,3,2,N,M,D,DV,scale,R,1,go,nullptr)!=-1)
    return 7;
 for(int i=0;i<9;i++)CUDA_OK(cudaFree(*ptrs[i]));
 std::printf("RML11_CUDA_F64_QKV_PASS\\n");
 std::printf("{\\\"gpu_reference_only\\\":true,\\\"batch\\\":%zu,\\\"q_heads\\\":%zu,\\\"kv_heads\\\":%zu,\\\"tokens\\\":%zu,"
             "\\\"maxabs_out\\\":%.12g,\\\"maxabs_dq\\\":%.12g,\\\"maxabs_dk\\\":%.12g,\\\"maxabs_dv\\\":%.12g,"
             "\\\"tracked_device_bytes\\\":%zu,\\\"whole_device_free_delta_bytes\\\":%lld,"
             "\\\"whole_device_memory_bytes\\\":%zu}\\n",
              B,HQ,HK,N,eo,eq,ek,ev,tracked,
              (long long)((long long)baseline_free-(long long)peak_free),whole_total);
 return 0;
}
