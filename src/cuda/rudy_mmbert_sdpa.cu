#include "rudy/ai/native/mmbert_cuda_sdpa.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <stdint.h>

__device__ inline double rudy_score(const double* q,const double* k,
 const double* mask,size_t b,size_t h,size_t kh,size_t i,size_t j,
 size_t hq,size_t hkv,size_t n,size_t m,size_t d,double scale,
 size_t radius,int causal){
 size_t qi=(b*hq+h)*n*d+i*d;
 size_t kj=(b*hkv+kh)*m*d+j*d;
 size_t qpos=m>=n?m-n+i:i;
 if(causal && j>qpos)return -CUDART_INF;
 if(radius && ((j>qpos && j-qpos>radius)||(qpos>j && qpos-j>radius)))return -CUDART_INF;
 double a=0.0;
 for(size_t x=0;x<d;++x)a+=q[qi+x]*k[kj+x];
 a*=scale;
 if(mask)a+=mask[i*m+j];
 return a;
}

__global__ void rudy_forward_kernel(const double* q,const double* k,const double* v,
 const double* mask,size_t batch,size_t hq,size_t hkv,size_t n,size_t m,
 size_t d,size_t dv,double scale,size_t radius,int causal,double* out) {
 size_t row=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=batch*hq*n)return;
 size_t i=row%n,hi=(row/n)%hq,b=row/(n*hq),kh=hi/(hq/hkv);
 double maxs=-CUDART_INF;
 for(size_t j=0;j<m;++j){
  double val=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(val>maxs)maxs=val;
 }
 size_t out_off=row*dv;
 if(maxs==-CUDART_INF){
  for(size_t z=0;z<dv;++z)out[out_off+z]=0.0;
  return;
 }
 double denom=0;
 for(size_t j=0;j<m;++j) {
  double val=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(val!=-CUDART_INF) denom+=exp(val-maxs);
 }
 for(size_t z=0;z<dv;++z) {
  double sum=0;
  for(size_t j=0;j<m;++j) {
   double val=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
   if(val!=-CUDART_INF){
    double weight=exp(val-maxs)/denom;
    sum+=weight*v[(b*hkv+kh)*m*dv+j*dv+z];
   }
  }
  out[out_off+z]=sum;
 }
}

__global__ void rudy_backward_kernel(const double* q,const double* k,const double* v,
 const double* mask,const double* dout,size_t batch,size_t hq,size_t hkv,
 size_t n,size_t m,size_t d,size_t dv,double scale,size_t radius,int causal,
 double* dq,double* dk,double* dvg) {
 size_t row=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=batch*hq*n)return;
 size_t i=row%n,hi=(row/n)%hq,b=row/(n*hq),kh=hi/(hq/hkv);
 double maxs=-CUDART_INF;
 for(size_t j=0;j<m;++j){
  double s=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(s>maxs)maxs=s;
 }
 if(maxs==-CUDART_INF)return;
 double denom=0;
 for(size_t j=0;j<m;++j){
  double s=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(s!=-CUDART_INF)denom+=exp(s-maxs);
 }
 double dot=0;
 for(size_t j=0;j<m;++j) {
  double s=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(s==-CUDART_INF)continue;
  double p=exp(s-maxs)/denom,dp=0;
  for(size_t z=0;z<dv;++z)
   dp+=dout[row*dv+z]*v[(b*hkv+kh)*m*dv+j*dv+z];
  dot+=p*dp;
 }
 for(size_t j=0;j<m;++j){
  double s=rudy_score(q,k,mask,b,hi,kh,i,j,hq,hkv,n,m,d,scale,radius,causal);
  if(s==-CUDART_INF)continue;
  double p=exp(s-maxs)/denom,dp=0;
  size_t kj=(b*hkv+kh)*m*d+j*d;
  size_t vj=(b*hkv+kh)*m*dv+j*dv;
  for(size_t z=0;z<dv;++z){
    dp+=dout[row*dv+z]*v[vj+z];
    atomicAdd(&dvg[vj+z],p*dout[row*dv+z]);
  }
  double ds=p*(dp-dot)*scale;
  for(size_t x=0;x<d;++x){
    dq[row*d+x]+=ds*k[kj+x];
    atomicAdd(&dk[kj+x],ds*q[row*d+x]);
  }
 }
}
static int valid(const double* q,const double* k,const double* v,
 size_t b,size_t hq,size_t hkv,size_t n,size_t m,size_t d,size_t dv,double scale){
 if(!q||!k||!v||!b||!hq||!hkv||hq%hkv||!n||!m||!d||!dv||
    !isfinite(scale)||scale<=0)return 0;
 if(b>SIZE_MAX/hq||b*hq>SIZE_MAX/n||b*hq*n>(size_t)2147483647)return 0;
 if(hq>65536||hkv>65536||n>65536||m>65536||d>65536||dv>65536)return 0;
 return 1;
}
extern "C" int rudy_mmbert_cuda_sdpa_f64(const double *q, const double *k, const double *v,
 const double *mask,size_t b,size_t hq,size_t hkv,size_t n,size_t m,
 size_t d,size_t dv,double scale,size_t radius,int causal,double *out,void *stream){
 if(!out||!valid(q,k,v,b,hq,hkv,n,m,d,dv,scale))return -1;
 size_t rows=b*hq*n;
 int blocks=(int)((rows+127)/128);
 rudy_forward_kernel<<<blocks,128,0,(cudaStream_t)stream>>>(
 q,k,v,mask,b,hq,hkv,n,m,d,dv,scale,radius,causal,out);
 return cudaPeekAtLastError()==cudaSuccess?0:-2;
}
extern "C" int rudy_mmbert_cuda_sdpa_backward_f64(const double *q,const double *k,
 const double *v,const double *mask,const double *dout,
 size_t b,size_t hq,size_t hkv,size_t n,size_t m,size_t d,size_t dv,
 double scale,size_t radius,int causal,double *dq,double *dk,double *dvg,
 void *stream){
 if(!dout||!dq||!dk||!dvg||!valid(q,k,v,b,hq,hkv,n,m,d,dv,scale))return -1;
 size_t rows=b*hq*n;
 rudy_backward_kernel<<<(int)((rows+127)/128),128,0,(cudaStream_t)stream>>>(
 q,k,v,mask,dout,b,hq,hkv,n,m,d,dv,scale,radius,causal,dq,dk,dvg);
 return cudaPeekAtLastError()==cudaSuccess?0:-2;
}
