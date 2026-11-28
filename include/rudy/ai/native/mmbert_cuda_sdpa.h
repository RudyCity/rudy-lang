#ifndef RUDY_MM_BERT_CUDA_SDPA_H
#define RUDY_MM_BERT_CUDA_SDPA_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* F64 GPU reference, device-resident tensors. Shape Q=[B,Hq,N,D],
 * K=[B,Hkv,M,D], V=[B,Hkv,M,Dv]. Hq must divide evenly by Hkv.
 * Mask is device pointer [N,M] additive, or NULL. Fully masked rows
 * return zeros. local_radius=0 is global. Caller owns all allocations.
 * All outputs/grads are device pointers; dQ/dK/dV ACCUMULATE, caller
 * initializes before invocation. Asynchronous in supplied CUDA stream
 * (NULL default). Only forward/backward reference, not optimized/fused.
 */
int rudy_mmbert_cuda_sdpa_f64(const double *q, const double *k, const double *v,
 const double *mask, size_t batch,size_t hq,size_t hkv,size_t n,size_t m,
 size_t d,size_t dv,double scale,size_t radius,int causal,double *out,void *stream);
int rudy_mmbert_cuda_sdpa_backward_f64(const double *q,const double *k,
 const double *v,const double *mask,const double *dout,
 size_t batch,size_t hq,size_t hkv,size_t n,size_t m,size_t d,size_t dv,
 double scale,size_t radius,int causal,double *dq,double *dk,double *dv_grad,
 void *stream);
#ifdef __cplusplus
}
#endif
#endif
