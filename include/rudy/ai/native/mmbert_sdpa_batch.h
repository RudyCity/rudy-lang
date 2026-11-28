#ifndef RUDY_MMBERT_SDPA_BATCH_H
#define RUDY_MMBERT_SDPA_BATCH_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* CPU F64 reference; Q [B,Hq,N,D], K [B,Hkv,M,D], V [B,Hkv,M,Dv].
 * Supports grouped-query attention Hq divisible by Hkv.
 * Additive mask can be NULL or [N,M] shared by all batches and heads.
 * local_radius=0 means global; causal=1 disallows j>i when M==N.
 * Fully masked attention rows produce zero; all shapes must be nonzero.
 * Output [B,Hq,N,Dv]. Gradients are accumulated, not overwritten.
 */
int rudy_mmbert_sdpa_batched_f64(const double *q,const double *k,const double *v,
 const double *mask,size_t batch,size_t q_heads,size_t kv_heads,size_t n,size_t m,
 size_t d,size_t dv,double scale,size_t local_radius,int causal,double *out);
int rudy_mmbert_sdpa_batched_backward_f64(const double *q,const double *k,const double *v,
 const double *mask,const double *dout,size_t batch,size_t q_heads,size_t kv_heads,
 size_t n,size_t m,size_t d,size_t dv,double scale,size_t local_radius,int causal,
 double *dq,double *dk,double *dv_grad);
#ifdef __cplusplus
}
#endif
#endif
