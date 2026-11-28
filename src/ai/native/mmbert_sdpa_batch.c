#include "rudy/ai/native/mmbert_sdpa_batch.h"
#include "rudy/ai/native/tokenizer_sdpa_reference.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int good(size_t batch,size_t h,size_t kv,size_t n,size_t m,size_t d,size_t dv,
                double scale) {
    if (!batch||!h||!kv||h%kv||!n||!m||!d||!dv||!isfinite(scale)||scale<=0) return 0;
    size_t items[]={batch,h,kv,n,m,d,dv};
    size_t product=1;
    for(size_t i=0;i<7;i++){if(items[i]>SIZE_MAX/product)return 0; product*=items[i];}
    return n<=SIZE_MAX/m && n*m<=SIZE_MAX/sizeof(double);
}
static int make_mask(const double *mask,double *buf,size_t n,size_t m,
                     size_t radius,int causal) {
    for(size_t i=0;i<n;i++) for(size_t j=0;j<m;j++) {
        double a=mask?mask[i*m+j]:0.0;
        if((!isfinite(a)&&a!=-INFINITY))return -1;
        /* Right-aligned causal semantics for N<=M (incremental decoding). */
        size_t qi=(m>=n)?(m-n+i):i;
        if((causal && j>qi) || (radius && ((j>qi && j-qi>radius) ||
                                               (qi>j && qi-j>radius))))a=-INFINITY;
        buf[i*m+j]=a;
    }
    return 0;
}
static int run(const double *q,const double *k,const double *v,const double *mask,
               const double *dout,size_t batch,size_t h,size_t kv,size_t n,size_t m,
               size_t d,size_t dv,double scale,size_t radius,int causal,double *out,
               double *dq,double *dk,double *dvg) {
    if(!q||!k||!v||(!out&&!dout)||!good(batch,h,kv,n,m,d,dv,scale)||
       (dout && (!dq||!dk||!dvg)))return -1;
    double *work=malloc(n*m*sizeof(double));
    if(!work)return -1;
    int rc=make_mask(mask,work,n,m,radius,causal);
    if(!rc) for(size_t b=0;b<batch && !rc;b++) for(size_t hi=0;hi<h && !rc;hi++){
        size_t kh=hi/(h/kv);
        const double *qb=q+(b*h+hi)*n*d;
        const double *kb=k+(b*kv+kh)*m*d;
        const double *vb=v+(b*kv+kh)*m*dv;
        if(dout)rc=rudy_mmbert_sdpa_backward_f64(qb,kb,vb,work,
                     dout+(b*h+hi)*n*dv,n,m,d,dv,scale,
                     dq+(b*h+hi)*n*d,dk+(b*kv+kh)*m*d,dvg+(b*kv+kh)*m*dv);
        else rc=rudy_mmbert_sdpa_f64(qb,kb,vb,work,n,m,d,dv,scale,
                     out+(b*h+hi)*n*dv);
    }
    free(work);return rc;
}
int rudy_mmbert_sdpa_batched_f64(const double *q,const double *k,const double *v,
 const double *mask,size_t batch,size_t q_heads,size_t kv_heads,size_t n,size_t m,
 size_t d,size_t dv,double scale,size_t local_radius,int causal,double *out){
 return run(q,k,v,mask,NULL,batch,q_heads,kv_heads,n,m,d,dv,scale,local_radius,
            causal,out,NULL,NULL,NULL);
}
int rudy_mmbert_sdpa_batched_backward_f64(const double *q,const double *k,const double *v,
 const double *mask,const double *dout,size_t batch,size_t q_heads,size_t kv_heads,
 size_t n,size_t m,size_t d,size_t dv,double scale,size_t local_radius,int causal,
 double *dq,double *dk,double *dv_grad){
 return run(q,k,v,mask,dout,batch,q_heads,kv_heads,n,m,d,dv,scale,local_radius,
            causal,NULL,dq,dk,dv_grad);
}
