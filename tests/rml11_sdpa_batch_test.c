#include "rudy/ai/native/mmbert_sdpa_batch.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(void){
    /* B=2, Hq=2, Hkv=1, N=M=3, D=Dv=2. */
    double q[24],k[12],v[12],y[24],dy[24],dq[24]={0},dk[12]={0},dv[12]={0};
    for(int i=0;i<24;i++){q[i]=0.2*(i%7)-0.5;dy[i]=0.1*(i%5)-0.2;}
    for(int i=0;i<12;i++){k[i]=0.15*(i%6)-0.25;v[i]=0.1*(i%5)-0.3;}
    double mask[]={0,0,-INFINITY,0,0,0,0,0,0};
    double s=0.7071067811865476;
    if(rudy_mmbert_sdpa_batched_f64(q,k,v,mask,2,2,1,3,3,2,2,s,1,1,y)) return 1;
    if(rudy_mmbert_sdpa_batched_backward_f64(q,k,v,mask,dy,2,2,1,3,3,2,2,s,1,1,dq,dk,dv))return 2;
    /* Finite differences on representative shared K, shared V and Q. */
    double eps=1e-6;
    for(int kind=0;kind<3;kind++){
        double *a=kind==0?q:kind==1?k:v;
        double *grad=kind==0?dq:kind==1?dk:dv;
        int count=kind==0?24:12;
        for(int t=0;t<count;t++){
            a[t]+=eps;double plus[24];
            if(rudy_mmbert_sdpa_batched_f64(q,k,v,mask,2,2,1,3,3,2,2,s,1,1,plus))return 3;
            a[t]-=2*eps;double minus[24];
            if(rudy_mmbert_sdpa_batched_f64(q,k,v,mask,2,2,1,3,3,2,2,s,1,1,minus))return 4;
            a[t]+=eps;double numeric=0;
            for(int i=0;i<24;i++) numeric+=(plus[i]-minus[i])*dy[i]/(2*eps);
            if(fabs(numeric-grad[t])>1e-8){fprintf(stderr,"grad %d %d: %g vs %g\n",kind,t,grad[t],numeric);return 5;}
        }
    }
    if(!rudy_mmbert_sdpa_batched_f64(q,k,v,mask,2,3,2,3,3,2,2,s,0,0,y))return 6;
    puts("RML11 4D grouped-head CPU F64 Q/K/V finite-difference PASS");
    return 0;
}
