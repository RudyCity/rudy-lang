#include "rudy/ai/native/tokenizer_sdpa_reference.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
static int near(double a,double b,double tol){return fabs(a-b)<tol;}
int main(void){
    const double q[]={0.2,-0.4,0.3,0.5},k[]={0.1,0.8,-0.2,0.6,0.4,-0.1},
                 v[]={0.1,0.2,-0.3,0.6,0.7,-0.4},mask[]={0,0,-INFINITY,0,0,0},
                 dy[]={0.3,-0.2,-0.5,0.8};
    double out[4],dq[4]={0},dk[6]={0},dv[6]={0};
    if(rudy_mmbert_sdpa_f64(q,k,v,mask,2,3,2,2,0.7071067811865476,out)) return 1;
    if(rudy_mmbert_sdpa_backward_f64(q,k,v,mask,dy,2,3,2,2,0.7071067811865476,dq,dk,dv)) return 2;
    double qq[4];memcpy(qq,q,sizeof(q));double ep=1e-6;
    for(int t=0;t<4;t++){
        qq[t]+=ep;double plus[4];rudy_mmbert_sdpa_f64(qq,k,v,mask,2,3,2,2,0.7071067811865476,plus);
        qq[t]-=2*ep;double minus[4];rudy_mmbert_sdpa_f64(qq,k,v,mask,2,3,2,2,0.7071067811865476,minus);
        qq[t]+=ep;double g=0;for(int i=0;i<4;i++)g+=(plus[i]-minus[i])*dy[i]/(2*ep);
        if(!near(g,dq[t],1e-8)) return 3;
    }
    double kk[6];memcpy(kk,k,sizeof(k));
    for(int t=0;t<6;t++){
        kk[t]+=ep;double plus[4];rudy_mmbert_sdpa_f64(q,kk,v,mask,2,3,2,2,0.7071067811865476,plus);
        kk[t]-=2*ep;double minus[4];rudy_mmbert_sdpa_f64(q,kk,v,mask,2,3,2,2,0.7071067811865476,minus);
        kk[t]+=ep;double g=0;for(int i=0;i<4;i++)g+=(plus[i]-minus[i])*dy[i]/(2*ep);
        if(!near(g,dk[t],1e-8)) return 4;
    }
    double vv[6];memcpy(vv,v,sizeof(v));
    for(int t=0;t<6;t++){
        vv[t]+=ep;double plus[4];rudy_mmbert_sdpa_f64(q,k,vv,mask,2,3,2,2,0.7071067811865476,plus);
        vv[t]-=2*ep;double minus[4];rudy_mmbert_sdpa_f64(q,k,vv,mask,2,3,2,2,0.7071067811865476,minus);
        vv[t]+=ep;double g=0;for(int i=0;i<4;i++)g+=(plus[i]-minus[i])*dy[i]/(2*ep);
        if(!near(g,dv[t],1e-8)) return 5;
    }
    double blocked[]={-INFINITY,-INFINITY,-INFINITY,0,0,0};
    if(rudy_mmbert_sdpa_f64(q,k,v,blocked,2,3,2,2,1,out) || out[0] || out[1]) return 6;
    double bad[]={NAN,0,0,0,0,0};
    if(!rudy_mmbert_sdpa_f64(q,k,v,bad,2,3,2,2,1,out)) return 7;
    if(!rudy_mmbert_sdpa_f64(q,k,v,mask,0,3,2,2,1,out)) return 8;
    puts("RML10 SDPA F64 CPU reference: Q/K/V finite difference, masks, invalid shapes PASS");
    return 0;
}
