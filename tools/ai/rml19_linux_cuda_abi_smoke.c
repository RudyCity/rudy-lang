/* RML19 Linux CUDA dynamic loader ABI smoke shim. NOT CUDA.
 * Simulates host ABI. Test executable only, never production library.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdlib.h>
int rudy_mmbert_cuda_attn_forward_host_f32(
    const float *qkv,const uint32_t *mask,size_t n,int layer,
    float *out,size_t *peak,size_t *delta) {
   if (!qkv||!mask||!out||!n||n>512||layer>21) return -1;
   for(size_t i=0;i<n;++i)
      for(size_t j=0;j<384;++j)
         out[i*384+j]=qkv[i*1152+j]+1.0f;
   if(getenv("RUDY_LINUX_SHIM_INJECT_NAN"))out[0]=NAN;
   if(peak)*peak=8192;
   if(delta)*delta=1024;
   return 0;
}
int rudy_mmbert_cuda_attn_backward_host_f32(
    const float *qkv,const uint32_t *mask,const float *dout,size_t n,
    int layer,float *dqkv,size_t *peak,size_t *delta){
   if(!qkv||!mask||!dout||!dqkv||!n||n>512||layer>21) return -1;
   for(size_t i=0;i<n*1152;++i)dqkv[i]=2.0f;
   if(peak)*peak=16384;
   if(delta)*delta=2048;
   return 0;
}
