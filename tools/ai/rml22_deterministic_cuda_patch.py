"""Replace nondeterministic atomic K/V CUDA FP32 backward with deterministic pairwise scratch.
Each gradient destination is written by exactly one GPU thread, fixed token order.
No global state and no PyTorch runtime.
"""
from pathlib import Path
p=Path('src/cuda/rudy_mmbert_sdpa_f32.cu')
s=p.read_text()
start=s.index('__global__ static void backward_kernel(')
end=s.index('\nstatic int run(',start)
replacement=r'''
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
'''
s=s[:start]+replacement+s[end:]
old='    float *dqkv=0,*doutbuf=0,*dresult=0;'
assert s.count(old)==1
s=s.replace(old,'    float *dqkv=0,*doutbuf=0,*dresult=0,*dprob=0,*dscore=0;')
old='    if(dout)ALLOC(doutbuf,output_bytes);'
assert s.count(old)==1
s=s.replace(old,'    if(dout){ALLOC(doutbuf,output_bytes);ALLOC(dprob,n*n*NH*sizeof(float));ALLOC(dscore,n*n*NH*sizeof(float));}')
old='    if(dout)backward_kernel<<<(n*NH+63)/64,64>>>(dqkv,dmask,doutbuf,(int)n,layer%3==0,dresult);'
assert s.count(old)==1
s=s.replace(old,'''    if(dout){
        backward_weights_kernel<<<(n*NH+63)/64,64>>>(
            dqkv,dmask,doutbuf,(int)n,layer%3==0,dprob,dscore);
        CHECK(cudaGetLastError());
        backward_kernel<<<(n*NH+63)/64,64>>>(
            dqkv,doutbuf,(int)n,dprob,dscore,dresult);
    }''')
old='done:\n    if(doutbuf)cudaFree(doutbuf);'
assert s.count(old)==1
s=s.replace(old,'done:\n    if(dscore)cudaFree(dscore);\n    if(dprob)cudaFree(dprob);\n    if(doutbuf)cudaFree(doutbuf);')
p.write_text(s)
print('RML22_DETERMINISTIC_TWO_PASS_CUDA_BACKWARD_ADDED')
