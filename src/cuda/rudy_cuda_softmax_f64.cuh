// Rudy Lang — isolated F64 CUDA row-wise softmax primitives.
//
// Included once by src/cuda/rudy_cuda_ext.cu after rudy_cuda_common.cuh.
// Input/output may be host or CUDA pointers. The bridge handles staging.
// Rows of length up to 8192 use a 256-thread shared-memory reduction.
// Backward ACCUMULATES into dX, matching Rudy's reverse-mode DAG contract.
// No dependence on cublas/cuDNN, no Python training.
//
// "Fully masked" rows (all -INF) are defined to output zero probabilities.
// Model-level masking gate must ensure such rows are never used to claim
// normal softmax behavior without explicit attention_mask semantics.
#ifndef RUDY_CUDA_SOFTMAX_F64_CUH
#define RUDY_CUDA_SOFTMAX_F64_CUH

__global__ static void rudy_softmax_row_f64_forward(
    const double* x, double* y, int rows, int cols) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int t = (int)threadIdx.x;
    __shared__ double shared[256];
    double m = -1.7976931348623157e308;
    for (int col=t; col<cols; col+=(int)blockDim.x) {
        double v=x[(size_t)row*(size_t)cols+(size_t)col];
        m=fmax(m,v);
    }
    shared[t]=m;
    __syncthreads();
    for (int stride=(int)blockDim.x/2; stride>0; stride/=2) {
        if (t<stride) shared[t]=fmax(shared[t],shared[t+stride]);
        __syncthreads();
    }
    m=shared[0];
    if (!isfinite(m)) {
        for (int col=t;col<cols;col+=(int)blockDim.x)
            y[(size_t)row*(size_t)cols+(size_t)col]=0.0;
        return;
    }
    double local=0.0;
    for (int col=t;col<cols;col+=(int)blockDim.x) {
        const size_t idx=(size_t)row*(size_t)cols+(size_t)col;
        double v=exp(x[idx]-m);
        y[idx]=v;
        local+=v;
    }
    shared[t]=local;
    __syncthreads();
    for (int stride=(int)blockDim.x/2;stride>0;stride/=2) {
        if (t<stride) shared[t]+=shared[t+stride];
        __syncthreads();
    }
    double inv=shared[0]>0.0 ? 1.0/shared[0] : 0.0;
    for (int col=t;col<cols;col+=(int)blockDim.x)
        y[(size_t)row*(size_t)cols+(size_t)col]*=inv;
}
__global__ static void rudy_softmax_row_f64_backward(
    const double* y,const double* grad_y,double* grad_x,
    int rows,int cols) {
    const int row=(int)blockIdx.x;
    if (row>=rows)return;
    const int t=(int)threadIdx.x;
    __shared__ double shared[256];
    double local=0.0;
    for(int col=t;col<cols;col+=(int)blockDim.x) {
        const size_t idx=(size_t)row*(size_t)cols+(size_t)col;
        local+=grad_y[idx]*y[idx];
    }
    shared[t]=local;
    __syncthreads();
    for(int stride=(int)blockDim.x/2;stride>0;stride/=2) {
        if(t<stride)shared[t]+=shared[t+stride];
        __syncthreads();
    }
    const double dot=shared[0];
    for(int col=t;col<cols;col+=(int)blockDim.x) {
        const size_t idx=(size_t)row*(size_t)cols+(size_t)col;
        grad_x[idx]+=y[idx]*(grad_y[idx]-dot);
    }
}

extern "C" RUDY_CUDA_EXPORT int rudy_cuda_softmax_rows_forward_f64(
    const double* X,double* Y,int rows,int cols) {
    if(!X||!Y||rows<=0||cols<=0||rows>1048576||cols>1048576)return 0;
    const size_t bytes=(size_t)rows*(size_t)cols*sizeof(double);
    bool stage_x=false,stage_y=false;
    double *dev_x=(double*)X,*dev_y=Y;
    if(!is_cuda_device_ptr(X)) {
        if(cudaMalloc((void**)&dev_x,bytes)!=cudaSuccess)return 0;
        stage_x=true;
        if(cudaMemcpy(dev_x,X,bytes,cudaMemcpyHostToDevice)!=cudaSuccess){
            cudaFree(dev_x);return 0;
        }
    }
    if(!is_cuda_device_ptr(Y)) {
        if(cudaMalloc((void**)&dev_y,bytes)!=cudaSuccess){
            if(stage_x)cudaFree(dev_x);return 0;
        }
        stage_y=true;
    }
    rudy_softmax_row_f64_forward<<<rows,256>>>(dev_x,dev_y,rows,cols);
    bool ok=(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
    if(ok && stage_y)
        ok=(cudaMemcpy(Y,dev_y,bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
    if(stage_x)cudaFree(dev_x);
    if(stage_y)cudaFree(dev_y);
    return ok ? 1:0;
}

extern "C" RUDY_CUDA_EXPORT int rudy_cuda_softmax_rows_backward_f64(
    const double* Y,const double* GradY,double* GradX,int rows,int cols) {
    if(!Y||!GradY||!GradX||rows<=0||cols<=0||rows>1048576||cols>1048576)return 0;
    const size_t bytes=(size_t)rows*(size_t)cols*sizeof(double);
    bool stage_y=false,stage_gy=false,stage_gx=false;
    double *dev_y=(double*)Y,*dev_gy=(double*)GradY,*dev_gx=GradX;
    if(!is_cuda_device_ptr(Y)) {
        if(cudaMalloc((void**)&dev_y,bytes)!=cudaSuccess)return 0;
        stage_y=true;
        if(cudaMemcpy(dev_y,Y,bytes,cudaMemcpyHostToDevice)!=cudaSuccess)
            goto rudy_softmax_backward_fail;
    }
    if(!is_cuda_device_ptr(GradY)) {
        if(cudaMalloc((void**)&dev_gy,bytes)!=cudaSuccess)goto rudy_softmax_backward_fail;
        stage_gy=true;
        if(cudaMemcpy(dev_gy,GradY,bytes,cudaMemcpyHostToDevice)!=cudaSuccess)
            goto rudy_softmax_backward_fail;
    }
    if(!is_cuda_device_ptr(GradX)) {
        if(cudaMalloc((void**)&dev_gx,bytes)!=cudaSuccess)goto rudy_softmax_backward_fail;
        stage_gx=true;
        if(cudaMemcpy(dev_gx,GradX,bytes,cudaMemcpyHostToDevice)!=cudaSuccess)
            goto rudy_softmax_backward_fail;
    }
    rudy_softmax_row_f64_backward<<<rows,256>>>(dev_y,dev_gy,dev_gx,rows,cols);
    {
        bool ok=(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
        if(ok&&stage_gx)
            ok=(cudaMemcpy(GradX,dev_gx,bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
        if(stage_y)cudaFree(dev_y);
        if(stage_gy)cudaFree(dev_gy);
        if(stage_gx)cudaFree(dev_gx);
        return ok?1:0;
    }
rudy_softmax_backward_fail:
    if(stage_y)cudaFree(dev_y);
    if(stage_gy)cudaFree(dev_gy);
    if(stage_gx)cudaFree(dev_gx);
    return 0;
}
#endif
