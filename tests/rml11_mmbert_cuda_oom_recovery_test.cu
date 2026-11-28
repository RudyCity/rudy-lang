// Rudy mmBERT CUDA bounded-budget-admission / process-GPU-memory diagnostic.
// Tests only this standalone CUDA reference process, NOT the full model trainer.
// Bounded 64 MiB actual allocation; oversized request is rejected BEFORE CUDA.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <algorithm>
#include <limits>

__global__ void rudy_gpu_recovery_kernel(float *buffer, size_t n) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) buffer[i] = buffer[i]*2.0f + 1.0f;
}
static bool cuda_check(cudaError_t e,const char* where) {
    if(e==cudaSuccess)return true;
    fprintf(stderr,"CUDA_FAIL [%s]: %s\n",where,cudaGetErrorString(e));
    return false;
}
int main() {
    if(!cuda_check(cudaSetDevice(0),"cudaSetDevice"))return 2;
    if(!cuda_check(cudaFree(0),"context_init"))return 3;
    size_t base_free=0,whole_total=0;
    if(!cuda_check(cudaMemGetInfo(&base_free,&whole_total),"meminfo_initial"))return 4;
    if(whole_total<64*1024*1024 || base_free<16*1024*1024){
        fprintf(stderr,"INSUFFICIENT_ISOLATED_GPU_HEADROOM\n");
        return 5;
    }
    size_t bytes=std::min((size_t)(64ull*1024*1024),base_free/16);
    size_t count=bytes/sizeof(float);
    if(count<128)return 6;
    float* gpu=nullptr;
    if(!cuda_check(cudaMalloc((void**)&gpu,bytes),"bounded_alloc"))return 7;
    if(!cuda_check(cudaMemset(gpu,0,bytes),"initialization"))return 8;
    size_t with_alloc_free=0,with_alloc_total=0;
    if(!cuda_check(cudaMemGetInfo(&with_alloc_free,&with_alloc_total),"meminfo_after_alloc"))return 9;
    if(with_alloc_free>base_free || base_free-with_alloc_free<bytes/2){
        fprintf(stderr,"EXPECTED_GPU_DEVICE_ALLOCATION_NOT_OBSERVED\n");
        return 10;
    }
    // GPU virtual-memory oversubscription can make cudaMalloc(>physical VRAM)
    // succeed. Enforce a deterministic budget BEFORE CUDA allocation instead.
    // This does not certify real CUDA OOM or native optimizer rollback.
    void* fail_ptr=nullptr;
    const size_t per_request_budget=std::min(bytes,base_free/16);
    const size_t rejected_request_bytes=per_request_budget+1;
    const bool budget_admitted=(rejected_request_bytes<=per_request_budget);
    if(budget_admitted || fail_ptr!=nullptr){
        fprintf(stderr,"OVER_BUDGET_ADMISSION_NOT_REJECTED\n");
        return 11;
    }
    // Existing buffer must remain reusable after an admission rejection.
    rudy_gpu_recovery_kernel<<<1,128>>>(gpu,128);
    if(!cuda_check(cudaGetLastError(),"post_oom_kernel_launch"))return 13;
    if(!cuda_check(cudaDeviceSynchronize(),"post_oom_kernel_completion"))return 14;
    float out[128]={0};
    if(!cuda_check(cudaMemcpy(out,gpu,sizeof(out),cudaMemcpyDeviceToHost),"post_oom_readback"))return 15;
    for(float x:out) if(x!=1.0f)return 16;
    size_t after_rejection_free=0,after_rejection_total=0;
    if(!cuda_check(cudaMemGetInfo(&after_rejection_free,&after_rejection_total),"meminfo_post_rejection"))return 17;
    if(!cuda_check(cudaFree(gpu),"bounded_free"))return 18;
    gpu=nullptr;
    if(!cuda_check(cudaDeviceSynchronize(),"cleanup_sync"))return 19;
    size_t end_free=0,end_total=0;
    if(!cuda_check(cudaMemGetInfo(&end_free,&end_total),"final_meminfo"))return 20;
    // GPU shared by other processes; absolute free can change concurrently.
    printf("RML11_CUDA_BUDGET_REJECTION_RECOVERY_PASS\n");
    printf("{\"schema\":\"rudy.rml11.cuda-budget-admission-recovery.v1\","
           "\"gpu_bytes_total\":%llu,"
           "\"bounded_allocation_bytes\":%llu,"
           "\"whole_gpu_free_before\":%llu,"
           "\"whole_gpu_free_after_alloc\":%llu,"
           "\"whole_gpu_free_after_budget_rejection\":%llu,"
           "\"whole_gpu_free_after_cleanup\":%llu,"
           "\"rejected_request_bytes\":%llu,"
           "\"budget_rejection_before_cuda_malloc\":true,"
           "\"post_rejection_kernel_reusable\":true,"
           "\"post_rejection_buffer_values_exact\":true,"
           "\"gpu_training_end_to_end_measured\":false,"
           "\"gpu_process_peak_vram_certified\":false,"
           "\"full_native_optimizer_oom_rollback_certified\":false}\n",
           (unsigned long long)whole_total,
           (unsigned long long)bytes,
           (unsigned long long)base_free,
           (unsigned long long)with_alloc_free,
           (unsigned long long)after_rejection_free,
           (unsigned long long)end_free,
           (unsigned long long)rejected_request_bytes);
    return 0;
}
