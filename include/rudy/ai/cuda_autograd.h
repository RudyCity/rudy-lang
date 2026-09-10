#ifndef RUDY_CUDA_AUTOGRAD_H
#define RUDY_CUDA_AUTOGRAD_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"

// Lifecycle & Device Query
bool cudaAutogradInit(void);
bool cudaAutogradIsAvailable(void);

// Device Memory Management
void* cudaAutogradAlloc(size_t bytes);
void cudaAutogradFree(void* ptr);
bool cudaAutogradMemcpyH2D(void* dst, const void* src, size_t bytes);
bool cudaAutogradMemcpyD2H(void* dst, const void* src, size_t bytes);
void cudaAutogradSync(void);

// Tensor Device Synchronization
bool cudaTensorEnsureGpuBuffer(ObjTensor* t);
bool cudaTensorSyncToHost(ObjTensor* t);
bool cudaTensorSyncToDevice(ObjTensor* t);

// High-Level GPU Autograd Neural Forward Operations
bool cudaLinearForward(ObjTensor* x, ObjTensor* w, ObjTensor* b, ObjTensor* out);
bool cudaRMSNormForward(ObjTensor* x, ObjTensor* gamma, ObjTensor* out, double eps);
bool cudaEmbeddingForward(ObjTensor* w, ObjTensor* indices, ObjTensor* out);

// High-Level GPU Autograd Neural Backward Operations
bool cudaLinearBackward(ObjTensor* x, ObjTensor* w, ObjTensor* dy,
                        ObjTensor* dx, ObjTensor* dw, ObjTensor* db);
bool cudaRMSNormBackward(ObjTensor* x, ObjTensor* gamma, ObjTensor* dy,
                         ObjTensor* dx, ObjTensor* dgamma, double eps);
bool cudaEmbeddingBackward(ObjTensor* dy, ObjTensor* indices, ObjTensor* dw);

// High-Level GPU In-Place Optimizer Step
bool cudaAdamWStep(ObjTensor* p, ObjTensor* g, ObjTensor* m, ObjTensor* v,
                   double lr, double beta1, double beta2, double eps,
                   double weight_decay, int64_t stepCount);

// Neural Layer GPU Forward Helpers (invoked by nnForwardExtra)
bool nnForwardGpuEmbedding(ObjTensor* W, ObjTensor* x, int64_t D, ObjTensor** outTensor);
bool nnForwardGpuRMSNorm(ObjTensor* x, ObjTensor* gamma, double eps, ObjTensor** outTensor);

#endif // RUDY_CUDA_AUTOGRAD_H
