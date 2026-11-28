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
bool cudaAutogradMemcpyD2D(void* dst, const void* src, size_t bytes);
bool cudaAutogradMemset(void* dptr, int value, size_t bytes);
void cudaAutogradSync(void);

// Tensor Device Synchronization
bool cudaTensorEnsureGpuBuffer(ObjTensor* t);
bool cudaTensorSyncToHost(ObjTensor* t);
bool cudaTensorSyncToDevice(ObjTensor* t);
bool cudaTranspose(ObjTensor* in, ObjTensor* out);

// High-Level GPU Autograd Neural Forward Operations
bool cudaLinearForward(ObjTensor* x, ObjTensor* w, ObjTensor* b, ObjTensor* out);
bool cudaRMSNormForward(ObjTensor* x, ObjTensor* gamma, ObjTensor* out, double eps);
bool cudaEmbeddingForward(ObjTensor* w, ObjTensor* indices, ObjTensor* out);
bool cudaLayerNormForward(ObjTensor* x, ObjTensor* gamma, ObjTensor* beta, ObjTensor* out, double eps);
bool cudaActivationForward(ObjTensor* x, ObjTensor* out, int act_type);
bool cudaCrossEntropyForward(ObjTensor* x, ObjTensor* target, ObjTensor* loss);
bool cudaRoPEForward(ObjTensor* x, ObjTensor* cos_tab, ObjTensor* sin_tab, ObjTensor* out, int batches, int seq_len, int num_heads, int head_dim);

// High-Level GPU Autograd Neural Backward Operations
bool cudaLinearBackward(ObjTensor* x, ObjTensor* w, ObjTensor* dy,
                        ObjTensor* dx, ObjTensor* dw, ObjTensor* db);
bool cudaRMSNormBackward(ObjTensor* x, ObjTensor* gamma, ObjTensor* dy,
                         ObjTensor* dx, ObjTensor* dgamma, double eps);
bool cudaEmbeddingBackward(ObjTensor* dy, ObjTensor* indices, ObjTensor* dw);
bool cudaLayerNormBackward(ObjTensor* x, ObjTensor* gamma, ObjTensor* dy,
                          ObjTensor* dx, ObjTensor* dgamma, ObjTensor* dbeta, double eps);
bool cudaActivationBackward(ObjTensor* x, ObjTensor* dy, ObjTensor* dx, int act_type);
bool cudaCrossEntropyBackward(ObjTensor* x, ObjTensor* target, ObjTensor* grad_loss, ObjTensor* dx);

// High-Level GPU In-Place Optimizer Step
bool cudaAdamWStep(ObjTensor* p, ObjTensor* g, ObjTensor* m, ObjTensor* v,
                   double lr, double beta1, double beta2, double eps,
                   double weight_decay, int64_t stepCount);
bool cudaSGDStep(ObjTensor* p, ObjTensor* g, ObjTensor* v,
                 double lr, double momentum, double weight_decay, bool has_v);

// Neural Layer GPU Forward Helpers (invoked by nnForwardExtra)
bool nnForwardGpuEmbedding(ObjTensor* W, ObjTensor* x, int64_t D, ObjTensor** outTensor);
bool nnForwardGpuRMSNorm(ObjTensor* x, ObjTensor* gamma, double eps, ObjTensor** outTensor);
bool nnForwardGpuLayerNorm(ObjTensor* x, ObjTensor* gamma, ObjTensor* beta, double eps, ObjTensor** outTensor);
bool nnForwardGpuCrossEntropy(ObjTensor* logits, ObjTensor* target, ObjTensor** outLoss);

// Scaled Dot-Product Attention (SDPA) & FlashAttention-2
bool cudaSDPAForward(ObjTensor* q, ObjTensor* k, ObjTensor* v, ObjTensor* mask, ObjTensor* out, double scale, bool is_causal);
bool cudaFlashAttention2Forward(ObjTensor* q, ObjTensor* k, ObjTensor* v, ObjTensor* out, bool is_causal);

// Huber Loss Forward & Backward
bool cudaHuberLossForward(ObjTensor* pred, ObjTensor* target, ObjTensor* loss, double delta);
bool cudaHuberLossBackward(ObjTensor* pred, ObjTensor* target, ObjTensor* grad_loss, ObjTensor* dx, double delta);

// Elementwise Math & Binary Kernels
bool cudaSoftmaxRowsForward(ObjTensor* in, ObjTensor* out);
bool cudaSoftmaxRowsBackward(ObjTensor* y, ObjTensor* dy, ObjTensor* dx);
bool cudaElemMathForward(ObjTensor* in, ObjTensor* out, int op_code, double scalar_param);
bool cudaElemBinaryForward(ObjTensor* a, ObjTensor* b, ObjTensor* out, int op_code);
bool cudaNormForward(ObjTensor* in, double* out_val, double p);

// Fused Optimizer & Automatic Mixed Precision (AMP)
bool cudaFusedAdamWStep(ObjList* params, ObjList* grads, ObjList* m_list, ObjList* v_list,
                       double lr, double beta1, double beta2, double eps, double weight_decay, int64_t stepCount);
Value torchCudaAmpGradScalerNative(int argCount, Value* args);
Value torchCudaAmpAutocastNative(int argCount, Value* args);

#endif // RUDY_CUDA_AUTOGRAD_H

/* P2-2c residency pin: opt-in residency auto-pin (RUDY_CUDA_RESIDENT).
 * No-op unless the env var is set; pins host tensors to persistent
 * device mirrors so repeated CUDA ops skip per-call staging. */
void cudaAutogradResidentPin1(ObjTensor* t);
void cudaAutogradResidentPin2(ObjTensor* a, ObjTensor* b);
void cudaAutogradResidentPin3(ObjTensor* a, ObjTensor* b, ObjTensor* c);
void cudaAutogradResidentPin4(ObjTensor* a, ObjTensor* b, ObjTensor* c, ObjTensor* d);
/* P2-2d: RoPE forward from device-resident cos/sin tables (raw device pointers). */
bool cudaRoPERawForward(ObjTensor* x, const void* cosDev, const void* sinDev,
                        ObjTensor* out, int batches, int seq_len, int num_heads, int head_dim);
/* P2-2d: account non-ObjTensor device buffers (RoPE table cache) in the budget. */
void cudaAutogradResidencyAdoptExternal(size_t bytes);
void cudaAutogradResidencyReleaseExternal(size_t bytes);
/* P2-2d: true when RUDY_CUDA_RESIDENT opted in. */
bool cudaAutogradResidencyEnabled(void);

