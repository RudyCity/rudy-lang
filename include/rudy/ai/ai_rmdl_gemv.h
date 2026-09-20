#ifndef RUDY_AI_RMDL_GEMV_H
#define RUDY_AI_RMDL_GEMV_H

#include "rudy/common.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include <stdint.h>
#include <stdbool.h>

void rmdlRMSNorm(const float* in, const float* weight, float* out, int64_t dim, float eps);
void rmdlApplyRoPE(float* q, float* k, int64_t pos, int64_t headDim, int64_t ropeDim,
                   int32_t nHeads, int32_t nKvHeads, float theta);

void rmdlDispatchGemv(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim);
void rmdlDispatchGemvMasked(const float* in, ObjTensor* t, float* out, int64_t inDim, int64_t outDim, const uint8_t* rowMask);

// Block GEMV kernels
void rmdlGemvQ8_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ8_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask);
void rmdlGemvQ4_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ4_0_Masked(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim, const uint8_t* rowMask);
float rmdlVecDot(const float* a, const float* b, int64_t n);
void rmdlVecAddScaled(float* dst, const float* src, float scale, int64_t n);
void rmdlGemvQ3_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ2_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ1_58_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ1_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ05_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvQ025_0(const float* x, const void* weightBlocks, float* y, int64_t inDim, int64_t outDim);

void rmdlGemvInt4(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvTernary(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvInt2(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);
void rmdlGemvSubBit(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim, uint32_t flags);
void rmdlGemvFp16(const float* x, const uint16_t* raw, float* y, int64_t inDim, int64_t outDim);
void rmdlGemv1Bit(const float* x, const uint8_t* raw, float scale, float* y, int64_t inDim, int64_t outDim);

// CUDA GPU Acceleration
bool rmdlCudaIsAvailable(void);
bool rmdlTensorUploadToGpu(ObjTensor* t);
void rmdlCudaUploadSync(void);
void rmdlCudaFreeWeights(void* devPtr);

// Resident-device grouped GEMV path: activations stay in VRAM between calls.
// One host upload per shared input (norm_buf, gate_buf, attn_out_buf),
// then N weight matrices stream through the same stream with one sync.
// Returns false when the new DLL symbols are unavailable (old rudy_cuda.dll).
bool rmdlCudaResidentAvailable(void);
bool rmdlCudaGroupGemv(const float* h_x, int64_t inDim,
                        ObjTensor** weights, float** h_outs,
                        int64_t* outDims, const uint8_t** masks, int n);
bool rmdlCudaFfnQ4(const float* h_norm, ObjTensor* wGate, ObjTensor* wUp, ObjTensor* wDown,
                   float* h_out, int64_t inDim, int64_t ffnDim, float dendAlpha);

// 100% Resident VRAM Pipeline (Zero Intermediate CPU-GPU Syncs)
bool rmdlCudaFullResidentAvailable(void);
bool rmdlCudaFullResidentInit(int n_layers, int max_seq_len, int dim,
                              int n_heads, int n_kv_heads, int head_dim, int kv_dim,
                              int rope_dim, int ffn_dim, int vocab_size,
                              float norm_eps, float rope_theta, float scale_res, float scale_embd, float scale_lmhead);
void rmdlCudaFullResidentFree(void);
void rmdlCudaFullResidentClearKv(void);
bool rmdlCudaFullResidentUploadLayerNorms(int layer, const float* h_attn_norm, const float* h_ffn_norm,
                                          const float* h_q_norm, const float* h_k_norm);
bool rmdlCudaFullResidentUploadOutNorm(const float* h_out_norm);
bool rmdlCudaFullResidentStageH(const float* h_embd);
bool rmdlCudaFullResidentDequantEmbd(const void* d_embd, int64_t tokenId);
bool rmdlCudaFullResidentForwardLayer(int layer, int pos,
                                      const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
                                      const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
                                      int is_out_q4, int is_down_q4);
bool rmdlCudaFullResidentForwardFinish(const void* d_lmhead, int is_q4, float* h_logits);
bool rmdlCudaFullResidentRegisterLayer(int layer,
                                      const void* d_wQ, const void* d_wK, const void* d_wV, const void* d_wOut,
                                      const void* d_wGate, const void* d_wUp, const void* d_wDown, float dendAlpha,
                                      int is_out_q4, int is_down_q4);
bool rmdlCudaFullResidentRegisterHead(const void* d_lmhead, int is_lmhead_q4, const void* d_embd, int is_embd_q8);
bool rmdlCudaFullResidentForwardToken(int64_t tokenId, int pos, float* outLogits);
bool rmdlCudaFullResidentPrefillSequence(const int64_t* tokenIds, int count, int startPos, float* outLogits);
float* rmdlCudaFullResidentGetPinnedLogits(void);
void rmdlCudaFullResidentSetPassiveActive(float neuron_thresh, uint64_t skip_mask, int skip_interval, int early_exit);


void dequantize1DToFloat(ObjTensor* t, float* out, int64_t maxCount);
void rmdlDequantizeEmbeddingRow(ObjTensor* emb, int64_t tokenId, float* out, int64_t dim);

#endif /* RUDY_AI_RMDL_GEMV_H */
