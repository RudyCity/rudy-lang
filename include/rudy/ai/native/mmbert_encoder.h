#ifndef RUDY_AI_MMBERT_ENCODER_H
#define RUDY_AI_MMBERT_ENCODER_H
#include <stdint.h>
#include <stddef.h>
#include "rudy/ai/native/mmbert_safetensors.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Read-only original checkpoint; 22 ModernBERT layers, CPU F32 reference.
 * batch=1, length 1..512, mask entries 0|1, no all-padding.
 * out is [length,384]. Optional trace is [24,length,384] (embedding,
 * 22 post-layer intermediates, final LayerNorm).
 * Returns 0 success or negative reason; this is inference, not training.
 */
int32_t rudy_mmbert_encoder_forward_cpu_f32(const RudyMmBertModelOpaque* model,
 const uint32_t* input_ids,const uint32_t* attention_mask,size_t length,
 float* output,size_t output_capacity,float* trace,size_t trace_capacity);
/* Metadata-selected classifier head, e.g. "heads.sunguard__verdict".
 * Caller supplies output capacity; out_count receives class dimension.
 */
int32_t rudy_mmbert_head_logits_cpu_f32(const RudyMmBertModelOpaque* model,
 const char* head,const float* hidden,const uint32_t* attention_mask,size_t length,
 float* output,size_t output_capacity,size_t* out_count);
#ifdef __cplusplus
}
#endif
#endif
