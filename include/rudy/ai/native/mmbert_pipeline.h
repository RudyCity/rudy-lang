#ifndef RUDY_AI_MMBERT_PIPELINE_H
#define RUDY_AI_MMBERT_PIPELINE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Minimal native text -> token IDs -> 22-layer CPU forward -> classifier.
 * All model assets are immutable and pinned; no Python/Transformers runtime.
 * Caller owns pipeline; do not concurrently use/free a pipeline.
 * 0 is success; negative status is fail closed.
 */
typedef struct RudyMmBertPipeline RudyMmBertPipeline;
RudyMmBertPipeline* rudy_mmbert_pipeline_load(
 const char* tokenizer_json,const char* tokenizer_sha256,
 const char* model_safetensors,const char* model_sha256);
void rudy_mmbert_pipeline_free(RudyMmBertPipeline* pipeline);
/* Output can hold up to 64 classifier logits.
 * out_token_count and out_logits_count are set on success only.
 * head_name is an exact model tensor base, e.g. heads.sunguard__verdict.
 */
int32_t rudy_mmbert_pipeline_predict(
 RudyMmBertPipeline* pipeline,const uint8_t* utf8,size_t text_bytes,
 const char* head_name,float* out_logits,size_t logits_capacity,
 size_t* out_token_count,size_t* out_logits_count);
#ifdef __cplusplus
}
#endif
#endif
