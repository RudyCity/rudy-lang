#ifndef RUDY_AI_MMBERT_SAFETENSORS_H
#define RUDY_AI_MMBERT_SAFETENSORS_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct RudyMmBertModelOpaque RudyMmBertModelOpaque;
/* Read-only pinned memory-map. Caller must keep handle alive while using a tensor pointer. */
RudyMmBertModelOpaque* rudy_mmbert_model_load(const char* safetensors, const char* sha256);
void rudy_mmbert_model_free(RudyMmBertModelOpaque* model);
/* dtype 1=F32, 2=BF16, 3=F16. Borrowed pointer valid until model_free. */
int32_t rudy_mmbert_model_tensor(const RudyMmBertModelOpaque* model,const char* tensor_name,
 const uint8_t** data,size_t* bytes,size_t* shape,size_t shape_capacity,
 size_t* rank,uint32_t* dtype);
/* Exact F32 embedding gather [sequence,384] from pinned model; not a full encoder. */
int32_t rudy_mmbert_embedding_gather(const RudyMmBertModelOpaque* model,
 const uint32_t* input_ids,size_t length,float* output,size_t output_capacity);
#ifdef __cplusplus
}
#endif
#endif
