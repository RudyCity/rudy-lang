#ifndef RUDY_AI_NATIVE_MODEL_H
#define RUDY_AI_NATIVE_MODEL_H

#include "rudy/ai/native/tensor.h"
#include "rudy_tensor_mmap_adapter.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Real model binding structure holding mapped file and bound core tensors */
typedef struct RudyNativeModelBinding {
    char model_path[512];
    RudyNativeCapabilityStatus capability_status;
    RudyNativeTensorRegistry registry;
    RudyMappedFile mapped_file;

    // Bound Core Model Tensors
    RudyNativeTensorView token_embd_view;   // token_embd.weight
    RudyNativeTensorView output_view;       // output.weight (or tied token_embd.weight)
    RudyNativeTensorView output_norm_view;  // output_norm.weight (if present)

    bool has_tied_lm_head;
    uint64_t vocab_size;
    uint64_t embedding_dim;
    uint64_t layer_count;
    uint64_t head_count;
    uint64_t context_length;

    // Fail-closed flag: true only if required tensors are successfully bound
    bool is_tensor_bound;
} RudyNativeModelBinding;

/* Binds real model tensors from GGUF file. Fails closed if required tensors are missing. */
bool rudy_native_model_bind(const char* path, RudyNativeModelBinding* binding);

/* Unbinds model, unmaps file, and frees tensor registry */
void rudy_native_model_unbind(RudyNativeModelBinding* binding);

/* Checked embedding lookup for a given token ID from bound token_embd.weight */
bool rudy_native_lookup_embedding(const RudyNativeModelBinding* binding,
                                  uint64_t token_id,
                                  float* out_embedding,
                                  uint64_t embedding_dim);

/* Checked logit computation for candidate token ID using bound LM head / output weights */
bool rudy_native_compute_logit(const RudyNativeModelBinding* binding,
                               const float* hidden_state,
                               uint64_t candidate_token_id,
                               float* out_logit);

/* Audit verification: returns true if the binding uses real weights and not synthetic generators */
bool rudy_native_verify_not_synthetic(const RudyNativeModelBinding* binding);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_NATIVE_MODEL_H
