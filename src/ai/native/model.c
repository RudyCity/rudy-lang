#include "rudy/ai/native/model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool rudy_native_model_bind(const char* path, RudyNativeModelBinding* binding) {
    if (!path || !path[0] || !binding) return false;
    memset(binding, 0, sizeof(*binding));
    strncpy(binding->model_path, path, sizeof(binding->model_path) - 1);
    binding->capability_status = RUDY_NATIVE_CAP_METADATA_ONLY;

    // 1. Build immutable tensor registry
    if (!rudy_native_tensor_registry_load(path, &binding->registry)) {
        return false; // Fail closed on unparseable / corrupted GGUF
    }

    // 2. Map model file to memory
    if (!rudy_mapped_file_open(&binding->mapped_file, path)) {
        rudy_native_tensor_registry_free(&binding->registry);
        return false; // Fail closed on file open / mmap failure
    }

    // 3. Bind token embedding tensor (strictly required)
    if (!rudy_native_tensor_view_create(&binding->registry,
                                        binding->mapped_file.address,
                                        (size_t)binding->mapped_file.size,
                                        "token_embd.weight",
                                        &binding->token_embd_view)) {
        rudy_native_model_unbind(binding);
        return false; // Fail closed: missing token embedding tensor
    }

    if (binding->token_embd_view.desc->n_dims < 2) {
        rudy_native_model_unbind(binding);
        return false; // Fail closed: malformed embedding tensor rank
    }

    binding->embedding_dim = binding->token_embd_view.desc->dims[0];
    binding->vocab_size = binding->token_embd_view.desc->dims[1];

    if (binding->embedding_dim == 0 || binding->vocab_size == 0) {
        rudy_native_model_unbind(binding);
        return false;
    }

    // 4. Bind LM head / output projection tensor
    if (rudy_native_tensor_view_create(&binding->registry,
                                       binding->mapped_file.address,
                                       (size_t)binding->mapped_file.size,
                                       "output.weight",
                                       &binding->output_view)) {
        binding->has_tied_lm_head = false;
    } else {
        // Tied LM head architecture: output projection shares token_embd.weight
        binding->output_view = binding->token_embd_view;
        binding->has_tied_lm_head = true;
    }

    // 5. Bind final output normalization tensor if present
    rudy_native_tensor_view_create(&binding->registry,
                                   binding->mapped_file.address,
                                   (size_t)binding->mapped_file.size,
                                   "output_norm.weight",
                                   &binding->output_norm_view);

    // 6. Transition status to tensor_bound
    binding->is_tensor_bound = true;
    binding->capability_status = RUDY_NATIVE_CAP_TENSOR_BOUND;
    return true;
}

void rudy_native_model_unbind(RudyNativeModelBinding* binding) {
    if (!binding) return;
    if (binding->mapped_file.open) {
        rudy_mapped_file_close(&binding->mapped_file);
    }
    rudy_native_tensor_registry_free(&binding->registry);
    memset(binding, 0, sizeof(*binding));
    binding->capability_status = RUDY_NATIVE_CAP_METADATA_ONLY;
}

bool rudy_native_lookup_embedding(const RudyNativeModelBinding* binding,
                                  uint64_t token_id,
                                  float* out_embedding,
                                  uint64_t embedding_dim) {
    if (!binding || !binding->is_tensor_bound || !out_embedding) return false;
    if (token_id >= binding->vocab_size) return false;
    if (embedding_dim != binding->embedding_dim) return false;

    const void* row_ptr = NULL;
    size_t row_bytes = 0;
    if (!rudy_native_tensor_view_row(&binding->token_embd_view, token_id, &row_ptr, &row_bytes)) {
        return false;
    }

    if (binding->token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q4_K ||
        binding->token_embd_view.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K) {
        if (embedding_dim > SIZE_MAX) return false;
        return rudy_native_tensor_view_dequantize_row_f32(
            &binding->token_embd_view, token_id, out_embedding, (size_t)embedding_dim);
    }
    return rudy_native_dequantize_row_f32(binding->token_embd_view.desc->quant_type,
                                          row_ptr,
                                          out_embedding,
                                          embedding_dim);
}

bool rudy_native_compute_logit(const RudyNativeModelBinding* binding,
                               const float* hidden_state,
                               uint64_t candidate_token_id,
                               float* out_logit) {
    if (!binding || !binding->is_tensor_bound || !hidden_state || !out_logit) return false;
    if (candidate_token_id >= binding->vocab_size) return false;

    const void* row_ptr = NULL;
    size_t row_bytes = 0;
    if (!rudy_native_tensor_view_row(&binding->output_view, candidate_token_id, &row_ptr, &row_bytes)) {
        return false;
    }

    if (binding->output_view.desc->quant_type == RUDY_NATIVE_QUANT_Q4_K ||
        binding->output_view.desc->quant_type == RUDY_NATIVE_QUANT_Q6_K) {
        if (binding->embedding_dim > SIZE_MAX) return false;
        return rudy_native_tensor_view_row_dot_f32(
            &binding->output_view, candidate_token_id, hidden_state,
            (size_t)binding->embedding_dim, out_logit);
    }
    return rudy_native_row_dot_f32(binding->output_view.desc->quant_type,
                                   row_ptr,
                                   hidden_state,
                                   binding->embedding_dim,
                                   out_logit);
}

bool rudy_native_verify_not_synthetic(const RudyNativeModelBinding* binding) {
    if (!binding) return false;
    if (!binding->is_tensor_bound) return false;
    if (binding->capability_status == RUDY_NATIVE_CAP_METADATA_ONLY) return false;
    if (!binding->token_embd_view.is_valid || !binding->token_embd_view.data_ptr) return false;
    if (!binding->output_view.is_valid || !binding->output_view.data_ptr) return false;
    if (binding->mapped_file.address == NULL || binding->mapped_file.size == 0) return false;
    return true;
}
