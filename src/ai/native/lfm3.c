#include "rudy/ai/native/lfm3.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define RUDY_FSEEK64 _fseeki64
#define RUDY_FTELL64 _ftelli64
#else
#define RUDY_FSEEK64 fseeko
#define RUDY_FTELL64 ftello
#endif

#define GGUF_MAGIC_LE UINT32_C(0x46554747) // "GGUF"

/* Topology queries */
RudyLFM3LayerType rudy_lfm3_expected_layer_type(uint32_t layer_idx) {
    if (layer_idx >= RUDY_LFM3_LAYER_COUNT) {
        return RUDY_LFM3_LAYER_UNKNOWN;
    }
    if (layer_idx == 0 || (layer_idx % 2 == 1)) {
        return RUDY_LFM3_LAYER_CONV;
    }
    if (layer_idx % 4 == 0) {
        return RUDY_LFM3_LAYER_ATTN_SWA;
    }
    return RUDY_LFM3_LAYER_ATTN_GLOBAL;
}

bool rudy_lfm3_is_conv_layer(uint32_t layer_idx) {
    return layer_idx < RUDY_LFM3_LAYER_COUNT && (layer_idx == 0 || (layer_idx % 2 == 1));
}

bool rudy_lfm3_is_attn_layer(uint32_t layer_idx) {
    return layer_idx < RUDY_LFM3_LAYER_COUNT && (layer_idx > 0 && (layer_idx % 2 == 0));
}

bool rudy_lfm3_is_swa_layer(uint32_t layer_idx) {
    return layer_idx < RUDY_LFM3_LAYER_COUNT && (layer_idx > 0 && (layer_idx % 4 == 0));
}

const char* rudy_lfm3_layer_type_name(RudyLFM3LayerType type) {
    switch (type) {
        case RUDY_LFM3_LAYER_CONV:        return "conv";
        case RUDY_LFM3_LAYER_ATTN_GLOBAL: return "attn_global";
        case RUDY_LFM3_LAYER_ATTN_SWA:    return "attn_swa";
        default:                          return "unknown";
    }
}

void rudy_lfm3_descriptor_init(RudyLFM3ModelDescriptor* desc) {
    if (!desc) return;
    /* P0-C1: Safe on arbitrary uninitialized memory (stack/heap/garbage).
     * Never inspect indeterminate fields before zeroing.
     * Caller MUST explicitly call rudy_lfm3_descriptor_free prior to re-init if loaded. */
    memset(desc, 0, sizeof(*desc));
    desc->lifecycle_state = RUDY_LFM3_STATE_INITIALIZED;
}

void rudy_lfm3_descriptor_free(RudyLFM3ModelDescriptor* desc) {
    if (!desc) return;
    /* P0-C1: Only unbind if descriptor was legitimately in LOADED state or active during load */
    if (desc->lifecycle_state == RUDY_LFM3_STATE_LOADED ||
        ((desc->lifecycle_state == RUDY_LFM3_STATE_INITIALIZED || desc->lifecycle_state == RUDY_LFM3_STATE_FREED) &&
         desc->base.mapped_file.open)) {
        rudy_native_model_unbind(&desc->base);
    }
    memset(desc, 0, sizeof(*desc));
    desc->lifecycle_state = RUDY_LFM3_STATE_FREED;
}

bool rudy_lfm3_descriptor_reload(const char* path, RudyLFM3ModelDescriptor* desc) {
    if (!path || !path[0] || !desc) return false;
    return rudy_lfm3_descriptor_load(path, desc);
}

/* Bounded memory buffer cursor for zero-TOCTOU GGUF parsing directly from mmap */
typedef struct RudyBufferReader {
    const uint8_t* data;
    size_t size;
    size_t pos;
} RudyBufferReader;

static inline bool buf_read(RudyBufferReader* r, void* dst, size_t len) {
    if (!r || !dst || r->pos + len > r->size || r->pos + len < r->pos) return false;
    memcpy(dst, r->data + r->pos, len);
    r->pos += len;
    return true;
}

static inline bool buf_skip(RudyBufferReader* r, size_t len) {
    if (!r || r->pos + len > r->size || r->pos + len < r->pos) return false;
    r->pos += len;
    return true;
}

static inline bool buf_read_u32(RudyBufferReader* r, uint32_t* val) {
    return buf_read(r, val, sizeof(uint32_t));
}

static inline bool buf_read_u64(RudyBufferReader* r, uint64_t* val) {
    return buf_read(r, val, sizeof(uint64_t));
}

static inline bool buf_read_text_str(RudyBufferReader* r, char* out, size_t cap) {
    uint64_t len = 0;
    if (!buf_read_u64(r, &len) || !out || cap == 0) return false;
    if (len > (uint64_t)(r->size - r->pos)) return false;
    size_t take = len < (uint64_t)(cap - 1) ? (size_t)len : cap - 1;
    if (take && !buf_read(r, out, take)) return false;
    out[take] = '\0';
    return buf_skip(r, (size_t)(len - take));
}

/* Checked integer parser with negative check and 32-bit overflow guards */
static bool buf_read_checked_u32(RudyBufferReader* r, uint32_t vtype, uint32_t* out_val) {
    if (!r || !out_val) return false;
    if (vtype == 4) { /* UINT32 */
        return buf_read_u32(r, out_val);
    } else if (vtype == 5) { /* INT32 */
        int32_t s = 0;
        if (!buf_read(r, &s, sizeof(int32_t))) return false;
        if (s < 0) return false;
        *out_val = (uint32_t)s;
        return true;
    } else if (vtype == 10) { /* UINT64 */
        uint64_t val = 0;
        if (!buf_read_u64(r, &val)) return false;
        if (val > (uint64_t)UINT32_MAX) return false;
        *out_val = (uint32_t)val;
        return true;
    } else if (vtype == 11) { /* INT64 */
        int64_t s = 0;
        if (!buf_read(r, &s, sizeof(int64_t))) return false;
        if (s < 0 || s > (int64_t)UINT32_MAX) return false;
        *out_val = (uint32_t)s;
        return true;
    }
    return false;
}

static bool buf_read_checked_u64(RudyBufferReader* r, uint32_t vtype, uint64_t* out_val) {
    if (!r || !out_val) return false;
    if (vtype == 4) { /* UINT32 */
        uint32_t u = 0;
        if (!buf_read_u32(r, &u)) return false;
        *out_val = (uint64_t)u;
        return true;
    } else if (vtype == 5) { /* INT32 */
        int32_t s = 0;
        if (!buf_read(r, &s, sizeof(int32_t))) return false;
        if (s < 0) return false;
        *out_val = (uint64_t)s;
        return true;
    } else if (vtype == 10) { /* UINT64 */
        return buf_read_u64(r, out_val);
    } else if (vtype == 11) { /* INT64 */
        int64_t s = 0;
        if (!buf_read(r, &s, sizeof(int64_t))) return false;
        if (s < 0) return false;
        *out_val = (uint64_t)s;
        return true;
    }
    return false;
}

/* Checked float parser with isfinite and positive bounds verification (P0-B1) */
static bool buf_read_checked_f32(RudyBufferReader* r, uint32_t vtype, float* out_val) {
    if (!r || !out_val) return false;
    if (vtype == 6) { /* FLOAT32 */
        float f = 0.0f;
        if (!buf_read(r, &f, sizeof(float))) return false;
        if (!isfinite(f) || f <= 0.0f) return false;
        *out_val = f;
        return true;
    } else if (vtype == 12) { /* FLOAT64 */
        double d = 0.0;
        if (!buf_read(r, &d, sizeof(double))) return false;
        if (!isfinite(d) || d <= 0.0 || d > 3.402823466e+38) return false;
        *out_val = (float)d;
        return true;
    }
    return false;
}

static unsigned scalar_size(uint32_t type) {
    switch (type) {
        case 0: /* u8 */
        case 1: /* i8 */
        case 7: /* bool */
            return 1;
        case 2: /* u16 */
        case 3: /* i16 */
            return 2;
        case 4: /* u32 */
        case 5: /* i32 */
        case 6: /* f32 */
            return 4;
        case 10: /* u64 */
        case 11: /* i64 */
        case 12: /* f64 */
            return 8;
        default:
            return 0;
    }
}

static bool buf_skip_gguf_value(RudyBufferReader* r, uint32_t type, int depth) {
    if (depth > 8) return false;
    unsigned sz = scalar_size(type);
    if (sz) return buf_skip(r, sz);

    if (type == 8) { /* string */
        uint64_t len = 0;
        return buf_read_u64(r, &len) && buf_skip(r, (size_t)len);
    }
    if (type == 9) { /* array */
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!buf_read_u32(r, &elem_type) || !buf_read_u64(r, &count) || count > UINT64_C(10000000)) {
            return false;
        }
        unsigned each = scalar_size(elem_type);
        if (each) {
            if (count > (r->size - r->pos) / each) return false;
            return buf_skip(r, (size_t)(count * each));
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!buf_skip_gguf_value(r, elem_type, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

bool rudy_lfm3_parse_metadata_buffer(const void* buf, size_t size, RudyLFM3ModelDescriptor* desc) {
    if (!buf || size < 32 || !desc) return false;

    RudyBufferReader r = { (const uint8_t*)buf, size, 0 };

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;

    if (!buf_read_u32(&r, &magic) || magic != GGUF_MAGIC_LE ||
        !buf_read_u32(&r, &version) || version < 2 || version > 3 ||
        !buf_read_u64(&r, &tensor_count) || !buf_read_u64(&r, &metadata_count)) {
        return false;
    }

    char key_buf[256];
    bool name_seen = false;
    bool block_count_seen = false;
    bool context_len_seen = false;
    bool embedding_len_seen = false;
    bool ffn_len_seen = false;
    bool head_count_seen = false;
    bool head_count_kv_seen = false;
    bool key_length_seen = false;
    bool value_length_seen = false;
    bool rope_dim_seen = false;
    bool sliding_window_seen = false;
    bool pattern_seen = false;
    bool shortconv_l_cache_seen = false;
    bool rope_freq_base_seen = false;
    bool rope_freq_base_swa_seen = false;
    bool rms_eps_seen = false;
    bool tokenizer_model_seen = false;
    bool tokenizer_pre_seen = false;
    bool bos_seen = false;
    bool eos_seen = false;
    bool pad_seen = false;
    bool add_bos_seen = false;
    bool add_eos_seen = false;

    for (uint64_t i = 0; i < metadata_count; ++i) {
        uint32_t vtype = 0;
        if (!buf_read_text_str(&r, key_buf, sizeof(key_buf)) || !buf_read_u32(&r, &vtype)) {
            return false;
        }

        if (strcmp(key_buf, "general.name") == 0 && vtype == 8) {
            if (!buf_read_text_str(&r, desc->model_name, sizeof(desc->model_name))) return false;
            name_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.block_count") == 0) {
            if (!buf_read_checked_u32(&r, vtype, &desc->block_count)) return false;
            block_count_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.context_length") == 0) {
            if (!buf_read_checked_u64(&r, vtype, &desc->context_length)) return false;
            context_len_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.embedding_length") == 0) {
            if (!buf_read_checked_u64(&r, vtype, &desc->embedding_length)) return false;
            embedding_len_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.feed_forward_length") == 0) {
            if (!buf_read_checked_u64(&r, vtype, &desc->feed_forward_length)) return false;
            ffn_len_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.head_count") == 0) {
            if (!buf_read_checked_u32(&r, vtype, &desc->head_count)) return false;
            head_count_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.head_count_kv") == 0 && vtype == 9) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!buf_read_u32(&r, &elem_type) || !buf_read_u64(&r, &count) || count != RUDY_LFM3_LAYER_COUNT) {
                return false;
            }
            /* P1-B2: GGUF element type validation (must be INT32=5 or UINT32=4) */
            if (elem_type != 4 && elem_type != 5) {
                return false;
            }
            for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
                uint32_t hkv = 0;
                if (elem_type == 4) {
                    if (!buf_read_u32(&r, &hkv)) return false;
                } else {
                    int32_t s = 0;
                    if (!buf_read(&r, &s, sizeof(int32_t)) || s < 0) return false;
                    hkv = (uint32_t)s;
                }
                uint32_t expected = rudy_lfm3_is_attn_layer(l) ? 4 : 0;
                if (hkv != expected) {
                    return false;
                }
            }
            desc->head_count_kv_attn = 4;
            head_count_kv_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.key_length") == 0) {
            /* P1-B4: parse explicit key_length separately from rope_dim */
            if (!buf_read_checked_u32(&r, vtype, &desc->head_dim)) return false;
            key_length_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.value_length") == 0) {
            /* P1-B4: parse explicit value_length */
            if (!buf_read_checked_u32(&r, vtype, &desc->value_length)) return false;
            value_length_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.rope.dimension_count") == 0) {
            /* P1-B4: parse explicit rope.dimension_count */
            if (!buf_read_checked_u32(&r, vtype, &desc->rope_dim)) return false;
            rope_dim_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.sliding_window") == 0) {
            if (!buf_read_checked_u32(&r, vtype, &desc->sliding_window)) return false;
            sliding_window_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.sliding_window_pattern") == 0 && vtype == 9) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!buf_read_u32(&r, &elem_type) || !buf_read_u64(&r, &count) || count != RUDY_LFM3_LAYER_COUNT) {
                return false;
            }
            /* P1-B2: GGUF element type validation (must be BOOL=7 or UINT8=0) */
            if (elem_type != 7 && elem_type != 0) {
                return false;
            }
            for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
                uint8_t pat = 0;
                if (!buf_read(&r, &pat, 1)) return false;
                uint8_t expected = rudy_lfm3_is_swa_layer(l) ? 1 : 0;
                if (pat != expected) {
                    return false;
                }
            }
            pattern_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.shortconv.l_cache") == 0) {
            if (!buf_read_checked_u32(&r, vtype, &desc->shortconv_l_cache)) return false;
            shortconv_l_cache_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.rope.freq_base") == 0) {
            /* P0-B1: finite and positive bounds check */
            if (!buf_read_checked_f32(&r, vtype, &desc->rope_freq_base)) return false;
            rope_freq_base_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.rope.freq_base_swa") == 0) {
            /* P0-B1: finite and positive bounds check */
            if (!buf_read_checked_f32(&r, vtype, &desc->rope_freq_base_swa)) return false;
            rope_freq_base_swa_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.layer_norm_rms_epsilon") == 0) {
            /* P0-B1: finite and positive bounds check */
            if (!buf_read_checked_f32(&r, vtype, &desc->layer_norm_rms_epsilon)) return false;
            rms_eps_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.model") == 0 && vtype == 8) {
            if (!buf_read_text_str(&r, desc->tokenizer_model, sizeof(desc->tokenizer_model))) return false;
            tokenizer_model_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.pre") == 0 && vtype == 8) {
            if (!buf_read_text_str(&r, desc->tokenizer_pre, sizeof(desc->tokenizer_pre))) return false;
            tokenizer_pre_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.bos_token_id") == 0) {
            uint64_t val = 0;
            if (!buf_read_checked_u64(&r, vtype, &val)) return false;
            desc->bos_token_id = (int64_t)val;
            bos_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.eos_token_id") == 0) {
            uint64_t val = 0;
            if (!buf_read_checked_u64(&r, vtype, &val)) return false;
            desc->eos_token_id = (int64_t)val;
            eos_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.padding_token_id") == 0) {
            uint64_t val = 0;
            if (!buf_read_checked_u64(&r, vtype, &val)) return false;
            desc->pad_token_id = (int64_t)val;
            pad_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.add_bos_token") == 0 && vtype == 7) {
            uint8_t b = 0;
            if (!buf_read(&r, &b, 1)) return false;
            desc->add_bos_token = (b != 0);
            add_bos_seen = true;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.add_eos_token") == 0 && vtype == 7) {
            uint8_t b = 0;
            if (!buf_read(&r, &b, 1)) return false;
            desc->add_eos_token = (b != 0);
            add_eos_seen = true;
            continue;
        }

        /* Skip unhandled / bulky metadata keys (e.g. tokenizer token arrays) safely */
        if (!buf_skip_gguf_value(&r, vtype, 0)) {
            return false;
        }
    }

    return (name_seen && block_count_seen && context_len_seen && embedding_len_seen &&
            ffn_len_seen && head_count_seen && head_count_kv_seen && key_length_seen &&
            value_length_seen && rope_dim_seen && sliding_window_seen && pattern_seen &&
            shortconv_l_cache_seen && rope_freq_base_seen && rope_freq_base_swa_seen &&
            rms_eps_seen && tokenizer_model_seen && tokenizer_pre_seen &&
            bos_seen && eos_seen && pad_seen && add_bos_seen && add_eos_seen);
}

static bool bind_tensor(const RudyNativeTensorRegistry* reg,
                        const void* base,
                        size_t total_size,
                        const char* name,
                        uint32_t expected_ndim,
                        const uint64_t* expected_dims,
                        uint32_t allowed_quant_mask,
                        RudyNativeTensorView* out_view) {
    if (!reg || !base || !name || !out_view) return false;
    if (!rudy_native_tensor_view_create(reg, base, total_size, name, out_view)) {
        return false;
    }
    const RudyNativeTensorDesc* d = out_view->desc;
    if (!d || d->n_dims != expected_ndim) {
        return false;
    }
    for (uint32_t i = 0; i < expected_ndim; ++i) {
        if (d->dims[i] != expected_dims[i]) {
            return false;
        }
    }
    /* P2-B6 safe bit shift guard: quant_type must be < 32 before shifting 1U */
    if (d->quant_type >= 32 || ((1U << d->quant_type) & allowed_quant_mask) == 0) {
        return false;
    }
    return true;
}

bool rudy_lfm3_descriptor_load(const char* path, RudyLFM3ModelDescriptor* desc) {
    if (!path || !path[0] || !desc) return false;

    /* P0-C1 lifecycle contract: caller must initialize descriptor prior to load.
     * Checked reload: safely clean up existing model if currently active. */
    if (desc->lifecycle_state == RUDY_LFM3_STATE_LOADED) {
        rudy_lfm3_descriptor_free(desc);
    } else if (desc->lifecycle_state != RUDY_LFM3_STATE_INITIALIZED &&
               desc->lifecycle_state != RUDY_LFM3_STATE_FREED) {
        /* Reject uninitialized or corrupted descriptor (fail closed) */
        return false;
    }

    /* 1. Bind canonical model base (mmap, embedding view, LM head) */
    if (!rudy_native_model_bind(path, &desc->base)) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }

    /* 2. Strict architecture check */
    if (strcmp(desc->base.registry.architecture, RUDY_LFM3_ARCH_NAME) != 0) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }

    /* 3. Strict tensor inventory count */
    if (desc->base.registry.count != RUDY_LFM3_TOTAL_TENSORS) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }

    /* 4. Parse canonical GGUF metadata directly from mapped buffer (P2-B6 zero-TOCTOU) */
    if (!rudy_lfm3_parse_metadata_buffer(desc->base.mapped_file.address,
                                        (size_t)desc->base.mapped_file.size,
                                        desc)) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }

    /* 5. Non-layer tensor verification */
    /* Tied LM head check */
    if (!desc->base.has_tied_lm_head) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }
    if (desc->base.embedding_dim != RUDY_LFM3_EMBEDDING_DIM ||
        desc->base.vocab_size != RUDY_LFM3_VOCAB_SIZE) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }
    /* Tied token embeddings: immutable Q6_K for legacy Q4_K_M and Q6_K,
     * Q8_0 for official high-precision variant. Other formats fail closed. */
    if (desc->base.token_embd_view.desc->quant_type != RUDY_NATIVE_QUANT_Q6_K &&
        desc->base.token_embd_view.desc->quant_type != RUDY_NATIVE_QUANT_Q8_0) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }
    /* Output norm: [2048], F32 */
    if (!desc->base.output_norm_view.is_valid ||
        desc->base.output_norm_view.desc->n_dims != 1 ||
        desc->base.output_norm_view.desc->dims[0] != RUDY_LFM3_EMBEDDING_DIM ||
        desc->base.output_norm_view.desc->quant_type != RUDY_NATIVE_QUANT_F32) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }
    /* RoPE freqs: [64], F32 */
    uint64_t rope_dims[1] = { 64 };
    if (!bind_tensor(&desc->base.registry,
                     desc->base.mapped_file.address,
                     (size_t)desc->base.mapped_file.size,
                     "rope_freqs.weight",
                     1, rope_dims,
                     (1U << RUDY_NATIVE_QUANT_F32),
                     &desc->rope_freqs_view)) {
        rudy_lfm3_descriptor_free(desc);
        return false;
    }

    /* 6. Layer tensor mapping and validation */
    const void* base_addr = desc->base.mapped_file.address;
    size_t map_sz = (size_t)desc->base.mapped_file.size;
    const RudyNativeTensorRegistry* reg = &desc->base.registry;

    uint32_t quant_f32_mask = (1U << RUDY_NATIVE_QUANT_F32);
    const uint32_t quant_any_supported_matrix_mask =
        (1U << RUDY_NATIVE_QUANT_Q4_K) |
        (1U << RUDY_NATIVE_QUANT_Q6_K) |
        (1U << RUDY_NATIVE_QUANT_Q8_0);
    uint32_t quant_q4k_mask = quant_any_supported_matrix_mask;
    uint32_t quant_q4k_or_q6k_mask = quant_any_supported_matrix_mask;

    uint64_t d2048[1] = { 2048 };
    uint64_t d128[1]  = { 128 };
    uint64_t d_in_proj[2]  = { 2048, 6144 };
    uint64_t d_conv[2]     = { 7, 2048 };
    uint64_t d_out_proj[2] = { 2048, 2048 };
    uint64_t d_ffn_up[2]   = { 2048, 7680 };
    uint64_t d_ffn_down[2] = { 7680, 2048 };
    uint64_t d_attn_q[2]   = { 2048, 2048 };
    uint64_t d_attn_kv[2]  = { 2048, 512 };
    uint64_t d_attn_gate[2] = { 2048, 16 };
    uint64_t d_attn_out[2]  = { 2048, 2048 };

    char name[128];
    for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
        RudyLFM3LayerDescriptor* ld = &desc->layers[l];
        ld->layer_idx = l;
        ld->type = rudy_lfm3_expected_layer_type(l);

        if (ld->type == RUDY_LFM3_LAYER_CONV) {
            RudyLFM3ConvLayerWeights* c = &ld->conv;
            c->layer_idx = l;

            snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &c->attn_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.shortconv.in_proj.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_in_proj, quant_q4k_mask, &c->shortconv_in_proj)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.shortconv.conv.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_conv, quant_f32_mask, &c->shortconv_conv)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.shortconv.out_proj.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_out_proj, quant_q4k_mask, &c->shortconv_out_proj)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &c->post_attention_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &c->ffn_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_up, quant_q4k_mask, &c->ffn_gate)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_up, quant_q4k_mask, &c->ffn_up)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_down, quant_q4k_or_q6k_mask, &c->ffn_down)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.post_ffw_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &c->post_ffw_norm)) goto fail;

            c->is_valid = true;
            ld->is_valid = true;
            desc->conv_layer_count++;
        } else {
            RudyLFM3AttnLayerWeights* a = &ld->attn;
            a->layer_idx = l;
            a->type = ld->type;

            snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &a->attn_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_attn_q, quant_q4k_mask, &a->attn_q)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d128, quant_f32_mask, &a->attn_q_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_attn_kv, quant_q4k_mask, &a->attn_k)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d128, quant_f32_mask, &a->attn_k_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_attn_kv, quant_q4k_or_q6k_mask, &a->attn_v)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_gate.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_attn_gate, quant_q4k_mask, &a->attn_gate)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_attn_out, quant_q4k_mask, &a->attn_output)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.post_attention_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &a->post_attention_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &a->ffn_norm)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_up, quant_q4k_mask, &a->ffn_gate)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_up, quant_q4k_mask, &a->ffn_up)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 2, d_ffn_down, quant_q4k_or_q6k_mask, &a->ffn_down)) goto fail;

            snprintf(name, sizeof(name), "blk.%u.post_ffw_norm.weight", l);
            if (!bind_tensor(reg, base_addr, map_sz, name, 1, d2048, quant_f32_mask, &a->post_ffw_norm)) goto fail;

            a->is_valid = true;
            ld->is_valid = true;
            desc->attn_layer_count++;
            if (ld->type == RUDY_LFM3_LAYER_ATTN_SWA) {
                desc->swa_layer_count++;
            } else {
                desc->global_attn_layer_count++;
            }
        }
    }

    /* 7. Quantization inventory census across all 287 descriptors */
    desc->total_tensor_count = reg->count;
    desc->q4_k_tensor_count = 0;
    desc->q6_k_tensor_count = 0;
    desc->q8_0_tensor_count = 0;
    desc->f32_tensor_count = 0;
    for (size_t i = 0; i < reg->count; ++i) {
        uint32_t qt = reg->descriptors[i].quant_type;
        if (qt == RUDY_NATIVE_QUANT_Q4_K) desc->q4_k_tensor_count++;
        else if (qt == RUDY_NATIVE_QUANT_Q6_K) desc->q6_k_tensor_count++;
        else if (qt == RUDY_NATIVE_QUANT_Q8_0) desc->q8_0_tensor_count++;
        else if (qt == RUDY_NATIVE_QUANT_F32) desc->f32_tensor_count++;
    }

    /* 8. Final strict validation pass */
    if (!rudy_lfm3_descriptor_validate(desc)) {
        goto fail;
    }

    desc->is_fully_validated = true;
    desc->lifecycle_state = RUDY_LFM3_STATE_LOADED;
    return true;

fail:
    rudy_lfm3_descriptor_free(desc);
    return false;
}

bool rudy_lfm3_validate_metadata(const RudyLFM3ModelDescriptor* desc) {
    if (!desc) return false;
    if (desc->block_count != RUDY_LFM3_LAYER_COUNT) return false;
    if (desc->context_length != RUDY_LFM3_CONTEXT_LENGTH) return false;
    if (desc->embedding_length != RUDY_LFM3_EMBEDDING_DIM) return false;
    if (desc->feed_forward_length != RUDY_LFM3_FFN_DIM) return false;
    if (desc->head_count != RUDY_LFM3_HEAD_COUNT) return false;
    if (desc->head_count_kv_attn != RUDY_LFM3_HEAD_COUNT_KV) return false;
    if (desc->head_dim != RUDY_LFM3_HEAD_DIM) return false;
    if (desc->value_length != RUDY_LFM3_VALUE_LEN) return false;
    if (desc->rope_dim != RUDY_LFM3_ROPE_DIM) return false;
    if (desc->head_dim != desc->rope_dim) return false;
    if (desc->head_dim != desc->value_length) return false;
    if (desc->sliding_window != RUDY_LFM3_SLIDING_WINDOW) return false;
    if (desc->shortconv_l_cache != RUDY_LFM3_SHORTCONV_L_CACHE) return false;

    /* P0-B1: finite and positive bounds check with inverted NaN trap defense */
    if (!isfinite(desc->rope_freq_base) || desc->rope_freq_base <= 0.0f) return false;
    if (!isfinite(desc->rope_freq_base_swa) || desc->rope_freq_base_swa <= 0.0f) return false;
    if (!isfinite(desc->layer_norm_rms_epsilon) || desc->layer_norm_rms_epsilon <= 0.0f) return false;

    if (!(fabsf(desc->rope_freq_base - RUDY_LFM3_ROPE_FREQ_BASE) <= 1.0f)) return false;
    if (!(fabsf(desc->rope_freq_base_swa - RUDY_LFM3_ROPE_FREQ_BASE_SWA) <= 1.0f)) return false;
    if (!(fabsf(desc->layer_norm_rms_epsilon - RUDY_LFM3_RMS_EPS) <= 1e-6f)) return false;

    if (strcmp(desc->tokenizer_model, RUDY_LFM3_TOKENIZER_MODEL) != 0) return false;
    if (strcmp(desc->tokenizer_pre, RUDY_LFM3_TOKENIZER_PRE) != 0) return false;
    if (desc->bos_token_id != RUDY_LFM3_BOS_TOKEN_ID) return false;
    if (desc->eos_token_id != RUDY_LFM3_EOS_TOKEN_ID) return false;
    if (desc->pad_token_id != RUDY_LFM3_PAD_TOKEN_ID) return false;
    if (desc->add_bos_token != false) return false;
    if (desc->add_eos_token != false) return false;

    return true;
}

bool rudy_lfm3_validate_inventory(const RudyLFM3ModelDescriptor* desc) {
    if (!desc) return false;
    if (desc->total_tensor_count != RUDY_LFM3_TOTAL_TENSORS) return false;
    if (desc->conv_layer_count != RUDY_LFM3_CONV_LAYER_COUNT) return false;
    if (desc->attn_layer_count != RUDY_LFM3_ATTN_LAYER_COUNT) return false;
    if (desc->swa_layer_count != RUDY_LFM3_SWA_LAYER_COUNT) return false;
    if (desc->global_attn_layer_count != RUDY_LFM3_GLOBAL_ATTN_LAYER_COUNT) return false;

    /* Exact quantization whitelists (133 F32 norms/conv/rope tensors).
     * Reject arbitrary hybrid mixtures even when the matrix operations can
     * decode every constituent tensor. No silent capability widening. */
    if (desc->f32_tensor_count != 133) return false;
    const bool legacy_q4km =
        desc->q4_k_tensor_count == 136 &&
        desc->q6_k_tensor_count == 18 &&
        desc->q8_0_tensor_count == 0;
    const bool all_q6 =
        desc->q4_k_tensor_count == 0 &&
        desc->q6_k_tensor_count == 154 &&
        desc->q8_0_tensor_count == 0;
    const bool all_q8 =
        desc->q4_k_tensor_count == 0 &&
        desc->q6_k_tensor_count == 0 &&
        desc->q8_0_tensor_count == 154;
    if (!(legacy_q4km || all_q6 || all_q8)) return false;

    return true;
}

bool rudy_lfm3_validate_layer_topology(const RudyLFM3ModelDescriptor* desc) {
    if (!desc) return false;
    for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
        const RudyLFM3LayerDescriptor* ld = &desc->layers[l];
        if (!ld->is_valid) return false;
        if (ld->layer_idx != l) return false;
        if (ld->type != rudy_lfm3_expected_layer_type(l)) return false;

        if (ld->type == RUDY_LFM3_LAYER_CONV) {
            const RudyLFM3ConvLayerWeights* c = &ld->conv;
            if (!c->is_valid) return false;
            if (!c->attn_norm.is_valid || !c->shortconv_in_proj.is_valid ||
                !c->shortconv_conv.is_valid || !c->shortconv_out_proj.is_valid ||
                !c->post_attention_norm.is_valid || !c->ffn_norm.is_valid ||
                !c->ffn_gate.is_valid || !c->ffn_up.is_valid ||
                !c->ffn_down.is_valid || !c->post_ffw_norm.is_valid) {
                return false;
            }
        } else {
            const RudyLFM3AttnLayerWeights* a = &ld->attn;
            if (!a->is_valid) return false;
            if (!a->attn_norm.is_valid || !a->attn_q.is_valid ||
                !a->attn_q_norm.is_valid || !a->attn_k.is_valid ||
                !a->attn_k_norm.is_valid || !a->attn_v.is_valid ||
                !a->attn_gate.is_valid || !a->attn_output.is_valid ||
                !a->post_attention_norm.is_valid || !a->ffn_norm.is_valid ||
                !a->ffn_gate.is_valid || !a->ffn_up.is_valid ||
                !a->ffn_down.is_valid || !a->post_ffw_norm.is_valid) {
                return false;
            }
        }
    }
    return true;
}

bool rudy_lfm3_descriptor_validate(const RudyLFM3ModelDescriptor* desc) {
    if (!desc) return false;
    if (!desc->base.is_tensor_bound) return false;
    if (!rudy_lfm3_validate_metadata(desc)) return false;
    if (!rudy_lfm3_validate_inventory(desc)) return false;
    if (!rudy_lfm3_validate_layer_topology(desc)) return false;
    return true;
}

bool rudy_lfm3_descriptor_diagnostics(const RudyLFM3ModelDescriptor* desc, char* out_buf, size_t buf_size) {
    if (!desc || !out_buf || buf_size == 0) return false;

    int written = snprintf(out_buf, buf_size,
        "LFM3 Architecture Descriptor Diagnostics:\n"
        "  Model Architecture    : %s\n"
        "  Model Name            : %s\n"
        "  Fully Validated       : %s\n"
        "  Mapped Memory Size    : %llu bytes\n"
        "  Total Tensors         : %zu\n"
        "  Embedding Dimension   : %llu\n"
        "  Vocabulary Size       : %llu (Tied LM Head: %s)\n"
        "  Total Layers          : %u\n"
        "    - Conv Blocks       : %zu (width=%u, in_proj=%u, out_proj=%u)\n"
        "    - Attn Blocks       : %zu (Q_heads=%u, KV_heads=%u, head_dim=%u)\n"
        "      - SWA Blocks      : %zu (window=%u)\n"
        "      - Global Blocks   : %zu\n"
        "  Context Length        : %llu\n"
        "  RoPE Base / SWA Base  : %.1f / %.1f\n"
        "  Tokenizer Model / Pre : %s / %s (BOS=%lld, EOS=%lld, PAD=%lld)\n"
        "  Quantization Census   : Q4_K=%zu, Q6_K=%zu, Q8_0=%zu, F32=%zu\n",
        desc->base.registry.architecture,
        desc->model_name,
        desc->is_fully_validated ? "YES (FAIL-CLOSED PASS)" : "NO",
        (unsigned long long)desc->base.mapped_file.size,
        desc->total_tensor_count,
        (unsigned long long)desc->embedding_length,
        (unsigned long long)desc->base.vocab_size,
        desc->base.has_tied_lm_head ? "YES" : "NO",
        desc->block_count,
        desc->conv_layer_count, desc->shortconv_l_cache, RUDY_LFM3_SHORTCONV_IN_PROJ_DIM, RUDY_LFM3_SHORTCONV_OUT_PROJ_DIM,
        desc->attn_layer_count, desc->head_count, desc->head_count_kv_attn, desc->head_dim,
        desc->swa_layer_count, desc->sliding_window,
        desc->global_attn_layer_count,
        (unsigned long long)desc->context_length,
        desc->rope_freq_base, desc->rope_freq_base_swa,
        desc->tokenizer_model, desc->tokenizer_pre,
        (long long)desc->bos_token_id, (long long)desc->eos_token_id, (long long)desc->pad_token_id,
        desc->q4_k_tensor_count, desc->q6_k_tensor_count,
        desc->q8_0_tensor_count, desc->f32_tensor_count);

    return written > 0 && (size_t)written < buf_size;
}

// =============================================================================
// Phase R8-C: Native First-Party LFM3 Tokenizer & ChatML Implementation
// =============================================================================

bool rudy_lfm3_tokenizer_load(const char* gguf_path, RudyNativeTokenizer* out_tok) {
    if (!gguf_path || !gguf_path[0] || !out_tok) return false;

    if (!rudy_native_tokenizer_load_gguf(gguf_path, out_tok)) {
        return false;
    }

    // Fail-closed validation against LFM3 canonical tokenizer contract
    bool valid = true;
    if (out_tok->model_type != RUDY_NATIVE_TOKENIZER_MODEL_GPT2) {
        valid = false;
    }
    if (out_tok->pre_profile != RUDY_NATIVE_PRE_PROFILE_LFM2 &&
        strcmp(out_tok->pre_name, "lfm2") != 0) {
        valid = false;
    }
    if (out_tok->vocab_size != RUDY_LFM3_VOCAB_SIZE) {
        valid = false;
    }
    if (out_tok->merges_count != 293320) {
        valid = false;
    }
    if (out_tok->bos_token_id != RUDY_LFM3_BOS_TOKEN_ID) {
        valid = false;
    }
    if (out_tok->eos_token_id != RUDY_LFM3_EOS_TOKEN_ID) {
        valid = false;
    }
    if (out_tok->pad_token_id != RUDY_LFM3_PAD_TOKEN_ID) {
        valid = false;
    }
    if (!out_tok->token_types || out_tok->token_types_count != RUDY_LFM3_VOCAB_SIZE) {
        valid = false;
    }
    if (out_tok->add_bos) {
        valid = false;
    }
    if (out_tok->add_eos) {
        valid = false;
    }

    if (!valid) {
        rudy_native_tokenizer_free(out_tok);
        return false;
    }

    return true;
}

bool rudy_lfm3_tokenizer_load_descriptor(const RudyLFM3ModelDescriptor* desc, RudyNativeTokenizer* out_tok) {
    if (!desc || !out_tok) return false;
    if (desc->lifecycle_state != RUDY_LFM3_STATE_LOADED || !desc->base.mapped_file.open || !desc->base.model_path[0]) {
        return false;
    }
    return rudy_lfm3_tokenizer_load(desc->base.model_path, out_tok);
}

bool rudy_lfm3_format_generation_prompt(char* out_buf,
                                       size_t out_cap,
                                       size_t* out_len,
                                       bool enable_thinking) {
    if (!out_buf || out_cap == 0) return false;

    const char* prompt = enable_thinking
        ? "<|im_start|>assistant\n<think>\n"
        : "<|im_start|>assistant\n<think></think>";
    size_t plen = strlen(prompt);
    if (out_cap <= plen) {
        if (out_len) *out_len = 0;
        out_buf[0] = '\0';
        return false;
    }

    memcpy(out_buf, prompt, plen);
    out_buf[plen] = '\0';
    if (out_len) *out_len = plen;
    return true;
}

bool rudy_lfm3_apply_chat_template(const RudyLFM3ChatMessage* messages,
                                  size_t message_count,
                                  bool add_generation_prompt,
                                  bool enable_thinking,
                                  char* out_buf,
                                  size_t out_cap,
                                  size_t* out_len) {
    if (!messages && message_count > 0) return false;
    if (!out_buf || out_cap == 0) return false;

    size_t pos = 0;

    #define CHAT_APPEND(s, slen) do { \
        size_t _sl = (slen); \
        if (out_cap == 0 || pos >= out_cap || _sl > out_cap - 1 - pos) { \
            out_buf[0] = '\0'; \
            if (out_len) *out_len = 0; \
            return false; \
        } \
        if (_sl > 0) { \
            memcpy(out_buf + pos, (s), _sl); \
            pos += _sl; \
        } \
    } while (0)

    #define CHAT_APPEND_STR(str_literal) CHAT_APPEND(str_literal, strlen(str_literal))

    // 1. Prepend BOS token (<|startoftext|>)
    CHAT_APPEND_STR("<|startoftext|>");

    // 2. Render each message
    for (size_t i = 0; i < message_count; i++) {
        const RudyLFM3ChatMessage* msg = &messages[i];
        if (!msg->role || !msg->role[0]) {
            out_buf[0] = '\0';
            if (out_len) *out_len = 0;
            return false;
        }

        // Header: <|im_start|>role\n
        CHAT_APPEND_STR("<|im_start|>");
        CHAT_APPEND(msg->role, strlen(msg->role));
        CHAT_APPEND_STR("\n");

        if (strcmp(msg->role, "assistant") == 0) {
            // Assistant thinking tags
            if (msg->thinking && msg->thinking[0] != '\0') {
                CHAT_APPEND_STR("<think>");
                CHAT_APPEND(msg->thinking, strlen(msg->thinking));
                CHAT_APPEND_STR("</think>");
            } else if (msg->content && strstr(msg->content, "</think>") != NULL) {
                // Content already contains thinking tags, do not duplicate
            } else {
                CHAT_APPEND_STR("<think></think>");
            }

            if (msg->content && msg->content[0] != '\0') {
                CHAT_APPEND(msg->content, strlen(msg->content));
            }
        } else {
            // User or System or Tool
            if (msg->content && msg->content[0] != '\0') {
                CHAT_APPEND(msg->content, strlen(msg->content));
            }
        }

        // Footer: <|im_end|>\n
        CHAT_APPEND_STR("<|im_end|>\n");
    }

    // 3. Optional generation prompt
    if (add_generation_prompt) {
        CHAT_APPEND_STR("<|im_start|>assistant\n");
        if (enable_thinking) {
            CHAT_APPEND_STR("<think>\n");
        } else {
            CHAT_APPEND_STR("<think></think>");
        }
    }

    #undef CHAT_APPEND
    #undef CHAT_APPEND_STR

    out_buf[pos] = '\0';
    if (out_len) *out_len = pos;
    return true;
}
