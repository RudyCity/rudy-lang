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
    memset(desc, 0, sizeof(*desc));
}

void rudy_lfm3_descriptor_free(RudyLFM3ModelDescriptor* desc) {
    if (!desc) return;
    rudy_native_model_unbind(&desc->base);
    memset(desc, 0, sizeof(*desc));
}

/* Internal binary helpers for parsing GGUF metadata */
static bool read_u32(FILE* f, uint32_t* val) {
    return fread(val, sizeof(uint32_t), 1, f) == 1;
}

static bool read_u64(FILE* f, uint64_t* val) {
    return fread(val, sizeof(uint64_t), 1, f) == 1;
}

static bool skip_bytes(FILE* f, uint64_t bytes, int64_t end) {
    int64_t pos = RUDY_FTELL64(f);
    if (pos < 0 || pos > end || bytes > (uint64_t)(end - pos) || bytes > (uint64_t)INT64_MAX) {
        return false;
    }
    return RUDY_FSEEK64(f, (int64_t)bytes, SEEK_CUR) == 0;
}

static bool read_text_str(FILE* f, char* out, size_t cap, int64_t end) {
    uint64_t len = 0;
    if (!read_u64(f, &len) || !out || cap == 0) return false;
    int64_t pos = RUDY_FTELL64(f);
    if (pos < 0 || pos > end || len > (uint64_t)(end - pos)) return false;
    size_t take = len < cap - 1 ? (size_t)len : cap - 1;
    if (take && fread(out, 1, take, f) != take) return false;
    out[take] = '\0';
    return skip_bytes(f, len - take, end);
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

static bool skip_gguf_value(FILE* f, uint32_t type, int64_t end, int depth) {
    if (depth > 8) return false;
    unsigned sz = scalar_size(type);
    if (sz) return skip_bytes(f, sz, end);

    if (type == 8) { /* string */
        uint64_t len = 0;
        return read_u64(f, &len) && skip_bytes(f, len, end);
    }
    if (type == 9) { /* array */
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!read_u32(f, &elem_type) || !read_u64(f, &count) || count > UINT64_C(10000000)) {
            return false;
        }
        unsigned each = scalar_size(elem_type);
        if (each) {
            return count <= UINT64_MAX / each && skip_bytes(f, count * each, end);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(f, elem_type, end, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

static bool parse_gguf_metadata(const char* path, RudyLFM3ModelDescriptor* desc) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;

    if (RUDY_FSEEK64(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    int64_t end = RUDY_FTELL64(f);
    if (end < 32) {
        fclose(f);
        return false;
    }
    if (RUDY_FSEEK64(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;

    if (!read_u32(f, &magic) || magic != GGUF_MAGIC_LE ||
        !read_u32(f, &version) || version < 2 || version > 3 ||
        !read_u64(f, &tensor_count) || !read_u64(f, &metadata_count)) {
        fclose(f);
        return false;
    }

    char key_buf[256];
    bool head_count_kv_seen = false;
    bool pattern_seen = false;

    for (uint64_t i = 0; i < metadata_count; ++i) {
        uint32_t vtype = 0;
        if (!read_text_str(f, key_buf, sizeof(key_buf), end) || !read_u32(f, &vtype)) {
            fclose(f);
            return false;
        }

        if (strcmp(key_buf, "general.name") == 0 && vtype == 8) {
            if (!read_text_str(f, desc->model_name, sizeof(desc->model_name), end)) {
                fclose(f);
                return false;
            }
            continue;
        } else if (strcmp(key_buf, "lfm3.block_count") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->block_count = (uint32_t)val;
            continue;
        } else if (strcmp(key_buf, "lfm3.context_length") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->context_length = val;
            continue;
        } else if (strcmp(key_buf, "lfm3.embedding_length") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->embedding_length = val;
            continue;
        } else if (strcmp(key_buf, "lfm3.feed_forward_length") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->feed_forward_length = val;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.head_count") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->head_count = (uint32_t)val;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.head_count_kv") == 0 && vtype == 9) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_u32(f, &elem_type) || !read_u64(f, &count) || count != RUDY_LFM3_LAYER_COUNT) {
                fclose(f);
                return false;
            }
            for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
                uint32_t hkv = 0;
                if (!read_u32(f, &hkv)) { fclose(f); return false; }
                uint32_t expected = rudy_lfm3_is_attn_layer(l) ? 4 : 0;
                if (hkv != expected) {
                    fclose(f);
                    return false;
                }
            }
            desc->head_count_kv_attn = 4;
            head_count_kv_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.key_length") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->head_dim = (uint32_t)val;
            desc->rope_dim = (uint32_t)val;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.sliding_window") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->sliding_window = (uint32_t)val;
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.sliding_window_pattern") == 0 && vtype == 9) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_u32(f, &elem_type) || !read_u64(f, &count) || count != RUDY_LFM3_LAYER_COUNT) {
                fclose(f);
                return false;
            }
            for (uint32_t l = 0; l < RUDY_LFM3_LAYER_COUNT; ++l) {
                uint8_t pat = 0;
                if (fread(&pat, 1, 1, f) != 1) { fclose(f); return false; }
                uint8_t expected = rudy_lfm3_is_swa_layer(l) ? 1 : 0;
                if (pat != expected) {
                    fclose(f);
                    return false;
                }
            }
            pattern_seen = true;
            continue;
        } else if (strcmp(key_buf, "lfm3.shortconv.l_cache") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->shortconv_l_cache = (uint32_t)val;
            continue;
        } else if (strcmp(key_buf, "lfm3.rope.freq_base") == 0 && (vtype == 6 || vtype == 12)) {
            if (vtype == 6) {
                if (fread(&desc->rope_freq_base, sizeof(float), 1, f) != 1) { fclose(f); return false; }
            } else {
                double d = 0.0;
                if (fread(&d, sizeof(double), 1, f) != 1) { fclose(f); return false; }
                desc->rope_freq_base = (float)d;
            }
            continue;
        } else if (strcmp(key_buf, "lfm3.rope.freq_base_swa") == 0 && (vtype == 6 || vtype == 12)) {
            if (vtype == 6) {
                if (fread(&desc->rope_freq_base_swa, sizeof(float), 1, f) != 1) { fclose(f); return false; }
            } else {
                double d = 0.0;
                if (fread(&d, sizeof(double), 1, f) != 1) { fclose(f); return false; }
                desc->rope_freq_base_swa = (float)d;
            }
            continue;
        } else if (strcmp(key_buf, "lfm3.attention.layer_norm_rms_epsilon") == 0 && (vtype == 6 || vtype == 12)) {
            if (vtype == 6) {
                if (fread(&desc->layer_norm_rms_epsilon, sizeof(float), 1, f) != 1) { fclose(f); return false; }
            } else {
                double d = 0.0;
                if (fread(&d, sizeof(double), 1, f) != 1) { fclose(f); return false; }
                desc->layer_norm_rms_epsilon = (float)d;
            }
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.model") == 0 && vtype == 8) {
            if (!read_text_str(f, desc->tokenizer_model, sizeof(desc->tokenizer_model), end)) {
                fclose(f);
                return false;
            }
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.pre") == 0 && vtype == 8) {
            if (!read_text_str(f, desc->tokenizer_pre, sizeof(desc->tokenizer_pre), end)) {
                fclose(f);
                return false;
            }
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.bos_token_id") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->bos_token_id = (int64_t)val;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.eos_token_id") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->eos_token_id = (int64_t)val;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.padding_token_id") == 0 && (vtype == 4 || vtype == 5 || vtype == 10 || vtype == 11)) {
            uint64_t val = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u = 0; if (!read_u32(f, &u)) { fclose(f); return false; }
                val = u;
            } else {
                if (!read_u64(f, &val)) { fclose(f); return false; }
            }
            desc->pad_token_id = (int64_t)val;
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.add_bos_token") == 0 && vtype == 7) {
            uint8_t b = 0;
            if (fread(&b, 1, 1, f) != 1) { fclose(f); return false; }
            desc->add_bos_token = (b != 0);
            continue;
        } else if (strcmp(key_buf, "tokenizer.ggml.add_eos_token") == 0 && vtype == 7) {
            uint8_t b = 0;
            if (fread(&b, 1, 1, f) != 1) { fclose(f); return false; }
            desc->add_eos_token = (b != 0);
            continue;
        }

        /* Skip unhandled / bulky metadata keys (e.g. tokenizer token arrays) safely */
        if (!skip_gguf_value(f, vtype, end, 0)) {
            fclose(f);
            return false;
        }
    }

    fclose(f);
    return head_count_kv_seen && pattern_seen;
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
    if (((1U << d->quant_type) & allowed_quant_mask) == 0) {
        return false;
    }
    return true;
}

bool rudy_lfm3_descriptor_load(const char* path, RudyLFM3ModelDescriptor* desc) {
    if (!path || !path[0] || !desc) return false;
    rudy_lfm3_descriptor_init(desc);

    /* 1. Bind canonical model base (mmap, embedding view, LM head) */
    if (!rudy_native_model_bind(path, &desc->base)) {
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

    /* 4. Parse canonical GGUF metadata for LFM3 */
    if (!parse_gguf_metadata(path, desc)) {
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
    /* Token embedding matrix: [2048, 128000], Q6_K */
    if (desc->base.token_embd_view.desc->quant_type != RUDY_NATIVE_QUANT_Q6_K) {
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
    uint32_t quant_q4k_mask = (1U << RUDY_NATIVE_QUANT_Q4_K);
    uint32_t quant_q4k_or_q6k_mask = (1U << RUDY_NATIVE_QUANT_Q4_K) | (1U << RUDY_NATIVE_QUANT_Q6_K);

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
    desc->f32_tensor_count = 0;
    for (size_t i = 0; i < reg->count; ++i) {
        uint32_t qt = reg->descriptors[i].quant_type;
        if (qt == RUDY_NATIVE_QUANT_Q4_K) desc->q4_k_tensor_count++;
        else if (qt == RUDY_NATIVE_QUANT_Q6_K) desc->q6_k_tensor_count++;
        else if (qt == RUDY_NATIVE_QUANT_F32) desc->f32_tensor_count++;
    }

    /* 8. Final strict validation pass */
    if (!rudy_lfm3_descriptor_validate(desc)) {
        goto fail;
    }

    desc->is_fully_validated = true;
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
    if (desc->rope_dim != RUDY_LFM3_ROPE_DIM) return false;
    if (desc->sliding_window != RUDY_LFM3_SLIDING_WINDOW) return false;
    if (desc->shortconv_l_cache != RUDY_LFM3_SHORTCONV_L_CACHE) return false;
    if (fabsf(desc->rope_freq_base - RUDY_LFM3_ROPE_FREQ_BASE) > 1.0f) return false;
    if (fabsf(desc->rope_freq_base_swa - RUDY_LFM3_ROPE_FREQ_BASE_SWA) > 1.0f) return false;
    if (fabsf(desc->layer_norm_rms_epsilon - RUDY_LFM3_RMS_EPS) > 1e-6f) return false;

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

    /* Exact Quantization Census for LFM3-1.7B-Q4_K_M */
    if (desc->q4_k_tensor_count != 136) return false;
    if (desc->q6_k_tensor_count != 18) return false;
    if (desc->f32_tensor_count != 133) return false;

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
        "  Quantization Census   : Q4_K=%zu, Q6_K=%zu, F32=%zu\n",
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
        desc->q4_k_tensor_count, desc->q6_k_tensor_count, desc->f32_tensor_count);

    return written > 0 && (size_t)written < buf_size;
}
