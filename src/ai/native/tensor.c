#include "rudy/ai/native/tensor.h"
#include "rudy/ai/native/cpu/scalar.h"
#include "rudy/ai/native/cpu/lfm3_qk.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define RUDY_FSEEK64 _fseeki64
#define RUDY_FTELL64 _ftelli64
#else
#define RUDY_FSEEK64 fseeko
#define RUDY_FTELL64 ftello
#endif

#define GGUF_MAGIC_LE UINT32_C(0x46554747) // "GGUF"

/* IEEE 754 FP16 to FP32 conversion */
static inline float nativeFp16ToF32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;

    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f; memcpy(&f, &res, 4); return f;
        }
        while (!(mant & 0x0400)) { mant <<= 1; exp--; }
        exp++; mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f; memcpy(&f, &res, 4); return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f; memcpy(&f, &res, 4); return f;
}

const char* rudy_native_capability_status_string(RudyNativeCapabilityStatus status) {
    switch (status) {
        case RUDY_NATIVE_CAP_METADATA_ONLY:    return "metadata_only";
        case RUDY_NATIVE_CAP_TENSOR_BOUND:     return "tensor_bound";
        case RUDY_NATIVE_CAP_FORWARD_READY:    return "forward_ready";
        case RUDY_NATIVE_CAP_GENERATION_READY: return "generation_ready";
        default:                               return "unknown";
    }
}

/* File reading helpers with bounds validation */
static int read_u32(FILE *file, uint32_t *value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

static int read_u64(FILE *file, uint64_t *value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

static int skip_bytes(FILE *file, uint64_t bytes, int64_t end) {
    int64_t pos = RUDY_FTELL64(file);
    if (pos < 0 || pos > end || bytes > (uint64_t)(end - pos) ||
        bytes > (uint64_t)INT64_MAX) {
        return 0;
    }
    return RUDY_FSEEK64(file, (int64_t)bytes, SEEK_CUR) == 0;
}

static int read_text(FILE *file, char *out, size_t capacity, int64_t end) {
    uint64_t length = 0;
    if (!read_u64(file, &length) || !out || capacity == 0) return 0;

    int64_t pos = RUDY_FTELL64(file);
    if (pos < 0 || pos > end || length > (uint64_t)(end - pos)) return 0;

    size_t take = length < capacity - 1 ? (size_t)length : capacity - 1;
    if (take && fread(out, 1, take, file) != take) return 0;
    out[take] = '\0';
    return skip_bytes(file, length - take, end);
}

static unsigned scalar_size(uint32_t type) {
    switch (type) {
        case 0:
        case 1:
        case 7:
            return 1;
        case 2:
        case 3:
            return 2;
        case 4:
        case 5:
        case 6:
            return 4;
        case 10:
        case 11:
        case 12:
            return 8;
        default:
            return 0;
    }
}

static int skip_type(FILE *file, uint32_t type, int64_t end, int depth) {
    if (depth > 8) return 0;

    unsigned bytes = scalar_size(type);
    if (bytes) return skip_bytes(file, bytes, end);

    if (type == 8) { // string
        uint64_t length = 0;
        return read_u64(file, &length) && skip_bytes(file, length, end);
    }

    if (type == 9) { // array
        uint32_t element_type = 0;
        uint64_t count = 0;
        if (!read_u32(file, &element_type) || !read_u64(file, &count) ||
            count > UINT64_C(10000000)) {
            return 0;
        }

        unsigned each = scalar_size(element_type);
        if (each) {
            return count <= UINT64_MAX / each &&
                   skip_bytes(file, count * each, end);
        }

        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_type(file, element_type, end, depth + 1)) return 0;
        }
        return 1;
    }

    return 0;
}

static int32_t parse_layer_index(const char *name) {
    if (!name) return -1;
    const char *prefix = "blk.";
    const char *p = strstr(name, prefix);
    if (!p) return -1;
    p += strlen(prefix);

    char *endptr = NULL;
    long layer = strtol(p, &endptr, 10);
    if (endptr == p || !endptr || *endptr != '.' || layer < 0 || layer > 1024) {
        return -1;
    }
    return (int32_t)layer;
}

typedef struct RawTensorMeta {
    RudyNativeTensorDesc desc;
    uint64_t relative_offset;
} RawTensorMeta;

static int compare_raw_offsets(const void *a, const void *b) {
    const RawTensorMeta *left = (const RawTensorMeta *)a;
    const RawTensorMeta *right = (const RawTensorMeta *)b;
    if (left->relative_offset < right->relative_offset) return -1;
    if (left->relative_offset > right->relative_offset) return 1;
    return 0;
}

static bool read_gguf_u64_value(FILE* file, uint32_t value_type, uint64_t* out_val) {
    if (value_type == 4 || value_type == 5) {
        uint32_t v32 = 0;
        if (!read_u32(file, &v32)) return false;
        *out_val = (uint64_t)v32;
        return true;
    } else if (value_type == 10 || value_type == 11) {
        return read_u64(file, out_val) != 0;
    }
    return false;
}

static bool read_gguf_f32_value(FILE* file, uint32_t value_type, float* out_val) {
    if (value_type == 6) { // f32
        return fread(out_val, sizeof(float), 1, file) == 1;
    } else if (value_type == 11) { // f64
        double d = 0.0;
        if (fread(&d, sizeof(double), 1, file) != 1) return false;
        *out_val = (float)d;
        return true;
    } else if (value_type == 4) { // u32
        uint32_t u = 0;
        if (fread(&u, sizeof(uint32_t), 1, file) != 1) return false;
        *out_val = (float)u;
        return true;
    } else if (value_type == 5) { // i32
        int32_t i = 0;
        if (fread(&i, sizeof(int32_t), 1, file) != 1) return false;
        *out_val = (float)i;
        return true;
    }
    return false;
}

bool rudy_native_tensor_registry_load(const char* path, RudyNativeTensorRegistry* out_registry) {
    if (!path || !path[0] || !out_registry) return false;
    memset(out_registry, 0, sizeof(*out_registry));
    strncpy(out_registry->model_path, path, sizeof(out_registry->model_path) - 1);

    FILE *file = fopen(path, "rb");
    if (!file) return false;

    if (RUDY_FSEEK64(file, 0, SEEK_END) != 0) {
        fclose(file);
        return false;
    }
    int64_t file_size = RUDY_FTELL64(file);
    if (file_size < 32) {
        fclose(file);
        return false;
    }
    if (RUDY_FSEEK64(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return false;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;

    if (!read_u32(file, &magic) || magic != GGUF_MAGIC_LE ||
        !read_u32(file, &version) || version < 2 || version > 3 ||
        !read_u64(file, &tensor_count) || !read_u64(file, &metadata_count)) {
        fclose(file);
        return false;
    }

    if (tensor_count == 0 || tensor_count > 100000) {
        fclose(file);
        return false;
    }

    uint32_t alignment = 32;
    int64_t metadata_start_offset = RUDY_FTELL64(file);

    // Pass 1: Pre-scan metadata strictly for general.architecture and general.alignment
    // This guarantees architecture is known before parsing <arch>.* keys regardless of key order.
    for (uint64_t i = 0; i < metadata_count; ++i) {
        char key[RUDY_NATIVE_TENSOR_NAME_MAX];
        uint32_t value_type = 0;
        if (!read_text(file, key, sizeof(key), file_size) ||
            !read_u32(file, &value_type)) {
            fclose(file);
            return false;
        }

        if (strcmp(key, "general.alignment") == 0 &&
            (value_type == 4 || value_type == 5 || value_type == 6)) {
            if (!read_u32(file, &alignment) || alignment == 0 ||
                (alignment & (alignment - 1)) != 0 || alignment > 65536) {
                fclose(file);
                return false;
            }
            continue;
        }

        if (strcmp(key, "general.architecture") == 0 && value_type == 8) {
            if (!read_text(file, out_registry->architecture, sizeof(out_registry->architecture), file_size)) {
                fclose(file);
                return false;
            }
            continue;
        }

        if (!skip_type(file, value_type, file_size, 0)) {
            fclose(file);
            return false;
        }
    }

    // Rewind to metadata start for Pass 2
    if (RUDY_FSEEK64(file, metadata_start_offset, SEEK_SET) != 0) {
        fclose(file);
        return false;
    }

    // Pass 2: Parse canonical architecture-specific metadata with strict namespace matching
    size_t arch_len = strlen(out_registry->architecture);

    for (uint64_t i = 0; i < metadata_count; ++i) {
        char key[RUDY_NATIVE_TENSOR_NAME_MAX];
        uint32_t value_type = 0;
        if (!read_text(file, key, sizeof(key), file_size) ||
            !read_u32(file, &value_type)) {
            fclose(file);
            return false;
        }

        if (strcmp(key, "general.alignment") == 0 || strcmp(key, "general.architecture") == 0) {
            if (!skip_type(file, value_type, file_size, 0)) {
                fclose(file);
                return false;
            }
            continue;
        }

        // Generic <arch>.* metadata keys: strictly match architecture prefix and dot
        // DO NOT fall back to arbitrary dots from unrelated namespaces (P1-N4)
        const char* subkey = NULL;
        if (arch_len > 0 && strncmp(key, out_registry->architecture, arch_len) == 0 && key[arch_len] == '.') {
            subkey = key + arch_len + 1;
        }

        if (subkey) {
            if (strcmp(subkey, "block_count") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->block_count)) continue;
            } else if (strcmp(subkey, "context_length") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->context_length)) continue;
            } else if (strcmp(subkey, "embedding_length") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->embedding_length)) continue;
            } else if (strcmp(subkey, "feed_forward_length") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->feed_forward_length)) continue;
            } else if (strcmp(subkey, "attention.head_count") == 0 || strcmp(subkey, "head_count") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->head_count)) continue;
            } else if (strcmp(subkey, "attention.head_count_kv") == 0 || strcmp(subkey, "head_count_kv") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->head_count_kv)) continue;
            } else if (strcmp(subkey, "rope.dimension_count") == 0) {
                if (read_gguf_u64_value(file, value_type, &out_registry->rope_dimension_count)) continue;
            } else if (strcmp(subkey, "rope.freq_base") == 0) {
                if (read_gguf_f32_value(file, value_type, &out_registry->rope_freq_base)) continue;
            } else if (strcmp(subkey, "attention.layer_norm_rms_epsilon") == 0 ||
                       strcmp(subkey, "layer_norm_rms_epsilon") == 0) {
                if (read_gguf_f32_value(file, value_type, &out_registry->layer_norm_rms_epsilon)) continue;
            }
        }

        if (!skip_type(file, value_type, file_size, 0)) {
            fclose(file);
            return false;
        }
    }

    RawTensorMeta *raw = (RawTensorMeta *)calloc((size_t)tensor_count, sizeof(*raw));
    if (!raw) {
        fclose(file);
        return false;
    }

    bool valid = true;
    for (uint64_t i = 0; i < tensor_count && valid; ++i) {
        uint32_t ndim = 0;
        uint32_t quant = 0;
        uint64_t elements = 1;
        uint64_t relative_offset = 0;

        if (!read_text(file, raw[i].desc.name, sizeof(raw[i].desc.name), file_size) ||
            raw[i].desc.name[0] == '\0' ||
            !read_u32(file, &ndim) || ndim == 0 || ndim > RUDY_NATIVE_TENSOR_MAX_DIMS) {
            valid = false;
            break;
        }

        raw[i].desc.n_dims = ndim;
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim = 0;
            if (!read_u64(file, &dim) || dim == 0 || elements > UINT64_MAX / dim) {
                valid = false;
                break;
            }
            raw[i].desc.dims[d] = dim;
            elements *= dim;
        }

        if (!valid || !read_u32(file, &quant) || !read_u64(file, &relative_offset)) {
            valid = false;
            break;
        }

        raw[i].relative_offset = relative_offset;
        raw[i].desc.n_elements = elements;
        raw[i].desc.quant_type = quant;
        raw[i].desc.layer_index = parse_layer_index(raw[i].desc.name);
    }

    int64_t table_end = RUDY_FTELL64(file);
    if (!valid || table_end < 0) {
        free(raw);
        fclose(file);
        return false;
    }

    uint64_t table_end_u = (uint64_t)table_end;
    uint64_t data_offset = (table_end_u + (uint64_t)alignment - 1) & ~((uint64_t)alignment - 1);
    if (data_offset > (uint64_t)file_size) {
        free(raw);
        fclose(file);
        return false;
    }

    qsort(raw, (size_t)tensor_count, sizeof(*raw), compare_raw_offsets);

    for (uint64_t i = 0; i < tensor_count; ++i) {
        uint64_t rel = raw[i].relative_offset;
        if (rel > (uint64_t)file_size - data_offset) {
            valid = false;
            break;
        }

        uint64_t next_rel = (i + 1 < tensor_count) ? raw[i + 1].relative_offset : ((uint64_t)file_size - data_offset);
        if (next_rel < rel || next_rel > (uint64_t)file_size - data_offset) {
            valid = false;
            break;
        }

        raw[i].desc.file_offset = data_offset + rel;
        raw[i].desc.storage_span = next_rel - rel;
    }

    if (!valid) {
        free(raw);
        fclose(file);
        return false;
    }

    out_registry->descriptors = (RudyNativeTensorDesc *)calloc((size_t)tensor_count, sizeof(*out_registry->descriptors));
    if (!out_registry->descriptors) {
        free(raw);
        fclose(file);
        return false;
    }

    for (uint64_t i = 0; i < tensor_count; ++i) {
        out_registry->descriptors[i] = raw[i].desc;
    }
    out_registry->count = (size_t)tensor_count;
    out_registry->data_offset = data_offset;
    out_registry->file_size = (uint64_t)file_size;
    out_registry->alignment = alignment;
    out_registry->is_immutable = true;

    free(raw);
    fclose(file);
    return true;
}

void rudy_native_tensor_registry_free(RudyNativeTensorRegistry* registry) {
    if (!registry) return;
    if (registry->descriptors) {
        free(registry->descriptors);
        registry->descriptors = NULL;
    }
    registry->count = 0;
    registry->is_immutable = false;
}

const RudyNativeTensorDesc* rudy_native_registry_find(const RudyNativeTensorRegistry* registry, const char* tensor_name) {
    if (!registry || !registry->descriptors || !tensor_name || !tensor_name[0]) return NULL;
    for (size_t i = 0; i < registry->count; ++i) {
        if (strcmp(registry->descriptors[i].name, tensor_name) == 0) {
            return &registry->descriptors[i];
        }
    }
    return NULL;
}

bool rudy_native_tensor_view_create(const RudyNativeTensorRegistry* registry,
                                    const void* base_ptr,
                                    size_t total_mapped_size,
                                    const char* tensor_name,
                                    RudyNativeTensorView* out_view) {
    if (!out_view) return false;
    memset(out_view, 0, sizeof(*out_view));
    if (!registry || !base_ptr || total_mapped_size == 0 || !tensor_name) return false;

    const RudyNativeTensorDesc* desc = rudy_native_registry_find(registry, tensor_name);
    if (!desc) return false;

    // Fail-closed bounds check
    if (desc->file_offset >= (uint64_t)total_mapped_size) return false;
    if (desc->storage_span > (uint64_t)total_mapped_size - desc->file_offset) return false;

    out_view->desc = desc;
    out_view->data_ptr = (const uint8_t*)base_ptr + desc->file_offset;
    out_view->byte_length = (size_t)desc->storage_span;
    out_view->is_valid = true;
    return true;
}

static size_t calculate_row_byte_size(uint32_t quant_type, uint64_t row_elements) {
    if (row_elements == 0) return 0;
    uint64_t block_count = 0;
    size_t bytes_per_block = 0;
    if (quant_type == RUDY_NATIVE_QUANT_F32) {
        if (row_elements > SIZE_MAX / sizeof(float)) return 0;
        return (size_t)row_elements * sizeof(float);
    }
    if (quant_type == RUDY_NATIVE_QUANT_F16) {
        if (row_elements > SIZE_MAX / sizeof(uint16_t)) return 0;
        return (size_t)row_elements * sizeof(uint16_t);
    }
    switch (quant_type) {
        case RUDY_NATIVE_QUANT_Q8_0: bytes_per_block = 34; break;
        case RUDY_NATIVE_QUANT_Q5_0: bytes_per_block = 22; break;
        case RUDY_NATIVE_QUANT_Q4_0: bytes_per_block = 18; break;
        case RUDY_NATIVE_QUANT_I2_S: bytes_per_block = 32; break;
        case RUDY_NATIVE_QUANT_Q4_K: bytes_per_block = RUDY_LFM3_Q4_K_BLOCK_BYTES; break;
        case RUDY_NATIVE_QUANT_Q6_K: bytes_per_block = RUDY_LFM3_Q6_K_BLOCK_BYTES; break;
        default: return 0;
    }
    uint64_t block_elems = (quant_type == RUDY_NATIVE_QUANT_Q4_K ||
                            quant_type == RUDY_NATIVE_QUANT_Q6_K) ? 256u :
                            (quant_type == RUDY_NATIVE_QUANT_I2_S ? 128u : 32u);
    /* The K-family blocks must be complete; partial rows are invalid GGUF. */
    if ((quant_type == RUDY_NATIVE_QUANT_Q4_K ||
         quant_type == RUDY_NATIVE_QUANT_Q6_K) &&
        row_elements % block_elems != 0) return 0;
    if (row_elements > UINT64_MAX - (block_elems - 1u)) return 0;
    block_count = (row_elements + block_elems - 1u) / block_elems;
    if (block_count > SIZE_MAX / bytes_per_block) return 0;
    return (size_t)block_count * bytes_per_block;
}

bool rudy_native_tensor_view_row(const RudyNativeTensorView* view,
                                 uint64_t row_idx,
                                 const void** out_row_ptr,
                                 size_t* out_row_bytes) {
    if (!view || !view->is_valid || !view->desc || !view->data_ptr || !out_row_ptr || !out_row_bytes) {
        return false;
    }
    if (view->desc->n_dims < 2) return false;

    uint64_t row_elements = view->desc->dims[0];
    uint64_t num_rows = view->desc->dims[1];

    if (row_idx >= num_rows) return false; // Out of bounds check

    size_t row_bytes = calculate_row_byte_size(view->desc->quant_type, row_elements);
    if (row_bytes == 0) return false;

    if (row_bytes > view->byte_length ||
        row_idx > (uint64_t)(view->byte_length / row_bytes)) return false;
    uint64_t byte_offset = row_idx * (uint64_t)row_bytes;
    if (byte_offset > (uint64_t)view->byte_length ||
        row_bytes > view->byte_length - (size_t)byte_offset) return false;

    *out_row_ptr = (const uint8_t*)view->data_ptr + byte_offset;
    *out_row_bytes = row_bytes;
    return true;
}

bool rudy_native_tensor_view_dequantize_row_f32(const RudyNativeTensorView* view,
                                                 uint64_t row_idx,
                                                 float* dst,
                                                 size_t dst_capacity) {
    if (!view || !view->desc || !dst || view->desc->n_dims != 2) return false;
    uint64_t elems = view->desc->dims[0];
    if (!elems || elems > SIZE_MAX || elems > dst_capacity) return false;
    const void* packed = NULL;
    size_t packed_bytes = 0;
    if (!rudy_native_tensor_view_row(view, row_idx, &packed, &packed_bytes)) return false;
    uint32_t quant = view->desc->quant_type;
    if (quant == RUDY_NATIVE_QUANT_Q4_K || quant == RUDY_NATIVE_QUANT_Q6_K)
        return rudy_lfm3_qk_dequantize_checked(quant, packed, packed_bytes,
                                               dst, dst_capacity, elems);
    return rudy_native_dequantize_row_f32(quant, packed, dst, elems);
}

bool rudy_native_tensor_view_row_dot_f32(const RudyNativeTensorView* view,
                                          uint64_t row_idx,
                                          const float* hidden,
                                          size_t hidden_capacity,
                                          float* out_dot) {
    if (!view || !view->desc || !hidden || !out_dot || view->desc->n_dims != 2) return false;
    uint64_t elems = view->desc->dims[0];
    if (!elems || elems > SIZE_MAX || elems > hidden_capacity) return false;
    const void* packed = NULL;
    size_t packed_bytes = 0;
    if (!rudy_native_tensor_view_row(view, row_idx, &packed, &packed_bytes)) return false;
    uint32_t quant = view->desc->quant_type;
    if (quant == RUDY_NATIVE_QUANT_Q4_K || quant == RUDY_NATIVE_QUANT_Q6_K)
        return rudy_lfm3_qk_row_dot_checked(quant, packed, packed_bytes,
                                             hidden, hidden_capacity, elems, out_dot);
    return rudy_native_row_dot_f32(quant, packed, hidden, elems, out_dot);
}

bool rudy_native_dequantize_row_f32(uint32_t quant_type,
                                    const void* src,
                                    float* dst,
                                    uint64_t elements) {
    if (!src || !dst || elements == 0) return false;

    if (quant_type == RUDY_NATIVE_QUANT_F32) {
        memcpy(dst, src, (size_t)(elements * sizeof(float)));
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_F16) {
        const uint16_t* h = (const uint16_t*)src;
        for (uint64_t i = 0; i < elements; ++i) {
            dst[i] = nativeFp16ToF32(h[i]);
        }
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q8_0) {
        const uint8_t* p = (const uint8_t*)src;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            const int8_t* qs = (const int8_t*)(p + 2);
            for (int j = 0; j < 32; ++j) {
                dst[b * 32 + j] = (float)qs[j] * d;
            }
            p += 34;
        }
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q4_0) {
        const uint8_t* p = (const uint8_t*)src;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            const uint8_t* qs = p + 2;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qs[j];
                int v0 = (int)(byte & 0x0F) - 8;
                int v1 = (int)(byte >> 4) - 8;
                dst[b * 32 + j] = (float)v0 * d;
                dst[b * 32 + j + 16] = (float)v1 * d;
            }
            p += 18;
        }
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q5_0) {
        const uint8_t* p = (const uint8_t*)src;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            uint32_t qh;
            memcpy(&qh, p + 2, 4);
            const uint8_t* qs = p + 6;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = qs[i];
                int v0 = (int)(byte & 0x0F) | (((qh >> i) & 1) << 4);
                int v1 = (int)(byte >> 4)   | (((qh >> (i + 16)) & 1) << 4);
                dst[b * 32 + i]      = (float)(v0 - 16) * d;
                dst[b * 32 + i + 16] = (float)(v1 - 16) * d;
            }
            p += 22;
        }
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_I2_S) {
        // The matrix-wide I2_S scale lives at the tensor tail, not in a row.
        // This API has no tensor span/scale: refuse inaccurate unit-scale output.
        return false;
    }

    return false;
}

bool rudy_native_row_dot_f32(uint32_t quant_type,
                             const void* row_ptr,
                             const float* hidden,
                             uint64_t elements,
                             float* out_score) {
    if (!row_ptr || !hidden || elements == 0 || !out_score) return false;

    float sum = 0.0f;

    if (quant_type == RUDY_NATIVE_QUANT_F32) {
        const float* f = (const float*)row_ptr;
        for (uint64_t i = 0; i < elements; ++i) {
            sum += hidden[i] * f[i];
        }
        *out_score = sum;
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_F16) {
        const uint16_t* h = (const uint16_t*)row_ptr;
        for (uint64_t i = 0; i < elements; ++i) {
            sum += hidden[i] * nativeFp16ToF32(h[i]);
        }
        *out_score = sum;
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q8_0) {
        const uint8_t* p = (const uint8_t*)row_ptr;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            const int8_t* qs = (const int8_t*)(p + 2);
            float block_sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                block_sum += hidden[b * 32 + j] * (float)qs[j];
            }
            sum += block_sum * d;
            p += 34;
        }
        *out_score = sum;
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q4_0) {
        const uint8_t* p = (const uint8_t*)row_ptr;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            const uint8_t* qs = p + 2;
            float block_sum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qs[j];
                int v0 = (int)(byte & 0x0F) - 8;
                int v1 = (int)(byte >> 4) - 8;
                block_sum += hidden[b * 32 + j] * (float)v0;
                block_sum += hidden[b * 32 + j + 16] * (float)v1;
            }
            sum += block_sum * d;
            p += 18;
        }
        *out_score = sum;
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_Q5_0) {
        const uint8_t* p = (const uint8_t*)row_ptr;
        uint64_t nb = elements / 32;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t d_raw;
            memcpy(&d_raw, p, 2);
            float d = nativeFp16ToF32(d_raw);
            uint32_t qh;
            memcpy(&qh, p + 2, 4);
            const uint8_t* qs = p + 6;
            float block_sum = 0.0f;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = qs[i];
                int v0 = (int)(byte & 0x0F) | (((qh >> i) & 1) << 4);
                int v1 = (int)(byte >> 4)   | (((qh >> (i + 16)) & 1) << 4);
                block_sum += hidden[b * 32 + i] * (float)(v0 - 16);
                block_sum += hidden[b * 32 + i + 16] * (float)(v1 - 16);
            }
            sum += block_sum * d;
            p += 22;
        }
        *out_score = sum;
        return true;
    }

    if (quant_type == RUDY_NATIVE_QUANT_I2_S) {
        // A row pointer cannot recover the matrix-wide GGUF I2_S scale.
        // Call the explicit-scale scalar kernel with validated tensor metadata.
        return false;
    }

    return false;
}
