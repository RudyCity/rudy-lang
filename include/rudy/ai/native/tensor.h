#ifndef RUDY_AI_NATIVE_TENSOR_H
#define RUDY_AI_NATIVE_TENSOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDY_NATIVE_TENSOR_NAME_MAX 128
#define RUDY_NATIVE_TENSOR_MAX_DIMS 4

/* Explicit native runtime capability states */
typedef enum RudyNativeCapabilityStatus {
    RUDY_NATIVE_CAP_METADATA_ONLY     = 0,
    RUDY_NATIVE_CAP_TENSOR_BOUND      = 1,
    RUDY_NATIVE_CAP_FORWARD_READY     = 2,
    RUDY_NATIVE_CAP_GENERATION_READY  = 3
} RudyNativeCapabilityStatus;

const char* rudy_native_capability_status_string(RudyNativeCapabilityStatus status);

/* Supported tensor quantization formats in native registry */
typedef enum RudyNativeQuantType {
    RUDY_NATIVE_QUANT_F32     = 0,
    RUDY_NATIVE_QUANT_F16     = 1,
    RUDY_NATIVE_QUANT_Q4_0    = 2,
    RUDY_NATIVE_QUANT_Q4_1    = 3,
    RUDY_NATIVE_QUANT_Q5_0    = 6,
    RUDY_NATIVE_QUANT_Q5_1    = 7,
    RUDY_NATIVE_QUANT_Q8_0    = 8,
    RUDY_NATIVE_QUANT_Q8_1    = 9,
    RUDY_NATIVE_QUANT_Q4_K    = 12,
    RUDY_NATIVE_QUANT_Q5_K    = 13,
    RUDY_NATIVE_QUANT_Q6_K    = 14,
    RUDY_NATIVE_QUANT_Q8_K    = 15,
    RUDY_NATIVE_QUANT_I2_S    = 36, // BitNet ternary
    RUDY_NATIVE_QUANT_UNKNOWN = 999
} RudyNativeQuantType;

/* Immutable tensor descriptor */
typedef struct RudyNativeTensorDesc {
    char name[RUDY_NATIVE_TENSOR_NAME_MAX];
    uint32_t n_dims;
    uint64_t dims[RUDY_NATIVE_TENSOR_MAX_DIMS];
    uint64_t n_elements;
    uint32_t quant_type;
    uint64_t file_offset;     // Absolute byte offset in GGUF file
    uint64_t storage_span;    // Bounded byte size on disk / mmap
    int32_t layer_index;      // Parsed transformer block layer (-1 for non-block)
} RudyNativeTensorDesc;

/* Immutable GGUF tensor registry */
typedef struct RudyNativeTensorRegistry {
    RudyNativeTensorDesc* descriptors;
    size_t count;
    uint64_t data_offset;
    uint64_t file_size;
    uint32_t alignment;
    char model_path[512];
    bool is_immutable;

    // Parsed canonical GGUF metadata
    char architecture[64];
    uint64_t block_count;
    uint64_t context_length;
    uint64_t embedding_length;
    uint64_t feed_forward_length;
    uint64_t head_count;
    uint64_t head_count_kv;
    uint64_t rope_dimension_count;
    float rope_freq_base;
    float layer_norm_rms_epsilon;
} RudyNativeTensorRegistry;

/* Checked tensor view referencing a mapped file region */
typedef struct RudyNativeTensorView {
    const RudyNativeTensorDesc* desc;
    const void* data_ptr;     // Direct pointer into mmap or buffer
    size_t byte_length;
    bool is_valid;
} RudyNativeTensorView;

/* Builds an immutable tensor registry by parsing the GGUF header and tensor table */
bool rudy_native_tensor_registry_load(const char* path, RudyNativeTensorRegistry* out_registry);
void rudy_native_tensor_registry_free(RudyNativeTensorRegistry* registry);

/* Architecture-independent tensor lookup by name */
const RudyNativeTensorDesc* rudy_native_registry_find(const RudyNativeTensorRegistry* registry, const char* tensor_name);

/* Creates a bounds-checked view over a mapped memory region */
bool rudy_native_tensor_view_create(const RudyNativeTensorRegistry* registry,
                                    const void* base_ptr,
                                    size_t total_mapped_size,
                                    const char* tensor_name,
                                    RudyNativeTensorView* out_view);

/* Extracts a checked row pointer from a 2D tensor (e.g., token embedding matrix) */
bool rudy_native_tensor_view_row(const RudyNativeTensorView* view,
                                 uint64_t row_idx,
                                 const void** out_row_ptr,
                                 size_t* out_row_bytes);

/* Bounded tensor-view APIs: use these for GGUF Q4_K/Q6_K, never unsized raw
 * source pointers; callers supply exact F32 element capacity. */
bool rudy_native_tensor_view_dequantize_row_f32(const RudyNativeTensorView* view,
                                                 uint64_t row_idx,
                                                 float* dst,
                                                 size_t dst_capacity);
bool rudy_native_tensor_view_row_dot_f32(const RudyNativeTensorView* view,
                                          uint64_t row_idx,
                                          const float* hidden,
                                          size_t hidden_capacity,
                                          float* out_dot);

/* Dequantizes a row of elements into caller-supplied F32 buffer */
bool rudy_native_dequantize_row_f32(uint32_t quant_type,
                                    const void* src,
                                    float* dst,
                                    uint64_t elements);

/* Scalar reference dot product between an F32 activation vector and a quantized weight row */
bool rudy_native_row_dot_f32(uint32_t quant_type,
                             const void* row_ptr,
                             const float* hidden,
                             uint64_t elements,
                             float* out_score);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_NATIVE_TENSOR_H
