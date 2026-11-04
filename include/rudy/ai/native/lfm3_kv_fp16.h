#ifndef RUDY_AI_NATIVE_LFM3_KV_FP16_H
#define RUDY_AI_NATIVE_LFM3_KV_FP16_H
#include "rudy/ai/native/lfm3_attention.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RUDY_LFM3_KV_FP16_MAGIC UINT32_C(0x4B564831)

/* Experimental, separately owned FP16 storage, NOT yet used by full forward.
 * Resident values are IEEE binary16, converted from/to F32 with RNE.
 * Nonfinite/out-of-range input fails without publishing a KV slot.
 * The caller must zero-initialize cache, and must serialize all operations.
 */
typedef struct RudyLFM3Fp16KVCache {
    RudyLFM3AttentionConfig config;
    uint16_t* keys;  /* [capacity,kv_heads,head_dim], rotated K */
    uint16_t* values;
    uint64_t* positions;
    uint64_t next_position;
    size_t cached_tokens;
    uint32_t magic;
} RudyLFM3Fp16KVCache;

/* Out-param unchanged on failure. Budget includes both FP16 KV and position
 * array, but excludes metadata struct, process allocator overhead and model. */
bool rudy_lfm3_fp16_kv_required_bytes(const RudyLFM3AttentionConfig* config,
                                      size_t* out_bytes);
bool rudy_lfm3_fp16_kv_init(RudyLFM3Fp16KVCache* cache,
                           const RudyLFM3AttentionConfig* config,
                           size_t max_cache_bytes);
bool rudy_lfm3_fp16_kv_append(RudyLFM3Fp16KVCache* cache,
                             uint64_t position,
                             const float* rotated_key,
                             const float* value);
bool rudy_lfm3_fp16_kv_read(const RudyLFM3Fp16KVCache* cache,
                           uint64_t position, float* key, float* value,
                           size_t out_elements);
bool rudy_lfm3_fp16_kv_reset(RudyLFM3Fp16KVCache* cache);
void rudy_lfm3_fp16_kv_free(RudyLFM3Fp16KVCache* cache);

/* Exposed as independent conversion primitives for NumPy parity testing.
 * Reject NaN/Inf, overflow to infinity. Underflow rounds to signed zero. */
bool rudy_lfm3_fp16_from_f32(float in, uint16_t* bits);
float rudy_lfm3_fp16_to_f32(uint16_t bits);
/* Experimental physically lazy FP16 KV pages: the session's *configured*
 * capacity can be 256K without committing a 256K cache at initialization.
 * Page size 256 tokens; each allocated page keeps K/V plus exact positions.
 * Budget is a hard application-level payload+table+page-metadata limit,
 * not a process-wide RSS limit and not a guarantee of future append success.
 * Serial ownership; these are not automatic attention/forward hooks.
 */
#define RUDY_LFM3_FP16_PAGE_TOKENS 256u
#define RUDY_LFM3_PAGED_FP16_MAGIC UINT32_C(0x504B4831)
typedef struct RudyLFM3Fp16KVPage RudyLFM3Fp16KVPage;
typedef struct RudyLFM3PagedFp16KVCache {
    RudyLFM3AttentionConfig config;
    RudyLFM3Fp16KVPage** pages;
    size_t page_count;
    size_t allocated_bytes;
    size_t budget_bytes;
    uint64_t next_position;
    size_t cached_tokens;
    uint32_t magic;
} RudyLFM3PagedFp16KVCache;
bool rudy_lfm3_paged_fp16_kv_init(RudyLFM3PagedFp16KVCache* cache,
                                  const RudyLFM3AttentionConfig* config,
                                  size_t max_cache_bytes);
bool rudy_lfm3_paged_fp16_kv_append(RudyLFM3PagedFp16KVCache* cache,
                                    uint64_t position,
                                    const float* rotated_key,
                                    const float* value);
bool rudy_lfm3_paged_fp16_kv_read(
    const RudyLFM3PagedFp16KVCache* cache,uint64_t position,
    float* key,float* value,size_t out_elements);
/* Decode one query group's KV head rather than the entire 4-head row.
 * Either key or value may be NULL to skip that channel, never both.
 * On failed validation no output is modified. */
bool rudy_lfm3_paged_fp16_kv_read_head(
    const RudyLFM3PagedFp16KVCache* cache,uint64_t position,
    uint32_t kv_head,float* key,float* value,size_t out_elements);
size_t rudy_lfm3_paged_fp16_kv_allocated_bytes(
    const RudyLFM3PagedFp16KVCache* cache);
/* One-step, allocation-aware rollback point for a single causal append.
 * Includes overwritten SWA slot; restoring a newly allocated page releases
 * the page and refunds its accounting. No public output mutation on error.
 */
typedef struct RudyLFM3PagedFp16KVSnapshot {
    uint64_t next_position;
    uint64_t position_at_slot;
    size_t cached_tokens;
    uint16_t key[512];
    uint16_t value[512];
    bool had_page;
} RudyLFM3PagedFp16KVSnapshot;
bool rudy_lfm3_paged_fp16_kv_checkpoint(
    const RudyLFM3PagedFp16KVCache* cache,
    RudyLFM3PagedFp16KVSnapshot* snapshot);
bool rudy_lfm3_paged_fp16_kv_rollback(
    RudyLFM3PagedFp16KVCache* cache,
    const RudyLFM3PagedFp16KVSnapshot* snapshot);
bool rudy_lfm3_paged_fp16_kv_reset(RudyLFM3PagedFp16KVCache* cache);
void rudy_lfm3_paged_fp16_kv_free(RudyLFM3PagedFp16KVCache* cache);

#ifdef __cplusplus
}
#endif
#endif
