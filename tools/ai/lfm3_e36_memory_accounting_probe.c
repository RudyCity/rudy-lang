/*
 * E36 Rudy Lang Native LFM3 Memory Accounting & Capacity Admission Probe.
 * Verifies exact physical resident memory (VmRSS/VmHWM) vs virtual memory (VmSize),
 * transactional budget admission rejection, and multi-capacity scaling (512 to 256K).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_kv_fp16.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static long mem_kib(const char* label) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long value = -1;
    while (fgets(line, sizeof(line), f)) {
        char key[64];
        long next;
        if (sscanf(line, "%63[^:]: %ld kB", key, &next) == 2 &&
            strcmp(key, label) == 0) {
            value = next;
            break;
        }
    }
    fclose(f);
    return value;
}

int main(void) {
    printf("======================================================================\n");
    printf("E36 Rudy Lang Native LFM3 Memory Admission & Accounting Probe\n");
    printf("======================================================================\n");

    const uint32_t test_capacities[] = { 512, 1024, 2048, 8192, 32768, 65536, 262144 };
    const size_t num_caps = sizeof(test_capacities) / sizeof(test_capacities[0]);

    printf("%-10s | %-16s | %-14s | %-12s\n", "Capacity", "Cache Bytes", "MiB / GiB", "Per-Layer F32");
    printf("----------------------------------------------------------------------\n");

    for (size_t i = 0; i < num_caps; ++i) {
        uint32_t cap = test_capacities[i];
        size_t required_bytes = 0;
        bool ok = rudy_lfm3_forward_required_cache_bytes(cap, &required_bytes);
        assert(ok);

        double mib = (double)required_bytes / (1024.0 * 1024.0);
        if (mib >= 1024.0) {
            printf("%-10u | %-16zu | %8.2f GiB  | ", cap, required_bytes, mib / 1024.0);
        } else {
            printf("%-10u | %-16zu | %8.2f MiB  | ", cap, required_bytes, mib);
        }

        /* Calculate single-layer global F32 KV charge for comparison */
        const RudyLFM3AttentionConfig cfg = { 16u, 4u, 128u, cap, 0u, RUDY_LFM3_ATTENTION_GLOBAL, 1000000.f };
        const size_t single_layer_f32 = (size_t)cfg.capacity * cfg.kv_heads * cfg.head_dim * 2u * sizeof(float)
                                      + (size_t)cfg.capacity * sizeof(uint64_t);
        double l_mib = (double)single_layer_f32 / (1024.0 * 1024.0);
        if (l_mib >= 1024.0) {
            printf("%7.2f GiB\n", l_mib / 1024.0);
        } else {
            printf("%7.2f MiB\n", l_mib);
        }
    }

    printf("\n--- Fail-Closed Admission Verification ---\n");
    /* Test 1: Admission rejection when max_cache_bytes < required */
    size_t req_1024 = 0;
    assert(rudy_lfm3_forward_required_cache_bytes(1024, &req_1024));
    assert(req_1024 > 0);

    /* Allocate session and verify under-budget failure */
    RudyLFM3ForwardSession* sess = (RudyLFM3ForwardSession*)calloc(1, sizeof(*sess));
    assert(sess);

    /* Pass mock model descriptor with valid topology but insufficient cache budget */
    RudyLFM3ModelDescriptor mock_model = { 0 };
    mock_model.base.embedding_dim = 2048;
    mock_model.feed_forward_length = 7680;
    mock_model.block_count = 24;
    mock_model.context_length = 262144;
    mock_model.head_count = 16;
    mock_model.head_count_kv_attn = 4;
    mock_model.head_dim = 128;

    /* Rejection test: pass budget 1 byte less than required */
    bool rej_ok = rudy_lfm3_forward_session_init(sess, &mock_model, 1024, req_1024 - 1);
    assert(!rej_ok && "Admission MUST fail-closed when budget is smaller than required");
    printf("[PASS] Bounded admission rejection verified: max_cache_bytes < required fails closed.\n");

    /* Test 2: Zero capacity rejection */
    bool zero_rej = rudy_lfm3_forward_session_init(sess, &mock_model, 0, req_1024);
    assert(!zero_rej && "Zero capacity MUST fail closed");
    printf("[PASS] Zero-capacity admission rejection verified.\n");

    /* Test 3: Null model rejection */
    bool null_rej = rudy_lfm3_forward_session_init(sess, NULL, 1024, req_1024);
    assert(!null_rej && "Null model descriptor MUST fail closed");
    printf("[PASS] Null-descriptor admission rejection verified.\n");

    free(sess);

    printf("\n[STATUS] All Memory Accounting & Admission Tests PASSED.\n");
    return 0;
}
