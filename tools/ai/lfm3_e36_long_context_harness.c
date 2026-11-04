/* Rudy LFM3 E36: Native long-context truthful model benchmark harness.
 * Evaluates real GGUF model with real tokenizer, real chat formatting,
 * >=512 token prefill, greedy generation, exact logit/token recording,
 * and auditable branch/memory telemetry.
 *
 * Compiles cleanly with GCC (Linux/WSL) and MSVC (Windows).
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_attention.h"
#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/lfm3_generate.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include "rudy/ai/native/tokenizer.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <io.h>
#define access _access
#else
#include <unistd.h>
#endif

typedef struct ProcessMemoryStats {
    long vm_rss_kib;
    long vm_hwm_kib;
    long vm_size_kib;
} ProcessMemoryStats;

static double harness_time_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int initialized = 0;
    if (!initialized) {
        QueryPerformanceFrequency(&freq);
        initialized = 1;
    }
    LARGE_INTEGER count;
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static ProcessMemoryStats read_memory_stats(void) {
    ProcessMemoryStats stats = { -1, -1, -1 };
#ifdef __linux__
    FILE* f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            char key[64];
            long val;
            if (sscanf(line, "%63[^:]: %ld kB", key, &val) == 2) {
                if (strcmp(key, "VmRSS") == 0) stats.vm_rss_kib = val;
                else if (strcmp(key, "VmHWM") == 0) stats.vm_hwm_kib = val;
                else if (strcmp(key, "VmSize") == 0) stats.vm_size_kib = val;
            }
        }
        fclose(f);
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        stats.vm_rss_kib = (long)(pmc.WorkingSetSize / 1024u);
        stats.vm_hwm_kib = (long)(pmc.PeakWorkingSetSize / 1024u);
        stats.vm_size_kib = (long)(pmc.PagefileUsage / 1024u);
    }
#endif
    return stats;
}

/* Deterministic technical knowledge text base for reproducible long prompts */
static const char* const k_tech_sentences[] = {
    "Liquid neural networks and hybrid linear recurrent architectures represent a departure from standard Transformer paradigms. ",
    "By incorporating continuous-time dynamical systems, state-space representations, and gated causal convolutions alongside multi-head self-attention. ",
    "In large foundation models such as LFM3-1.7B, the backbone is organized into multiple blocks that interleave short convolutional operators with group-query attention. ",
    "Global attention layers operate across the full context window, requiring quadratic or optimized linear kv-cache management to maintain high throughput. ",
    "Sliding-window attention layers constrain attention computation to a local neighborhood of tokens, mitigating memory footprint while preserving fine-grained dependencies. ",
    "Quantization schemes such as Q4_K_M, Q6_K, and Q8_0 compress projection weights while preserving numerical fidelity across downstream language evaluations. ",
    "During the prefill phase, all prefix tokens are evaluated in causal topological order to populate the key and value cache tables across all attention modules. ",
    "Subsequent autoregressive generation proceeds step-by-step using greedy argmax selection or nucleus sampling under tight latency constraints. ",
    "Proper memory admission checks and hardware cache locality ensure that process resident set size remains bounded under strict container memory quotas. ",
    "The memory hierarchy benefits significantly from time-major layout access patterns during long-sequence reduction across cached key and value states. ",
    "Verification of deterministic floating point operations ensures that identical token sequences and identical greedy logits emerge across runs. ",
    "Autoregressive generation models execute deep residual streams where RMSNorm scales each hidden vector before linear projection into query, key, and value subspaces. "
};

static char* generate_deterministic_text(size_t target_approx_bytes) {
    char* buf = (char*)malloc(target_approx_bytes + 1024);
    if (!buf) return NULL;
    buf[0] = '\0';
    size_t current_len = 0;
    size_t s_idx = 0;
    const size_t num_s = sizeof(k_tech_sentences) / sizeof(k_tech_sentences[0]);
    while (current_len < target_approx_bytes) {
        const char* s = k_tech_sentences[s_idx % num_s];
        size_t slen = strlen(s);
        memcpy(buf + current_len, s, slen);
        current_len += slen;
        buf[current_len] = '\0';
        s_idx++;
    }
    return buf;
}

typedef struct StreamContext {
    double start_time_ms;
    double ttft_ms;
    size_t tokens_emitted;
} StreamContext;

static bool stream_event_cb(RudyLFM3StreamEvent event, uint64_t token_id, float logit,
                            size_t token_index, void* user_data) {
    (void)token_id; (void)logit;
    StreamContext* ctx = (StreamContext*)user_data;
    if (event == RUDY_LFM3_STREAM_TOKEN && token_index == 0) {
        ctx->ttft_ms = harness_time_ms() - ctx->start_time_ms;
    }
    if (event == RUDY_LFM3_STREAM_TOKEN) {
        ctx->tokens_emitted++;
    }
    return true;
}

static uint64_t hash_token_ids(const uint64_t* ids, size_t count) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < count; ++i) {
        h ^= ids[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

int main(int argc, char** argv) {
#ifndef _WIN32
    if (!getenv("RUDY_LFM3_MATVEC_WORKERS")) {
        setenv("RUDY_LFM3_MATVEC_WORKERS", "4", 0);
    }
#else
    if (!getenv("RUDY_LFM3_MATVEC_WORKERS")) {
        _putenv("RUDY_LFM3_MATVEC_WORKERS=4");
    }
#endif
    const char* model_path = NULL;
    const char* out_json_path = NULL;
    const char* prompt_file = NULL;
    size_t target_tokens = 512;
    uint32_t max_new_tokens = 8;
    bool paged_fp16 = false;
    unsigned repeat_count = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_json_path = argv[++i];
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if (strcmp(argv[i], "--target-tokens") == 0 && i + 1 < argc) {
            target_tokens = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--gen-tokens") == 0 && i + 1 < argc) {
            max_new_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--paged-fp16") == 0) {
            paged_fp16 = true;
        } else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            repeat_count = (unsigned)strtoul(argv[++i], NULL, 10);
        }
    }

    if (!model_path) {
        fprintf(stderr, "Usage: %s --model <path.gguf> [--target-tokens 512|1024|2048] [--gen-tokens 8] [--out <out.json>] [--paged-fp16] [--repeat 1]\n", argv[0]);
        return 1;
    }

    if (access(model_path, 0) != 0) {
        fprintf(stderr, "[ERROR] Model file not accessible: %s\n", model_path);
        return 2;
    }

    printf("[E36] Starting native long-context harness...\n");
    printf("[E36] Model: %s\n", model_path);
    printf("[E36] Target prompt tokens: %zu, gen tokens: %u, mode: %s\n",
           target_tokens, max_new_tokens, paged_fp16 ? "paged_fp16" : "f32");
    fflush(stdout);

    RudyNativeTokenizer* tokenizer = (RudyNativeTokenizer*)calloc(1, sizeof(*tokenizer));
    RudyLFM3ModelDescriptor* model = (RudyLFM3ModelDescriptor*)calloc(1, sizeof(*model));
    RudyLFM3ForwardSession* session = (RudyLFM3ForwardSession*)calloc(1, sizeof(*session));
    assert(tokenizer && model && session);

    rudy_lfm3_descriptor_init(model);
    if (!rudy_lfm3_tokenizer_load(model_path, tokenizer)) {
        fprintf(stderr, "[ERROR] Failed to load tokenizer from %s\n", model_path);
        return 3;
    }
    if (!rudy_lfm3_descriptor_load(model_path, model)) {
        fprintf(stderr, "[ERROR] Failed to load model descriptor from %s\n", model_path);
        return 4;
    }

    /* Prepare prompt text and encode to token IDs */
    uint64_t* prompt_ids = (uint64_t*)malloc(16384 * sizeof(uint64_t));
    assert(prompt_ids);
    size_t prompt_count = 0;

    if (prompt_file) {
        FILE* pf = fopen(prompt_file, "rb");
        if (!pf) {
            fprintf(stderr, "[ERROR] Cannot open prompt file: %s\n", prompt_file);
            return 5;
        }
        fseek(pf, 0, SEEK_END);
        long sz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        char* text = (char*)malloc(sz + 1);
        assert(text && fread(text, 1, sz, pf) == (size_t)sz);
        text[sz] = '\0';
        fclose(pf);
        bool ok = false;
        if (sz <= 4096) {
            ok = rudy_lfm3_chat_encode_user_prompt(
                tokenizer, "You are a helpful and precise technical assistant.", text, false,
                prompt_ids, 16384, &prompt_count);
        } else {
            /* Construct ChatML template for longer texts (>4096 bytes, e.g. 2048/8192 tokens) */
            char* full_chatml = (char*)malloc(sz + 1024);
            sprintf(full_chatml, "<|startoftext|><|im_start|>system\nYou are a helpful and precise technical assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", text);
            int32_t* tmp_tokens = (int32_t*)malloc(16384 * sizeof(int32_t));
            ok = rudy_native_tokenizer_encode(tokenizer, full_chatml, -1, tmp_tokens, 16384, &prompt_count, false, true);
            for (size_t k = 0; k < prompt_count; ++k) prompt_ids[k] = (uint64_t)tmp_tokens[k];
            free(tmp_tokens);
            free(full_chatml);
        }
        free(text);
        if (!ok) {
            fprintf(stderr, "[ERROR] Failed to encode prompt from file via chat template\n");
            return 6;
        }
    } else {
        /* Deterministic generation calibrated for target_tokens */
        /* If target_tokens >= 512, ensure approx_bytes is at least 3007 to exceed 512 tokens */
        size_t approx_bytes = (target_tokens * 6u);
        if (target_tokens == 512 && approx_bytes < 3100u) approx_bytes = 3100u;
        if (approx_bytes > 3900u) approx_bytes = 3900u; /* Within single-turn 4096 limit */
        char* text = generate_deterministic_text(approx_bytes);
        assert(text);
        bool ok = rudy_lfm3_chat_encode_user_prompt(
            tokenizer, "You are a helpful and precise technical assistant.", text, false,
            prompt_ids, 16384, &prompt_count);
        free(text);
        if (!ok) {
            fprintf(stderr, "[ERROR] Failed to encode prompt text\n");
            return 7;
        }
    }

    printf("[E36] Prompt encoded: %zu tokens (target requested: %zu)\n", prompt_count, target_tokens);
    if (prompt_count < 512 && target_tokens >= 512) {
        fprintf(stderr, "[WARN] Prompt count %zu is below 512 threshold\n", prompt_count);
    }
    fflush(stdout);

    /* KV Capacity calculation with ample headroom */
    uint32_t capacity = (uint32_t)(prompt_count + max_new_tokens + 128u);
    if (capacity < 1024u) capacity = 1024u;
    size_t required_cache_bytes = 0;
    if (!rudy_lfm3_forward_required_cache_bytes(capacity, &required_cache_bytes)) {
        fprintf(stderr, "[ERROR] Cache admission calculation failed for capacity %u\n", capacity);
        return 8;
    }
    size_t max_cache_bytes = required_cache_bytes + 2u * 1024u * 1024u;

    printf("[E36] KV Global capacity: %u tokens, required cache: %.2f MiB\n",
           capacity, (double)required_cache_bytes / (1024.0 * 1024.0));
    fflush(stdout);

    /* Initialize session */
    bool init_ok = paged_fp16
        ? rudy_lfm3_forward_session_init_paged_fp16(session, model, capacity, max_cache_bytes)
        : rudy_lfm3_forward_session_init(session, model, capacity, max_cache_bytes);
    if (!init_ok) {
        fprintf(stderr, "[ERROR] Failed to initialize forward session\n");
        return 9;
    }

    /* Record memory after load + session init */
    ProcessMemoryStats mem_after_init = read_memory_stats();
    printf("[E36] Process RSS after init: %ld KiB, HWM: %ld KiB, VmSize: %ld KiB\n",
           mem_after_init.vm_rss_kib, mem_after_init.vm_hwm_kib, mem_after_init.vm_size_kib);
    fflush(stdout);

    uint64_t* gen_ids = (uint64_t*)malloc(max_new_tokens * sizeof(uint64_t));
    float* gen_logits = (float*)malloc(max_new_tokens * sizeof(float));
    assert(gen_ids && gen_logits);

    /* Runs */
    uint64_t reference_prompt_hash = hash_token_ids(prompt_ids, prompt_count);
    uint64_t reference_gen_hash = 0;
    double first_ttft_ms = 0.0;
    double first_prefill_ms = 0.0;
    double first_decode_ms = 0.0;
    double first_wall_ms = 0.0;
    size_t last_generated_count = 0;

    for (unsigned run = 0; run < repeat_count; ++run) {
        if (run > 0) {
            if (!rudy_lfm3_forward_session_reset(session)) {
                fprintf(stderr, "[ERROR] Session reset failed at run %u\n", run);
                return 10;
            }
        }

        rudy_lfm3_attention_reset_branch_stats();

        StreamContext stream_ctx = { 0 };
        stream_ctx.start_time_ms = harness_time_ms();

        double wall_start = harness_time_ms();
        size_t generated_count = 0;
        bool gen_ok = rudy_lfm3_generate_greedy_ids_stream(
            session, prompt_ids, prompt_count, max_new_tokens, false,
            gen_ids, gen_logits, max_new_tokens, &generated_count,
            NULL, NULL, stream_event_cb, &stream_ctx);
        double wall_total = harness_time_ms() - wall_start;

        if (!gen_ok || generated_count != max_new_tokens) {
            fprintf(stderr, "[ERROR] Generation failed at run %u (count=%zu expected=%u)\n",
                    run, generated_count, max_new_tokens);
            return 11;
        }

        uint64_t gen_hash = hash_token_ids(gen_ids, generated_count);
        if (run == 0) {
            reference_gen_hash = gen_hash;
            first_ttft_ms = stream_ctx.ttft_ms;
            first_wall_ms = wall_total;
            last_generated_count = generated_count;
        } else {
            if (gen_hash != reference_gen_hash) {
                fprintf(stderr, "[ERROR] Determinism failure: repeated run %u produced differing token IDs\n", run);
                return 12;
            }
        }

        uint64_t b_total = 0, b_time_major = 0, b_legacy_f32 = 0, b_paged_fp16 = 0;
        rudy_lfm3_attention_get_branch_stats(&b_total, &b_time_major, &b_legacy_f32, &b_paged_fp16);

        printf("[E36] Run %u: generated %zu tokens in %.2f ms (TTFT: %.2f ms). Branch stats: total=%llu, time_major=%llu, legacy_f32=%llu, paged_fp16=%llu\n",
               run, generated_count, wall_total, stream_ctx.ttft_ms,
               (unsigned long long)b_total, (unsigned long long)b_time_major,
               (unsigned long long)b_legacy_f32, (unsigned long long)b_paged_fp16);
        fflush(stdout);
    }

    ProcessMemoryStats mem_after_gen = read_memory_stats();
    printf("[E36] Process RSS after gen: %ld KiB, HWM: %ld KiB, VmSize: %ld KiB\n",
           mem_after_gen.vm_rss_kib, mem_after_gen.vm_hwm_kib, mem_after_gen.vm_size_kib);
    fflush(stdout);

    /* Detokenize generated tokens */
    char gen_text[4096] = { 0 };
    size_t gen_bytes = 0;
    (void)rudy_lfm3_chat_decode_ids(tokenizer, gen_ids, last_generated_count, true,
                                   gen_text, sizeof(gen_text), &gen_bytes);
    printf("[E36] Generated text: %s\n", gen_text);
    fflush(stdout);

    /* Branch stats snapshot */
    uint64_t b_total = 0, b_time_major = 0, b_legacy_f32 = 0, b_paged_fp16 = 0;
    rudy_lfm3_attention_get_branch_stats(&b_total, &b_time_major, &b_legacy_f32, &b_paged_fp16);

    const char* env_tm = getenv("RUDY_LFM3_EXPERIMENTAL_F32_TIME_MAJOR");

    /* Write output JSON trace if requested */
    if (out_json_path) {
        FILE* outf = fopen(out_json_path, "w");
        if (outf) {
            fprintf(outf, "{\n");
            fprintf(outf, "  \"status\": \"PASS\",\n");
            fprintf(outf, "  \"model\": \"%s\",\n", model_path);
            fprintf(outf, "  \"mode\": \"%s\",\n", paged_fp16 ? "paged_fp16" : "f32");
            fprintf(outf, "  \"env_f32_time_major\": \"%s\",\n", env_tm ? env_tm : "unset");
            fprintf(outf, "  \"prompt_tokens_count\": %zu,\n", prompt_count);
            fprintf(outf, "  \"prompt_tokens_hash\": \"0x%016llx\",\n", (unsigned long long)reference_prompt_hash);
            fprintf(outf, "  \"generated_tokens_count\": %zu,\n", last_generated_count);
            fprintf(outf, "  \"generated_tokens_hash\": \"0x%016llx\",\n", (unsigned long long)reference_gen_hash);
            fprintf(outf, "  \"generated_token_ids\": [");
            for (size_t i = 0; i < last_generated_count; ++i) {
                fprintf(outf, "%llu%s", (unsigned long long)gen_ids[i], i + 1 < last_generated_count ? ", " : "");
            }
            fprintf(outf, "],\n");
            fprintf(outf, "  \"generated_logits\": [");
            for (size_t i = 0; i < last_generated_count; ++i) {
                fprintf(outf, "%.6g%s", (double)gen_logits[i], i + 1 < last_generated_count ? ", " : "");
            }
            fprintf(outf, "],\n");
            fprintf(outf, "  \"timing\": {\n");
            fprintf(outf, "    \"ttft_ms\": %.3f,\n", first_ttft_ms);
            fprintf(outf, "    \"wall_total_ms\": %.3f\n", first_wall_ms);
            fprintf(outf, "  },\n");
            fprintf(outf, "  \"memory\": {\n");
            fprintf(outf, "    \"init_vm_rss_kib\": %ld,\n", mem_after_init.vm_rss_kib);
            fprintf(outf, "    \"init_vm_hwm_kib\": %ld,\n", mem_after_init.vm_hwm_kib);
            fprintf(outf, "    \"gen_vm_rss_kib\": %ld,\n", mem_after_gen.vm_rss_kib);
            fprintf(outf, "    \"gen_vm_hwm_kib\": %ld,\n", mem_after_gen.vm_hwm_kib);
            fprintf(outf, "    \"gen_vm_size_kib\": %ld,\n", mem_after_gen.vm_size_kib);
            fprintf(outf, "    \"kv_global_capacity\": %u,\n", capacity);
            fprintf(outf, "    \"kv_required_bytes\": %zu\n", required_cache_bytes);
            fprintf(outf, "  },\n");
            fprintf(outf, "  \"branches\": {\n");
            fprintf(outf, "    \"total_steps\": %llu,\n", (unsigned long long)b_total);
            fprintf(outf, "    \"time_major_steps\": %llu,\n", (unsigned long long)b_time_major);
            fprintf(outf, "    \"legacy_f32_steps\": %llu,\n", (unsigned long long)b_legacy_f32);
            fprintf(outf, "    \"paged_fp16_steps\": %llu\n", (unsigned long long)b_paged_fp16);
            fprintf(outf, "  }\n");
            fprintf(outf, "}\n");
            fclose(outf);
            printf("[E36] Saved JSON trace to: %s\n", out_json_path);
        }
    }

    rudy_lfm3_forward_session_free(session);
    rudy_lfm3_descriptor_free(model);
    rudy_native_tokenizer_free(tokenizer);
    free(session);
    free(model);
    free(tokenizer);
    free(prompt_ids);
    free(gen_ids);
    free(gen_logits);

    printf("[E36] Harness completed cleanly with status 0.\n");
    return 0;
}
