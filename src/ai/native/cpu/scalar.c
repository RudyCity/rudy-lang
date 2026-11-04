#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#include "rudy/ai/native/cpu/scalar.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#include <time.h>
#endif
#endif

/* ========================================================================
 * 1. Half-Precision (FP16) & Brain-Float (BF16) Conversion Kernels
 * ======================================================================== */

float rudy_native_fp16_to_f32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x0001;
    uint32_t exp  = (h >> 10) & 0x001f;
    uint32_t mant = h & 0x03ff;

    if (exp == 0) {
        if (mant == 0) {
            uint32_t res = sign << 31;
            float f;
            memcpy(&f, &res, 4);
            return f;
        }
        while (!(mant & 0x0400)) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400;
    } else if (exp == 31) {
        uint32_t res = (sign << 31) | 0x7f800000 | (mant << 13);
        float f;
        memcpy(&f, &res, 4);
        return f;
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    uint32_t res = (sign << 31) | (exp << 23) | mant;
    float f;
    memcpy(&f, &res, 4);
    return f;
}

uint16_t rudy_native_f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000;
    int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x007fffff;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign; // Underflow to +/- 0.0
        }
        mant = (mant | 0x00800000) >> (1 - exp);
        // Round to nearest even
        mant = (mant + 0x00000fff + ((mant >> 13) & 1)) >> 13;
        return (uint16_t)(sign | mant);
    } else if (exp >= 31) {
        if (((u >> 23) & 0xff) == 255 && mant != 0) {
            // NaN
            return (uint16_t)(sign | 0x7e00 | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7c00); // +/- Inf
    }
    mant = (mant + 0x00000fff + ((mant >> 13) & 1)) >> 13;
    if (mant & 0x0400) {
        exp++;
        mant &= 0x03ff;
        if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

float rudy_native_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint16_t rudy_native_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    // Preserve NaN
    if ((u & 0x7fffffff) > 0x7f800000) {
        return (uint16_t)((u >> 16) | 0x0040); // Quiet NaN
    }
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1;
    uint32_t rounding_bias = 0x7fff + lsb;
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

bool rudy_native_scalar_convert_f16_to_f32(const uint16_t* src, float* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_fp16_to_f32(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_f32_to_f16(const float* src, uint16_t* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_f32_to_fp16(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_bf16_to_f32(const uint16_t* src, float* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_bf16_to_f32(src[i]);
    }
    return true;
}

bool rudy_native_scalar_convert_f32_to_bf16(const float* src, uint16_t* dst, uint64_t count) {
    if (!src || !dst || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        dst[i] = rudy_native_f32_to_bf16(src[i]);
    }
    return true;
}

/* ========================================================================
 * 2. Standard Float32 Matrix-Vector Multiplication (MatVec)
 * ======================================================================== */

bool rudy_native_scalar_matvec_f32(const float* weight,
                                   const float* input,
                                   const float* bias,
                                   float* output,
                                   uint64_t m_rows,
                                   uint64_t k_cols) {
    if (!weight || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    for (uint64_t r = 0; r < m_rows; ++r) {
        double sum = bias ? (double)bias[r] : 0.0;
        const float* w_row = weight + r * k_cols;
        for (uint64_t c = 0; c < k_cols; ++c) {
            sum += (double)w_row[c] * (double)input[c];
        }
        output[r] = (float)sum;
    }
    return true;
}

/* ========================================================================
 * 3. BitNet b1.58 I2_S Quantization, Dequantization & MatVec Kernels
 * ======================================================================== */

static const float k_map2bit[4] = { -1.0f, 0.0f, 1.0f, 0.0f };

static bool i2_s_span_params(uint64_t rows, uint64_t cols,
                              uint64_t* out_row_bytes, uint64_t* out_packed_bytes) {
    if (!rows || !cols || cols > UINT64_MAX - 127) return false;
    uint64_t blocks = (cols + 127) / 128;
    if (blocks > UINT64_MAX / 32) return false;
    uint64_t row_bytes = blocks * 32;
    if (rows > UINT64_MAX / row_bytes) return false;
    *out_row_bytes = row_bytes;
    *out_packed_bytes = rows * row_bytes;
    return true;
}

bool rudy_native_scalar_i2_s_get_scale_checked(const void* tensor_data,
                                                size_t tensor_bytes,
                                                uint64_t m_rows,
                                                uint64_t k_cols,
                                                float* out_scale) {
    if (!tensor_data || !out_scale) return false;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        packed_bytes > (uint64_t)tensor_bytes ||
        tensor_bytes - (size_t)packed_bytes < sizeof(float)) return false;
    float scale;
    memcpy(&scale, (const uint8_t*)tensor_data + (size_t)packed_bytes, sizeof(scale));
    if (!isfinite(scale) || scale <= 0.0f) return false;
    *out_scale = scale;
    return true;
}

bool rudy_native_scalar_dequantize_row_i2_s_checked(const void* src_packed,
                                                     size_t src_bytes,
                                                     float* dst,
                                                     size_t dst_capacity,
                                                     uint64_t elements,
                                                     float scale) {
    if (!src_packed || !dst || !isfinite(scale) || scale <= 0.0f ||
        elements == 0 || elements > dst_capacity) return false;
    uint64_t row_bytes, total_bytes;
    if (!i2_s_span_params(1, elements, &row_bytes, &total_bytes) ||
        row_bytes > (uint64_t)src_bytes) return false;
    return rudy_native_scalar_dequantize_row_i2_s(src_packed, dst, elements, scale);
}

bool rudy_native_scalar_row_dot_i2_s_checked(const void* row_packed,
                                              size_t src_bytes,
                                              const float* hidden,
                                              size_t hidden_capacity,
                                              uint64_t elements,
                                              float scale,
                                              float* out_score) {
    if (!row_packed || !hidden || !out_score || !isfinite(scale) ||
        scale <= 0.0f || elements == 0 || elements > hidden_capacity) return false;
    uint64_t row_bytes, total_bytes;
    if (!i2_s_span_params(1, elements, &row_bytes, &total_bytes) ||
        row_bytes > (uint64_t)src_bytes) return false;
    return rudy_native_scalar_row_dot_i2_s(row_packed, hidden, elements, scale, out_score);
}

bool rudy_native_scalar_matvec_i2_s_checked(const void* tensor_data,
                                             size_t tensor_bytes,
                                             const float* input,
                                             size_t input_capacity,
                                             float* output,
                                             size_t output_capacity,
                                             uint64_t m_rows,
                                             uint64_t k_cols) {
    if (!tensor_data || !input || !output ||
        k_cols > input_capacity || m_rows > output_capacity) return false;
    float scale;
    if (!rudy_native_scalar_i2_s_get_scale_checked(
            tensor_data, tensor_bytes, m_rows, k_cols, &scale)) return false;
    return rudy_native_scalar_matvec_i2_s_scale(
        tensor_data, input, NULL, output, m_rows, k_cols, scale);
}



float rudy_native_scalar_i2_s_get_scale(const void* tensor_data, uint64_t total_elements) {
    if (!tensor_data || total_elements == 0 ||
        total_elements > UINT64_MAX - 127) return 0.0f;
    const uint8_t* base = (const uint8_t*)tensor_data;
    uint64_t total_blocks = (total_elements + 127) / 128;
    if (total_blocks > UINT64_MAX / 32) return 0.0f;
    uint64_t packed_bytes = total_blocks * 32;
    float scale = 1.0f;
    memcpy(&scale, base + packed_bytes, sizeof(float));
    return (isfinite(scale) && scale > 0.0f) ? scale : 0.0f;
}

bool rudy_native_scalar_dequantize_row_i2_s(const void* src_packed,
                                            float* dst,
                                            uint64_t elements,
                                            float scale) {
    if (!src_packed || !dst || elements == 0) return false;

    const uint8_t* p = (const uint8_t*)src_packed;
    uint64_t done = 0;

    while (done < elements) {
        uint64_t rem = elements - done;
        uint64_t cols0 = rem > 32 ? 32 : rem;
        uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
        uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
        uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

        for (uint64_t gp = 0; gp < 32; ++gp) {
            uint8_t byte = p[(done / 4) + gp];
            uint8_t c0 = (byte >> 6) & 0x03;
            uint8_t c1 = (byte >> 4) & 0x03;
            uint8_t c2 = (byte >> 2) & 0x03;
            uint8_t c3 = (byte >> 0) & 0x03;

            if (gp < cols0) dst[done + 0 * 32 + gp] = scale * k_map2bit[c0];
            if (gp < cols1) dst[done + 1 * 32 + gp] = scale * k_map2bit[c1];
            if (gp < cols2) dst[done + 2 * 32 + gp] = scale * k_map2bit[c2];
            if (gp < cols3) dst[done + 3 * 32 + gp] = scale * k_map2bit[c3];
        }
        done += 128;
    }
    return true;
}

bool rudy_native_scalar_dequantize_tensor_i2_s(const void* src_tensor,
                                               float* dst,
                                               uint64_t m_rows,
                                               uint64_t k_cols) {
    if (!src_tensor || !dst || m_rows == 0 || k_cols == 0) return false;

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(src_tensor, total_elements);
    if (scale <= 0.0f) return false;

    const uint8_t* base = (const uint8_t*)src_tensor;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes)) return false;

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* row_src = base + r * row_bytes;
        float* row_dst = dst + r * k_cols;
        if (!rudy_native_scalar_dequantize_row_i2_s(row_src, row_dst, k_cols, scale)) {
            return false;
        }
    }
    return true;
}

bool rudy_native_scalar_row_dot_i2_s(const void* row_packed,
                                     const float* hidden,
                                     uint64_t elements,
                                     float scale,
                                     float* out_score) {
    if (!row_packed || !hidden || elements == 0 || !out_score) return false;

    const uint8_t* p = (const uint8_t*)row_packed;
    double sum = 0.0;
    uint64_t done = 0;

    while (done < elements) {
        uint64_t rem = elements - done;
        uint64_t cols0 = rem > 32 ? 32 : rem;
        uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
        uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
        uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

        for (uint64_t gp = 0; gp < 32; ++gp) {
            uint8_t byte = p[(done / 4) + gp];
            uint8_t c0 = (byte >> 6) & 0x03;
            uint8_t c1 = (byte >> 4) & 0x03;
            uint8_t c2 = (byte >> 2) & 0x03;
            uint8_t c3 = (byte >> 0) & 0x03;

            if (gp < cols0) sum += (double)k_map2bit[c0] * (double)hidden[done + 0 * 32 + gp];
            if (gp < cols1) sum += (double)k_map2bit[c1] * (double)hidden[done + 1 * 32 + gp];
            if (gp < cols2) sum += (double)k_map2bit[c2] * (double)hidden[done + 2 * 32 + gp];
            if (gp < cols3) sum += (double)k_map2bit[c3] * (double)hidden[done + 3 * 32 + gp];
        }
        done += 128;
    }

    *out_score = (float)(sum * (double)scale);
    return true;
}

/* Experimental BitNet F32 hot loop for complete 128-element I2_S blocks.
 * Preserve the original four additions per packed byte in their exact
 * chronological order; only remove the redundant tail/bounds decisions.
 * No change to scalar/reference default, exceptional-value handling or ABI. */
static bool rudy_native_row_dot_i2_s_fullblocks(
        const uint8_t* row, const float* hidden, uint64_t elements,
        float scale, float* out_score) {
    if (!row || !hidden || !out_score || !elements ||
        elements % 128u != 0u || !isfinite(scale) || scale <= 0.0f)
        return false;
    double sum = 0.0;
    for (uint64_t block = 0; block < elements / 128u; ++block) {
        const uint8_t* packed = row + block * 32u;
        const float* x = hidden + block * 128u;
        for (uint64_t i = 0; i < 32u; ++i) {
            const uint8_t byte = packed[i];
            sum += (double)k_map2bit[(byte >> 6) & 3u] * (double)x[i];
            sum += (double)k_map2bit[(byte >> 4) & 3u] * (double)x[i + 32u];
            sum += (double)k_map2bit[(byte >> 2) & 3u] * (double)x[i + 64u];
            sum += (double)k_map2bit[byte & 3u] * (double)x[i + 96u];
        }
    }
    *out_score = (float)(sum * (double)scale);
    return true;
}

#ifdef _WIN32
/* E27 process-wide admission for supplemental Windows pool workers.
 * Each independent calling thread still performs its own share of work.
 * A finite helper budget prevents N concurrent callers from creating
 * N*(requested-1) additional runnable workers.
 * This is NOT a general scheduler for the caller threads themselves. */
static volatile LONG g_bitnet_parallel_helpers_in_use = 0;
#ifdef RUDY_BITNET_E27_FAULT_TEST
static volatile LONG g_bitnet_e27_peak_helpers = 0;
static volatile LONG g_bitnet_e27_serial_fallbacks = 0;

long rudy_bitnet_e27_test_active_helpers(void) {
    return InterlockedCompareExchange(&g_bitnet_parallel_helpers_in_use, 0, 0);
}
long rudy_bitnet_e27_test_peak_helpers(void) {
    return InterlockedCompareExchange(&g_bitnet_e27_peak_helpers, 0, 0);
}
long rudy_bitnet_e27_test_serial_fallbacks(void) {
    return InterlockedCompareExchange(&g_bitnet_e27_serial_fallbacks, 0, 0);
}
void rudy_bitnet_e27_test_reset_metrics(void) {
    /* Tests reset counters only after every caller thread has joined. */
    InterlockedExchange(&g_bitnet_e27_peak_helpers, 0);
    InterlockedExchange(&g_bitnet_e27_serial_fallbacks, 0);
}
#endif

/* CPU_BUDGET is the ceiling on total (one caller + helpers) per projection.
 * The default is bounded by active logical processors and by the E26
 * maximum of 4. Explicit smaller settings support CPU-constrained hosts. */
static uint32_t bitnet_parallel_cpu_budget(void) {
    const char* env = getenv("RUDY_BITNET_PARALLEL_CPU_BUDGET");
    if (env) {
        if (env[0] >= '1' && env[0] <= '4' && env[1] == '\0')
            return (uint32_t)(env[0] - '0');
        /* An invalid explicitly provided CPU ceiling must never silently
         * restore a larger host default. Fail closed to caller-only work. */
        return 1u;
    }
    DWORD cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (!cores) return 1u;
    return cores < 4u ? (uint32_t)cores : 4u;
}

/* Best-effort, nonblocking reservation: reduce a 4-worker request to 2/3
 * workers when contention leaves fewer helpers, or return 0 for serial.
 * A successful reservation is released exactly once by the caller. */
static uint32_t bitnet_parallel_reserve_helpers(uint32_t desired_workers) {
    const uint32_t cpu_budget = bitnet_parallel_cpu_budget();
    if (cpu_budget < 2u) return 0u;
    const LONG capacity = (LONG)(cpu_budget - 1u);
    const LONG desired = (LONG)(desired_workers - 1u);
    for (;;) {
        const LONG in_use = InterlockedCompareExchange(
            &g_bitnet_parallel_helpers_in_use, 0, 0);
        if (in_use >= capacity) return 0u;
        LONG grant = capacity - in_use;
        if (grant > desired) grant = desired;
        if (InterlockedCompareExchange(
                &g_bitnet_parallel_helpers_in_use, in_use + grant,
                in_use) == in_use) {
#ifdef RUDY_BITNET_E27_FAULT_TEST
            /* Test-only high watermark, with a correct monotonic CAS. */
            const LONG active = in_use + grant;
            LONG observed = InterlockedCompareExchange(
                &g_bitnet_e27_peak_helpers, 0, 0);
            while (active > observed) {
                const LONG prior = InterlockedCompareExchange(
                    &g_bitnet_e27_peak_helpers, active, observed);
                if (prior == observed) break;
                observed = prior;
            }
#endif
            return (uint32_t)grant;
        }
    }
}

static void bitnet_parallel_release_helpers(uint32_t count) {
    if (count) InterlockedExchangeAdd(
        &g_bitnet_parallel_helpers_in_use, -(LONG)count);
}

/* E26 opt-in: Windows system-managed pool for independent I2_S output rows.
 * The caller retains every task and staging buffer until all callbacks join.
 * Only complete successful projections are copied into the public output.
 * This avoids global mutable scratch and cross-session ownership hazards. */
typedef struct RudyBitNetParallelF32Task {
    const uint8_t* base;
    const float* input;
    const float* bias;
    float* staged;
    uint64_t first_row;
    uint64_t last_row;
    uint64_t row_bytes;
    uint64_t columns;
    float scale;
    bool use_fullblocks;
    bool ok;
} RudyBitNetParallelF32Task;

static void bitnet_parallel_f32_execute(RudyBitNetParallelF32Task* task) {
    task->ok = false;
    for (uint64_t row = task->first_row; row < task->last_row; ++row) {
        float dot = 0.0f;
        const uint8_t* packed = task->base + row * task->row_bytes;
        const bool ok = task->use_fullblocks
            ? rudy_native_row_dot_i2_s_fullblocks(
                packed, task->input, task->columns, task->scale, &dot)
            : rudy_native_scalar_row_dot_i2_s(
                packed, task->input, task->columns, task->scale, &dot);
        if (!ok) return;
        task->staged[row] = dot + (task->bias ? task->bias[row] : 0.0f);
    }
    task->ok = true;
}

static void CALLBACK bitnet_parallel_f32_callback(
        PTP_CALLBACK_INSTANCE callback, void* context, PTP_WORK work) {
    (void)callback; (void)work;
    bitnet_parallel_f32_execute((RudyBitNetParallelF32Task*)context);
}

static bool bitnet_parallel_f32_checked(
        const uint8_t* base, const float* input, const float* bias,
        float* output, uint64_t rows, uint64_t cols, uint64_t row_bytes,
        float scale, bool use_fullblocks, uint32_t workers) {
    if (workers < 2u || workers > 4u || rows < workers ||
        rows > SIZE_MAX / sizeof(float)) return false;
#ifdef RUDY_BITNET_E27_FAULT_TEST
    /* Standalone-only allocation failure injection, absent in Rudy binary. */
    const char* fail_alloc = getenv("RUDY_BITNET_E27_TEST_FAIL_ALLOC");
    if (fail_alloc && strcmp(fail_alloc,"1") == 0) return false;
#endif
    float* staged = (float*)malloc((size_t)rows * sizeof(float));
    if (!staged) return false;
    RudyBitNetParallelF32Task tasks[4] = {0};
    PTP_WORK jobs[3] = {0};
    bool created = true;
    for (uint32_t i = 0; i < workers; ++i) {
        tasks[i].base = base;
        tasks[i].input = input;
        tasks[i].bias = bias;
        tasks[i].staged = staged;
        tasks[i].first_row = rows * i / workers;
        tasks[i].last_row = rows * (i + 1u) / workers;
        tasks[i].row_bytes = row_bytes;
        tasks[i].columns = cols;
        tasks[i].scale = scale;
        tasks[i].use_fullblocks = use_fullblocks;
        if (i > 0) {
#ifdef RUDY_BITNET_E27_FAULT_TEST
            /* Compiled exclusively into the standalone probe, never into
             * the Rudy production binary. Exercise fail-atomic cleanup. */
            const char* fail_at = getenv("RUDY_BITNET_E27_TEST_FAIL_WORK_AT");
            if (fail_at && fail_at[0] == (char)('0' + i) &&
                fail_at[1] == '\0') { created = false; break; }
#endif
            jobs[i-1u] = CreateThreadpoolWork(
                bitnet_parallel_f32_callback, &tasks[i], NULL);
            if (!jobs[i-1u]) { created = false; break; }
        }
    }
    /* Stage ALL work handles before submission. On creation failure,
     * there are no active callbacks and caller output remains unchanged. */
    if (!created) {
        for (uint32_t i = 1; i < workers; ++i)
            if (jobs[i-1u]) CloseThreadpoolWork(jobs[i-1u]);
        free(staged);
        return false;
    }
    for (uint32_t i = 1; i < workers; ++i)
        SubmitThreadpoolWork(jobs[i-1u]);
    bitnet_parallel_f32_execute(&tasks[0]);
    for (uint32_t i = 1; i < workers; ++i) {
        WaitForThreadpoolWorkCallbacks(jobs[i-1u], FALSE);
        CloseThreadpoolWork(jobs[i-1u]);
    }
    bool ok = true;
    for (uint32_t i = 0; i < workers; ++i)
        if (!tasks[i].ok) { ok = false; break; }
    if (ok) memcpy(output, staged, (size_t)rows * sizeof(float));
    free(staged);
    return ok;
}
#else /* POSIX E28: pthreads, bounded process-wide helper admission. */
/* Each caller always runs its own share; this is not a tenant scheduler or a
 * hard limit on the total number of concurrent calling threads. */
static atomic_int g_bitnet_posix_helpers = ATOMIC_VAR_INIT(0);
#ifdef RUDY_BITNET_E28_FAULT_TEST
static atomic_int g_bitnet_posix_peak = ATOMIC_VAR_INIT(0);
static atomic_int g_bitnet_posix_fallbacks = ATOMIC_VAR_INIT(0);
int rudy_bitnet_e28_test_active_helpers(void) {
    return atomic_load_explicit(&g_bitnet_posix_helpers, memory_order_acquire);
}
int rudy_bitnet_e28_test_peak_helpers(void) {
    return atomic_load_explicit(&g_bitnet_posix_peak, memory_order_acquire);
}
int rudy_bitnet_e28_test_serial_fallbacks(void) {
    return atomic_load_explicit(&g_bitnet_posix_fallbacks, memory_order_relaxed);
}
void rudy_bitnet_e28_test_reset_metrics(void) {
    atomic_store_explicit(&g_bitnet_posix_peak,0,memory_order_release);
    atomic_store_explicit(&g_bitnet_posix_fallbacks,0,memory_order_release);
}
#endif

#ifdef __linux__
/* Linux quota source is the process' real cgroup, not always the filesystem
 * root. The mountinfo root may already be a remapped container subtree.
 * Read every visible ancestor to honor tighter parent quotas. All paths
 * are local kernel metadata; reject traversal-like cgroup names anyway. */
static bool bitnet_linux_csv_has(const char* csv, const char* needle) {
    if (!csv || !needle) return false;
    const size_t n = strlen(needle);
    for (const char* token=csv;*token;) {
        const char* end=strchr(token,',');
        if (!end) end=token+strlen(token);
        if ((size_t)(end-token)==n && strncmp(token,needle,n)==0)
            return true;
        token=*end ? end+1 : end;
    }
    return false;
}

static bool bitnet_linux_cgroup_name_ok(const char* name) {
    if (!name || name[0]!='/') return false;
    for (const char* p=name;*p;++p) {
        if ((p==name || p[-1]=='/') && p[0]=='.' && p[1]=='.' &&
            (p[2]=='/' || p[2]=='\0')) return false;
        if (*p=='\\' || *p=='\n' || *p=='\r') return false;
    }
    return true;
}

static bool bitnet_linux_find_group(const char* file, bool unified,
                                    char* out, size_t capacity) {
    FILE* f=fopen(file,"r");
    if (!f) return false;
    char line[1024];
    bool found=false;
    while (fgets(line,sizeof(line),f)) {
        char* first=strchr(line,':');
        if (!first) continue;
        char* second=strchr(first+1,':');
        if (!second) continue;
        *second='\0';
        if ((unified && second==first+1) ||
            (!unified && bitnet_linux_csv_has(first+1,"cpu"))) {
            char* path=second+1;
            path[strcspn(path,"\r\n")]='\0';
            if (bitnet_linux_cgroup_name_ok(path) &&
                strlen(path)<capacity) {
                memcpy(out,path,strlen(path)+1);
                found=true;
                break;
            }
        }
    }
    fclose(f);
    return found;
}

/* Return a real cgroup mount's directory for the process. Root and
 * mountpoint are separate fields in /proc/self/mountinfo; never append a
 * full /proc/self/cgroup path to an already-remapped root. */
static bool bitnet_linux_find_mount(const char* mount_file,
                                    bool unified, const char* group,
                                    char* dir, size_t capacity,
                                    char* bound, size_t bound_capacity) {
    FILE* f=fopen(mount_file,"r");
    if (!f) return false;
    char line[2048];
    bool found=false;
    size_t best=0;
    while (fgets(line,sizeof(line),f)) {
        char* separator=strstr(line," - ");
        if (!separator) continue;
        char fs[32]={0}, mountroot[512]={0}, mountpoint[512]={0};
        char super[512]={0};
        if (sscanf(line,"%*s %*s %*s %511s %511s",mountroot,mountpoint)!=2 ||
            sscanf(separator+3,"%31s %*s %511s",fs,super)!=2) continue;
        if (unified ? strcmp(fs,"cgroup2")!=0 :
            (strcmp(fs,"cgroup")!=0 ||
             !bitnet_linux_csv_has(super,"cpu"))) continue;
        if (!bitnet_linux_cgroup_name_ok(mountroot) ||
            !bitnet_linux_cgroup_name_ok(mountpoint)) continue;
        const size_t prefix=strlen(mountroot);
        if (strncmp(group,mountroot,prefix)!=0) continue;
        if (prefix>1 && group[prefix]!='/' && group[prefix]!='\0')
            continue;
        const char* suffix=group+(prefix==1 ? 0 : prefix);
        if (prefix==1 && group[0]=='/') suffix=group+1;
        char candidate[1024];
        const int written=snprintf(candidate,sizeof(candidate),
            "%s%s%s",mountpoint,
            suffix[0] && suffix[0]!='/' ? "/" : "",suffix);
        if (written<0 || (size_t)written>=sizeof(candidate)) continue;
        if (strlen(candidate)>=capacity || strlen(mountpoint)>=bound_capacity)
            continue;
        if (!found || prefix>best) {
            strcpy(dir,candidate);
            strcpy(bound,mountpoint);
            best=prefix;
            found=true;
        }
    }
    fclose(f);
    return found;
}

static unsigned bitnet_linux_apply_quota(const char* dir,
                                         const char* bound,
                                         bool unified, unsigned budget) {
    char current[1024];
    if (strlen(dir)>=sizeof(current)) return budget;
    strcpy(current,dir);
    const size_t root_len=strlen(bound);
    if (strncmp(current,bound,root_len)!=0 ||
        (current[root_len]!='/' && current[root_len]!='\0'))
        return budget;
    while (strlen(current)>=root_len) {
        char path[1152];
        if (unified) {
            if (snprintf(path,sizeof(path),"%s/cpu.max",current) <
                (int)sizeof(path)) {
                FILE* f=fopen(path,"r");
                if (f) {
                    char quota[32]={0};
                    unsigned long long period=0;
                    if (fscanf(f,"%31s %llu",quota,&period)==2 &&
                        strcmp(quota,"max")!=0 && period) {
                        char* end=NULL;
                        const unsigned long long q=strtoull(quota,&end,10);
                        if (end && *end=='\0' && q>0) {
                            unsigned long long cap=q/period;
                            if (cap<1) cap=1;
                            if (cap<budget) budget=(unsigned)cap;
                        }
                    }
                    fclose(f);
                }
            }
        } else {
            char quota_path[1152];
            if (snprintf(path,sizeof(path),
                         "%s/cpu.cfs_period_us",current)<(int)sizeof(path) &&
                snprintf(quota_path,sizeof(quota_path),
                         "%s/cpu.cfs_quota_us",current)<(int)sizeof(quota_path)) {
                FILE* pf=fopen(path,"r");
                FILE* qf=fopen(quota_path,"r");
                unsigned long long period=0;
                long long quota=-1;
                if (pf && qf && fscanf(pf,"%llu",&period)==1 &&
                    fscanf(qf,"%lld",&quota)==1 && period && quota>0) {
                    unsigned long long cap=(unsigned long long)quota/period;
                    if (cap<1) cap=1;
                    if (cap<budget) budget=(unsigned)cap;
                }
                if (pf) fclose(pf);
                if (qf) fclose(qf);
            }
        }
        if (strlen(current)==root_len) break;
        char* slash=strrchr(current,'/');
        if (!slash || (size_t)(slash-current)<root_len) break;
        if ((size_t)(slash-current)==root_len) current[root_len]='\0';
        else *slash='\0';
    }
    return budget;
}

static unsigned bitnet_linux_cgroup_budget_from(
        const char* group_file,const char* mount_file,unsigned max_budget) {
    unsigned budget=max_budget;
    /* v2 and v1 can both be mounted; honoring the minimum of any visible
     * parent quotas is safe, and supports v1 WSL as well as pure v2 hosts. */
    for (unsigned kind=0;kind<2u;++kind) {
        const bool unified=kind==0;
        char group[512],dir[1024],bound[512];
        if (bitnet_linux_find_group(group_file,unified,group,sizeof(group)) &&
            bitnet_linux_find_mount(mount_file,unified,group,
                                    dir,sizeof(dir),bound,sizeof(bound)))
            budget=bitnet_linux_apply_quota(dir,bound,unified,budget);
    }
    return budget;
}
/* E30: re-read cgroup metadata at most once per 50 ms per calling thread.
 * Cgroup quota is sampled independently of affinity/manual caps, since
 * both of those constraints are evaluated on EVERY invocation. Unlike a
 * process-global TTL, a thread-local cache requires no hot-path locks and
 * cannot create shared-state data races between independent tenant callers.
 * A dynamic quota reduction can be reflected up to 50ms later; this is not
 * instantaneous cgroup enforcement, which remains the Linux scheduler's job. */
#define BITNET_LINUX_QUOTA_CACHE_NS UINT64_C(50000000)
typedef struct RudyBitNetLinuxQuotaCache {
    uint64_t last_sample_ns;
    unsigned quota_budget;
    bool valid;
} RudyBitNetLinuxQuotaCache;

static unsigned bitnet_linux_cached_quota_from(
        const char* group_file, const char* mount_file,
        uint64_t now_ns, RudyBitNetLinuxQuotaCache* cache) {
    if (cache->valid && now_ns>=cache->last_sample_ns &&
        now_ns-cache->last_sample_ns<BITNET_LINUX_QUOTA_CACHE_NS)
        return cache->quota_budget;
    const unsigned fresh=bitnet_linux_cgroup_budget_from(
        group_file,mount_file,4u);
    cache->quota_budget=fresh;
    cache->last_sample_ns=now_ns;
    cache->valid=true;
    return fresh;
}

static _Thread_local RudyBitNetLinuxQuotaCache g_bitnet_linux_quota_cache;
static unsigned bitnet_linux_cached_runtime_quota(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC,&now)!=0 ||
        now.tv_sec<0 || now.tv_nsec<0 || now.tv_nsec>=1000000000L) {
        /* A broken clock never authorizes using a potentially old quota. */
        return bitnet_linux_cgroup_budget_from(
            "/proc/self/cgroup","/proc/self/mountinfo",4u);
    }
    const uint64_t seconds=(uint64_t)now.tv_sec;
    if (seconds>(UINT64_MAX-(uint64_t)now.tv_nsec)/UINT64_C(1000000000))
        return bitnet_linux_cgroup_budget_from(
            "/proc/self/cgroup","/proc/self/mountinfo",4u);
    const uint64_t now_ns=seconds*UINT64_C(1000000000)+
                          (uint64_t)now.tv_nsec;
    return bitnet_linux_cached_quota_from(
        "/proc/self/cgroup","/proc/self/mountinfo",
        now_ns,&g_bitnet_linux_quota_cache);
}
#ifdef RUDY_BITNET_E28_FAULT_TEST
unsigned rudy_bitnet_e29_test_budget_from(const char* group_file,
        const char* mount_file,unsigned max_budget) {
    return bitnet_linux_cgroup_budget_from(group_file,mount_file,max_budget);
}
static RudyBitNetLinuxQuotaCache g_bitnet_e30_fixture_cache;
void rudy_bitnet_e30_test_reset_quota_cache(void) {
    memset(&g_bitnet_e30_fixture_cache,0,sizeof(g_bitnet_e30_fixture_cache));
}
unsigned rudy_bitnet_e30_test_cached_quota_from(
        const char* group_file,const char* mount_file,uint64_t now_ns) {
    return bitnet_linux_cached_quota_from(group_file,mount_file,
        now_ns,&g_bitnet_e30_fixture_cache);
}
unsigned rudy_bitnet_e30_test_uncached_runtime_quota(void) {
    return bitnet_linux_cgroup_budget_from(
        "/proc/self/cgroup","/proc/self/mountinfo",4u);
}
unsigned rudy_bitnet_e30_test_cached_runtime_quota(void) {
    return bitnet_linux_cached_runtime_quota();
}
#endif
#endif

/* Worker request is a ceiling, never permission to exceed online CPUs,
 * affinity/cpuset or readable nested cgroup v1/v2 quota. */
static unsigned bitnet_posix_cpu_budget(void) {
    const char* option = getenv("RUDY_BITNET_PARALLEL_CPU_BUDGET");
    /* An explicit setting is a cap, never permission to exceed a detected
     * container quota or the number of online processors. */
    unsigned requested = 4u;
    if (option) {
        if (option[0] >= '1' && option[0] <= '4' && option[1] == '\0')
            requested = (unsigned)(option[0] - '0');
        else
            return 1u;
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned budget = online > 0 ? (online < 4 ? (unsigned)online : 4u) : 1u;
#ifdef __linux__
    /* sched_getaffinity includes effective cpuset restriction and taskset.
     * This can be smaller than sysconf(_SC_NPROCESSORS_ONLN). */
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    if (sched_getaffinity(0,sizeof(affinity),&affinity)==0) {
        const int effective=CPU_COUNT(&affinity);
        if (effective>0 && (unsigned)effective<budget)
            budget=(unsigned)effective;
    }
    const unsigned quota_budget=bitnet_linux_cached_runtime_quota();
    if (quota_budget<budget) budget=quota_budget;
#endif
    return requested < budget ? requested : budget;
}

#if defined(__linux__) && defined(RUDY_BITNET_E28_FAULT_TEST)
unsigned rudy_bitnet_e29_test_effective_budget(void) {
    return bitnet_posix_cpu_budget();
}
#endif

static unsigned bitnet_posix_reserve_helpers(unsigned requested_workers) {
    const unsigned budget = bitnet_posix_cpu_budget();
    if (budget < 2u || requested_workers < 2u) return 0u;
    const int max_extra = (int)(budget-1u);
    const int want = (int)(requested_workers-1u);
    int prior = atomic_load_explicit(&g_bitnet_posix_helpers,memory_order_relaxed);
    for (;;) {
        if (prior >= max_extra) return 0u;
        const int room = max_extra - prior;
        const int grant = want < room ? want : room;
        if (atomic_compare_exchange_weak_explicit(
                &g_bitnet_posix_helpers, &prior, prior+grant,
                memory_order_acq_rel, memory_order_relaxed)) {
#ifdef RUDY_BITNET_E28_FAULT_TEST
            const int active = prior + grant;
            int prev = atomic_load_explicit(&g_bitnet_posix_peak,memory_order_relaxed);
            while (active > prev &&
                   !atomic_compare_exchange_weak_explicit(
                       &g_bitnet_posix_peak,&prev,active,
                       memory_order_relaxed,memory_order_relaxed)) {}
#endif
            return (unsigned)grant;
        }
    }
}

static void bitnet_posix_release_helpers(unsigned count) {
    if (count) atomic_fetch_sub_explicit(
        &g_bitnet_posix_helpers,(int)count,memory_order_release);
}

typedef struct RudyBitNetPosixTask {
    const uint8_t* packed;
    const float* input;
    const float* bias;
    float* staged;
    uint64_t begin;
    uint64_t end;
    uint64_t row_bytes;
    uint64_t cols;
    float scale;
    bool fullblocks;
    bool ok;
} RudyBitNetPosixTask;

static void bitnet_posix_compute(RudyBitNetPosixTask* task) {
    task->ok = false;
    for (uint64_t r=task->begin;r<task->end;++r) {
        float dot=0.0f;
        const uint8_t* row=task->packed+r*task->row_bytes;
        const bool valid=task->fullblocks
            ? rudy_native_row_dot_i2_s_fullblocks(
                row,task->input,task->cols,task->scale,&dot)
            : rudy_native_scalar_row_dot_i2_s(
                row,task->input,task->cols,task->scale,&dot);
        if (!valid) return;
        task->staged[r]=dot+(task->bias ? task->bias[r] : 0.0f);
    }
    task->ok=true;
}
static void* bitnet_posix_worker(void* ctx) {
    bitnet_posix_compute((RudyBitNetPosixTask*)ctx);
    return NULL;
}
static bool bitnet_posix_parallel_checked(
        const uint8_t* packed,const float* input,const float* bias,
        float* output,uint64_t rows,uint64_t cols,uint64_t row_bytes,
        float scale,bool fullblocks,unsigned workers) {
    if (workers<2u || workers>4u || rows<workers ||
        rows>SIZE_MAX/sizeof(float)) return false;
#ifdef RUDY_BITNET_E28_FAULT_TEST
    const char* inject_alloc=getenv("RUDY_BITNET_E28_TEST_FAIL_ALLOC");
    if (inject_alloc && strcmp(inject_alloc,"1")==0) return false;
#endif
    float* staged=(float*)malloc((size_t)rows*sizeof(float));
    if (!staged) return false;
    RudyBitNetPosixTask tasks[4] = {0};
    pthread_t threads[3];
    unsigned started=0u;
    bool created=true;
    for (unsigned i=0;i<workers;++i) {
        tasks[i].packed=packed;
        tasks[i].input=input;
        tasks[i].bias=bias;
        tasks[i].staged=staged;
        tasks[i].begin=rows*i/workers;
        tasks[i].end=rows*(i+1u)/workers;
        tasks[i].row_bytes=row_bytes;
        tasks[i].cols=cols;
        tasks[i].scale=scale;
        tasks[i].fullblocks=fullblocks;
        if (i>0) {
#ifdef RUDY_BITNET_E28_FAULT_TEST
            const char* inject_thread=getenv("RUDY_BITNET_E28_TEST_FAIL_THREAD_AT");
            if (inject_thread && inject_thread[0]==(char)('0'+i) &&
                inject_thread[1]=='\0') { created=false; break; }
#endif
            if (pthread_create(&threads[i-1u],NULL,
                               bitnet_posix_worker,&tasks[i]) != 0) {
                created=false;
                break;
            }
            ++started;
        }
    }
    if (created) bitnet_posix_compute(&tasks[0]);
    bool joined=true;
    for (unsigned i=0;i<started;++i)
        if (pthread_join(threads[i],NULL)!=0) joined=false;
    /* On a valid joinable pthread created by this function, join cannot
     * fail except runtime corruption. Do not release shared memory while
     * task ownership is uncertain. Such a case is unrecoverable and aborts. */
    if (!joined) abort();
    bool ok=created;
    if (ok)
        for (unsigned i=0;i<workers;++i)
            if (!tasks[i].ok) { ok=false; break; }
    if (ok) memcpy(output,staged,(size_t)rows*sizeof(float));
    free(staged);
    return ok;
}
#endif /* _WIN32 */

bool rudy_native_scalar_matvec_i2_s_scale(const void* weight_i2_s,
                                                const float* input,
                                                const float* bias,
                                                float* output,
                                                uint64_t m_rows,
                                                uint64_t k_cols,
                                                float scale) {
    if (!weight_i2_s || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    const uint8_t* base = (const uint8_t*)weight_i2_s;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        !isfinite(scale) || scale <= 0.0f) return false;

    const char* option = getenv("RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32");
    const bool use_fullblocks = k_cols % 128u == 0u && option &&
                                 strcmp(option, "1") == 0;
#ifdef _WIN32
    const char* parallel = getenv("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32");
    if (parallel && k_cols % 128u == 0u && m_rows >= 1024u &&
        (strcmp(parallel, "2") == 0 || strcmp(parallel, "4") == 0)) {
        const uint32_t reserved = bitnet_parallel_reserve_helpers(
            (uint32_t)(parallel[0] - '0'));
        if (reserved) {
            const bool ok = bitnet_parallel_f32_checked(
                base,input,bias,output,m_rows,k_cols,row_bytes,
                scale,use_fullblocks,reserved + 1u);
            bitnet_parallel_release_helpers(reserved);
            return ok;
        }
        /* Budget exhausted: compute on caller, without queuing more pool
         * tasks or touching the global reservation counter. */
#ifdef RUDY_BITNET_E27_FAULT_TEST
        InterlockedIncrement(&g_bitnet_e27_serial_fallbacks);
#endif
    }
#else
    const char* parallel = getenv("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32");
    if (parallel && k_cols % 128u == 0u && m_rows >= 1024u &&
        (strcmp(parallel,"2")==0 || strcmp(parallel,"4")==0)) {
        const unsigned reserved=bitnet_posix_reserve_helpers(
            (unsigned)(parallel[0]-'0'));
        if (reserved) {
            const bool ok=bitnet_posix_parallel_checked(
                base,input,bias,output,m_rows,k_cols,row_bytes,scale,
                use_fullblocks,reserved+1u);
            bitnet_posix_release_helpers(reserved);
            return ok;
        }
#ifdef RUDY_BITNET_E28_FAULT_TEST
        atomic_fetch_add_explicit(&g_bitnet_posix_fallbacks,1,
                                  memory_order_relaxed);
#endif
    }
#endif
    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* row_ptr = base + r * row_bytes;
        float dot = 0.0f;
        const bool ok = use_fullblocks
            ? rudy_native_row_dot_i2_s_fullblocks(row_ptr,input,k_cols,scale,&dot)
            : rudy_native_scalar_row_dot_i2_s(row_ptr,input,k_cols,scale,&dot);
        if (!ok) return false;
        output[r] = dot + (bias ? bias[r] : 0.0f);
    }
    return true;
}

bool rudy_native_scalar_matvec_i2_s(const void* weight_i2_s,
                                    const float* input,
                                    const float* bias,
                                    float* output,
                                    uint64_t m_rows,
                                    uint64_t k_cols) {
    if (!weight_i2_s || !input || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    if (scale <= 0.0f) return false;
    return rudy_native_scalar_matvec_i2_s_scale(weight_i2_s, input, bias, output, m_rows, k_cols, scale);
}

bool rudy_native_scalar_quantize_row_i8_s(const float* src,
                                          int8_t* dst,
                                          uint64_t n,
                                          float* out_scale,
                                          int32_t* out_sum) {
    if (!src || !dst || n == 0 || !out_scale || !out_sum ||
        n > (uint64_t)(INT32_MAX / 128) || n > SIZE_MAX) return false;

    float amax = 0.0f;
    for (uint64_t i = 0; i < n; ++i) {
        if (!isfinite(src[i])) return false;
        float abs_v = fabsf(src[i]);
        if (abs_v > amax) amax = abs_v;
    }

    float s = (amax > 0.0f) ? 127.0f / amax : 0.0f;
    if (!isfinite(s)) return false;
    *out_scale = s;

    int32_t sum = 0;
    for (uint64_t i = 0; i < n; ++i) {
        float scaled = src[i] * s;
        if (!isfinite(scaled)) return false;
        if (scaled > 127.0f) scaled = 127.0f;
        if (scaled < -128.0f) scaled = -128.0f;
        int v = (int)roundf(scaled);
        dst[i] = (int8_t)v;
        sum += v;
    }
    *out_sum = sum;
    return true;
}

bool rudy_native_scalar_matvec_i2_s_i8_s_scale(const void* weight_i2_s,
                                                     const float* input_f32,
                                                     const float* bias,
                                                     float* output,
                                                     uint64_t m_rows,
                                                     uint64_t k_cols,
                                                     float weight_scale) {
    if (!weight_i2_s || !input_f32 || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    int8_t* q_act = (int8_t*)malloc(k_cols * sizeof(int8_t));
    if (!q_act) return false;

    float act_scale = 0.0f;
    int32_t act_sum = 0;
    if (!rudy_native_scalar_quantize_row_i8_s(input_f32, q_act, k_cols, &act_scale, &act_sum)) {
        free(q_act);
        return false;
    }

    if (act_scale <= 0.0f) {
        // Zero activation input
        for (uint64_t r = 0; r < m_rows; ++r) {
            output[r] = bias ? bias[r] : 0.0f;
        }
        free(q_act);
        return true;
    }

    const uint8_t* base = (const uint8_t*)weight_i2_s;
    uint64_t row_bytes, packed_bytes;
    if (!i2_s_span_params(m_rows, k_cols, &row_bytes, &packed_bytes) ||
        !isfinite(weight_scale) || weight_scale <= 0.0f) {
        free(q_act);
        return false;
    }
    float inv_act_scale = 1.0f / act_scale;

    for (uint64_t r = 0; r < m_rows; ++r) {
        const uint8_t* p = base + r * row_bytes;
        int64_t int_dot = 0;
        uint64_t done = 0;

        while (done < k_cols) {
            uint64_t rem = k_cols - done;
            uint64_t cols0 = rem > 32 ? 32 : rem;
            uint64_t cols1 = rem > 64 ? 32 : (rem > 32 ? rem - 32 : 0);
            uint64_t cols2 = rem > 96 ? 32 : (rem > 64 ? rem - 64 : 0);
            uint64_t cols3 = rem > 128 ? 32 : (rem > 96 ? rem - 96 : 0);

            static const int8_t k_map2bit_i8[4] = { -1, 0, 1, 0 };
            for (uint64_t gp = 0; gp < 32; ++gp) {
                uint8_t byte = p[(done / 4) + gp];
                int v0 = (int)k_map2bit_i8[(byte >> 6) & 0x03];
                int v1 = (int)k_map2bit_i8[(byte >> 4) & 0x03];
                int v2 = (int)k_map2bit_i8[(byte >> 2) & 0x03];
                int v3 = (int)k_map2bit_i8[(byte >> 0) & 0x03];

                if (gp < cols0) int_dot += (int64_t)v0 * (int64_t)q_act[done + 0 * 32 + gp];
                if (gp < cols1) int_dot += (int64_t)v1 * (int64_t)q_act[done + 1 * 32 + gp];
                if (gp < cols2) int_dot += (int64_t)v2 * (int64_t)q_act[done + 2 * 32 + gp];
                if (gp < cols3) int_dot += (int64_t)v3 * (int64_t)q_act[done + 3 * 32 + gp];
            }
            done += 128;
        }

        float dot_f = (float)int_dot * inv_act_scale * weight_scale;
        output[r] = dot_f + (bias ? bias[r] : 0.0f);
    }

    free(q_act);
    return true;
}

bool rudy_native_scalar_matvec_i2_s_i8_s(const void* weight_i2_s,
                                         const float* input_f32,
                                         const float* bias,
                                         float* output,
                                         uint64_t m_rows,
                                         uint64_t k_cols) {
    if (!weight_i2_s || !input_f32 || !output || m_rows == 0 || k_cols == 0) {
        return false;
    }

    if (m_rows > UINT64_MAX / k_cols) return false;
    uint64_t total_elements = m_rows * k_cols;
    float weight_scale = rudy_native_scalar_i2_s_get_scale(weight_i2_s, total_elements);
    if (weight_scale <= 0.0f) return false;
    return rudy_native_scalar_matvec_i2_s_i8_s_scale(weight_i2_s, input_f32, bias, output, m_rows, k_cols, weight_scale);
}

/* ========================================================================
 * 4. Root Mean Square Normalization (RMSNorm)
 * ======================================================================== */

bool rudy_native_scalar_rmsnorm(const float* input,
                                const float* weight,
                                float* output,
                                uint64_t dim,
                                float eps) {
    if (!input || !output || dim == 0 || !isfinite(eps) || eps <= 0.0f) {
        return false;
    }

    double sum_sq = 0.0;
    for (uint64_t i = 0; i < dim; ++i) {
        double val = (double)input[i];
        sum_sq += val * val;
    }

    if (isnan(sum_sq) || isinf(sum_sq)) {
        return false;
    }

    double mean_sq = sum_sq / (double)dim;
    float inv_rms = (float)(1.0 / sqrt(mean_sq + (double)eps));

    for (uint64_t i = 0; i < dim; ++i) {
        float w = weight ? weight[i] : 1.0f;
        if (!isfinite(w)) return false;
        output[i] = input[i] * inv_rms * w;
    }
    return true;
}

/* ========================================================================
 * 5. Rotary Position Embedding (RoPE)
 * ======================================================================== */

bool rudy_native_scalar_rope(float* q,
                             float* k,
                             uint64_t pos,
                             uint64_t n_heads,
                             uint64_t n_kv_heads,
                             uint64_t head_dim,
                             float theta) {
    if ((!q && !k) || head_dim == 0 || (head_dim % 2) != 0 ||
        !isfinite(theta) || theta <= 0.0f ||
        (q && n_heads == 0) || (k && n_kv_heads == 0)) {
        return false;
    }
    // BitNet b1.58 uses LLAMA_ROPE_TYPE_NEOX: split-half pairs
    // (i, i + head_dim/2), NOT interleaved pairs (2*i, 2*i+1).
    const uint64_t half = head_dim / 2;
    for (int side = 0; side < 2; ++side) {
        float* tensor = side ? k : q;
        uint64_t heads = side ? n_kv_heads : n_heads;
        if (!tensor) continue;
        for (uint64_t h = 0; h < heads; ++h) {
            float* head = tensor + h * head_dim;
            for (uint64_t i = 0; i < half; ++i) {
                double angle = (double)pos /
                    pow((double)theta, (double)(2 * i) / (double)head_dim);
                double c = cos(angle);
                double si = sin(angle);
                float x0 = head[i];
                float x1 = head[i + half];
                head[i]        = (float)((double)x0 * c - (double)x1 * si);
                head[i + half] = (float)((double)x0 * si + (double)x1 * c);
            }
        }
    }
    return true;
}

/* ========================================================================
 * 6. Numerically Stable Softmax
 * ======================================================================== */

bool rudy_native_scalar_softmax(float* x, uint64_t n) {
    if (!x || n == 0 || n > SIZE_MAX / sizeof(float)) return false;
    float max_val = -FLT_MAX;
    bool any_unmasked = false;
    for (uint64_t i = 0; i < n; ++i) {
        if (isinf(x[i]) && x[i] < 0.0f) continue;
        if (!isfinite(x[i])) return false;
        any_unmasked = true;
        if (x[i] > max_val) max_val = x[i];
    }
    if (!any_unmasked) {
        for (uint64_t i = 0; i < n; ++i) x[i] = 0.0f;
        return false;
    }
    double sum_exp = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const float exp_val = (isinf(x[i]) && x[i] < 0.0f)
                                ? 0.0f : expf(x[i] - max_val);
        x[i] = exp_val;
        sum_exp += (double)exp_val;
    }
    if (!isfinite(sum_exp) || sum_exp <= 0.0) return false;
    const float inv_sum = (float)(1.0 / sum_exp);
    for (uint64_t i = 0; i < n; ++i) x[i] *= inv_sum;
    return true;
}

/* ========================================================================
 * 7. Grouped-Query Attention (GQA) with Causal Masking
 * ======================================================================== */

bool rudy_native_scalar_gqa_causal_attention_scratch(const float* q,
                                                     const float* k_cache,
                                                     const float* v_cache,
                                                     float* output,
                                                     uint64_t n_heads,
                                                     uint64_t n_kv_heads,
                                                     uint64_t head_dim,
                                                     uint64_t seq_len,
                                                     uint64_t cur_pos,
                                                     float* score_scratch,
                                                     size_t score_scratch_capacity) {
    if (!q || !k_cache || !v_cache || !output || !score_scratch) return false;
    if (n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || seq_len == 0 || cur_pos >= seq_len) {
        return false;
    }
    if ((n_heads % n_kv_heads) != 0 ||
        n_heads > UINT64_MAX / head_dim ||
        n_kv_heads > UINT64_MAX / head_dim ||
        seq_len > UINT64_MAX / n_kv_heads ||
        seq_len * n_kv_heads > UINT64_MAX / head_dim ||
        cur_pos == UINT64_MAX) return false;

    uint64_t valid_len = cur_pos + 1;
    if (score_scratch_capacity < (size_t)valid_len) {
        return false; // Scratch buffer capacity exceeded
    }

    uint64_t group_size = n_heads / n_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    float* scores = score_scratch;

    for (uint64_t h_q = 0; h_q < n_heads; ++h_q) {
        uint64_t h_kv = h_q / group_size;
        const float* q_h = q + h_q * head_dim;
        float* out_h = output + h_q * head_dim;

        // 1. Compute dot-product scores for positions 0..cur_pos
        for (uint64_t t = 0; t <= cur_pos; ++t) {
            const float* k_t = k_cache + (t * n_kv_heads + h_kv) * head_dim;
            double dot = 0.0;
            for (uint64_t d = 0; d < head_dim; ++d) {
                dot += (double)q_h[d] * (double)k_t[d];
            }
            scores[t] = (float)(dot * (double)scale);
        }

        // 2. Safe softmax across causal window
        if (!rudy_native_scalar_softmax(scores, valid_len)) return false;

        // 3. Weighted accumulation over V vectors
        for (uint64_t d = 0; d < head_dim; ++d) {
            double val_sum = 0.0;
            for (uint64_t t = 0; t <= cur_pos; ++t) {
                const float* v_t = v_cache + (t * n_kv_heads + h_kv) * head_dim;
                val_sum += (double)scores[t] * (double)v_t[d];
            }
            out_h[d] = (float)val_sum;
        }
    }

    return true;
}

bool rudy_native_scalar_gqa_causal_attention(const float* q,
                                             const float* k_cache,
                                             const float* v_cache,
                                             float* output,
                                             uint64_t n_heads,
                                             uint64_t n_kv_heads,
                                             uint64_t head_dim,
                                             uint64_t seq_len,
                                             uint64_t cur_pos) {
    if (cur_pos >= seq_len || cur_pos == UINT64_MAX) return false;
    uint64_t valid_len = cur_pos + 1;
    float stack_scores[512];
    if (valid_len <= 512) {
        return rudy_native_scalar_gqa_causal_attention_scratch(
            q, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, cur_pos,
            stack_scores, 512);
    }
    float* scores = (float*)malloc(valid_len * sizeof(float));
    if (!scores) return false;
    bool ok = rudy_native_scalar_gqa_causal_attention_scratch(
        q, k_cache, v_cache, output, n_heads, n_kv_heads, head_dim, seq_len, cur_pos,
        scores, (size_t)valid_len);
    free(scores);
    return ok;
}

/* ========================================================================
 * 8. Residual Addition
 * ======================================================================== */

bool rudy_native_scalar_residual_add(const float* a,
                                     const float* b,
                                     float* out,
                                     uint64_t count,
                                     float alpha) {
    if (!a || !b || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        out[i] = a[i] + alpha * b[i];
    }
    return true;
}

/* ========================================================================
 * 9. ReLU-square Activation (Squared ReLU)
 * ======================================================================== */

bool rudy_native_scalar_relu2(const float* in, float* out, uint64_t count) {
    if (!in || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        float x = in[i];
        out[i] = (x > 0.0f) ? (x * x) : 0.0f;
    }
    return true;
}

bool rudy_native_scalar_ffn_relu2_gate(const float* gate,
                                       const float* up,
                                       float* out,
                                       uint64_t count) {
    if (!gate || !up || !out || count == 0) return false;
    for (uint64_t i = 0; i < count; ++i) {
        float g = gate[i];
        float r = (g > 0.0f) ? (g * g) : 0.0f;
        out[i] = r * up[i];
    }
    return true;
}

/* ========================================================================
 * 10. Tied LM Head & Logit Generation
 * ======================================================================== */

bool rudy_native_scalar_tied_lm_head_logits(const RudyNativeModelBinding* binding,
                                            const float* hidden_state,
                                            float* out_logits,
                                            uint64_t vocab_size) {
    if (!binding || !binding->is_tensor_bound || !hidden_state || !out_logits) {
        return false;
    }
    if (vocab_size == 0 || vocab_size > binding->vocab_size) {
        vocab_size = binding->vocab_size;
    }

    for (uint64_t tok = 0; tok < vocab_size; ++tok) {
        float logit = 0.0f;
        if (!rudy_native_compute_logit(binding, hidden_state, tok, &logit)) {
            return false;
        }
        out_logits[tok] = logit;
    }
    return true;
}

int32_t rudy_native_scalar_argmax(const float* logits, uint64_t count) {
    if (!logits || count == 0 || count > INT32_MAX) return -1;
    for (uint64_t i = 0; i < count; ++i) {
        if (isnan(logits[i])) return -1;
    }
    float max_v = logits[0];
    int32_t best_idx = 0;
    for (uint64_t i = 1; i < count; ++i) {
        if (logits[i] > max_v) {
            max_v = logits[i];
            best_idx = (int32_t)i;
        }
    }
    return best_idx;
}
