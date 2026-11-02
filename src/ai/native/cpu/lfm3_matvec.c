#include "rudy/ai/native/cpu/lfm3_matvec.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#define RUDY_LFM3_MATVEC_MAX_WORKERS 8u

typedef struct RudyLFM3MatvecTask {
    const RudyNativeTensorView* weight;
    const float* input;
    size_t columns;
    float* result;
    size_t begin_row;
    size_t end_row;
    bool ok;
} RudyLFM3MatvecTask;

static void execute_matvec_task(RudyLFM3MatvecTask* task) {
    task->ok = false;
    for (size_t row = task->begin_row; row < task->end_row; ++row) {
        if (!rudy_native_tensor_view_row_dot_f32(
                task->weight, (uint64_t)row, task->input,
                task->columns, &task->result[row]) ||
            !isfinite(task->result[row]))
            return;
    }
    task->ok = true;
}

#ifdef _WIN32
static unsigned __stdcall lfm3_matvec_worker(void* arg) {
    execute_matvec_task((RudyLFM3MatvecTask*)arg);
    return 0u;
}
#else
static void* lfm3_matvec_worker(void* arg) {
    execute_matvec_task((RudyLFM3MatvecTask*)arg);
    return NULL;
}
#endif

bool rudy_lfm3_matvec_f32_checked(const RudyNativeTensorView* weight,
                                  const float* input,
                                  size_t columns,
                                  float* output,
                                  size_t rows,
                                  uint32_t workers) {
    if (!weight || !weight->is_valid || !weight->desc || !input || !output ||
        weight->desc->n_dims != 2 || weight->desc->dims[0] != columns ||
        weight->desc->dims[1] != rows || !columns || !rows ||
        workers == 0 || workers > RUDY_LFM3_MATVEC_MAX_WORKERS ||
        rows > SIZE_MAX / sizeof(float))
        return false;
    for (size_t j = 0; j < columns; ++j)
        if (!isfinite(input[j])) return false;

    if (workers > rows) workers = (uint32_t)rows;
    float* temp = (float*)malloc(rows * sizeof(float));
    if (!temp) return false;

    RudyLFM3MatvecTask task[RUDY_LFM3_MATVEC_MAX_WORKERS] = {0};
    /* Quotient/remainder partition avoids multiplying attacker-controlled
     * tensor dimensions by up to eight before division (size_t overflow). */
    const size_t per_worker = rows / workers;
    const size_t remainder = rows % workers;
    size_t cursor = 0;
    for (uint32_t i = 0; i < workers; ++i) {
        task[i].weight = weight;
        task[i].input = input;
        task[i].columns = columns;
        task[i].result = temp;
        task[i].begin_row = cursor;
        cursor += per_worker + ((size_t)i < remainder ? 1u : 0u);
        task[i].end_row = cursor;
    }
#ifdef _WIN32
    HANDLE handles[RUDY_LFM3_MATVEC_MAX_WORKERS-1u] = {0};
    uint32_t launched_count = 0;
    bool created = true;
    for (uint32_t i = 1; i < workers; ++i) {
        uintptr_t h = _beginthreadex(NULL, 0, lfm3_matvec_worker,
                                     &task[i], 0, NULL);
        if (!h) { created = false; break; }
        handles[launched_count++] = (HANDLE)h;
    }
    if (created) execute_matvec_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < launched_count; ++i) {
        if (WaitForSingleObject(handles[i], INFINITE) != WAIT_OBJECT_0)
            joined = false;
        CloseHandle(handles[i]);
    }
    if (!created || !joined) {
        free(temp);
        return false;
    }
#else
    pthread_t threads[RUDY_LFM3_MATVEC_MAX_WORKERS-1u];
    uint32_t started = 0;
    bool created = true;
    for (uint32_t i = 1; i < workers; ++i) {
        if (pthread_create(&threads[started], NULL, lfm3_matvec_worker,
                           &task[i]) != 0) { created = false; break; }
        ++started;
    }
    if (created) execute_matvec_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < started; ++i)
        if (pthread_join(threads[i], NULL) != 0) joined = false;
    if (!created || !joined) {
        free(temp);
        return false;
    }
#endif
    for (uint32_t i = 0; i < workers; ++i) {
        if (!task[i].ok) { free(temp); return false; }
    }
    memcpy(output, temp, rows * sizeof(float));
    free(temp);
    return true;
}

static uint32_t choose_matvec_workers(void) {
    const char* env = getenv("RUDY_LFM3_MATVEC_WORKERS");
    if (env && *env) {
        if (strcmp(env, "1") == 0) return 1u;
        if (strcmp(env, "2") == 0) return 2u;
        if (strcmp(env, "4") == 0) return 4u;
        if (strcmp(env, "8") == 0) return 8u;
        /* Invalid values fail closed to resource-conservative serial. */
        return 1u;
    }
#ifdef _WIN32
    const DWORD cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return cores >= 4u ? 4u : (cores >= 2u ? 2u : 1u);
#else
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    return cores >= 4 ? 4u : (cores >= 2 ? 2u : 1u);
#endif
}

bool rudy_lfm3_matvec_f32_default(const RudyNativeTensorView* weight,
                                  const float* input,
                                  size_t columns,
                                  float* output,
                                  size_t rows) {
    const uint32_t workers = rows < 256u ? 1u : choose_matvec_workers();
    return rudy_lfm3_matvec_f32_checked(
        weight, input, columns, output, rows, workers);
}
