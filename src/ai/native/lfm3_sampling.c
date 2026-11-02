#include "rudy/ai/native/lfm3_sampling.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

enum { RUDY_LFM3_GREEDY_MAX_WORKERS = 8 };

typedef struct RudyLFM3GreedyTask {
    const RudyLFM3ModelDescriptor* model;
    const float* hidden;
    uint64_t start;
    uint64_t end;
    float best_score;
    uint64_t best_token;
    bool ok;
} RudyLFM3GreedyTask;

static bool valid_sampling_input(const RudyLFM3ModelDescriptor* model,
                                 const float* norm, uint64_t* token, float* score) {
    if (!model || !norm || !token || !score ||
        !model->is_fully_validated ||
        model->lifecycle_state != RUDY_LFM3_STATE_LOADED ||
        !model->base.is_tensor_bound ||
        model->base.embedding_dim != RUDY_LFM3_EMBEDDING_DIM ||
        model->base.vocab_size != RUDY_LFM3_VOCAB_SIZE ||
        !model->base.has_tied_lm_head ||
        !model->base.output_view.is_valid)
        return false;
    for (size_t i = 0; i < RUDY_LFM3_EMBEDDING_DIM; ++i)
        if (!isfinite(norm[i])) return false;
    return true;
}

/* Each task has exclusive output storage and a disjoint token range. Model
 * weights are read-only MMAP and norm is immutable during this function.
 * On failure, do not touch public output arguments. */
static void run_task(RudyLFM3GreedyTask* task) {
    task->ok = false;
    bool found = false;
    float best_score = 0.0f;
    uint64_t best_token = 0;
    for (uint64_t token = task->start; token < task->end; ++token) {
        float score = 0.f;
        if (!rudy_native_compute_logit(&task->model->base,
                                       task->hidden, token, &score) ||
            !isfinite(score))
            return;
        if (!found || score > best_score) {
            found = true;
            best_score = score;
            best_token = token;
        }
    }
    if (!found) return;
    task->best_score = best_score;
    task->best_token = best_token;
    task->ok = true;
}

#ifdef _WIN32
static unsigned __stdcall greedy_worker_thread(void* arg) {
    run_task((RudyLFM3GreedyTask*)arg);
    return 0u;
}
#else
static void* greedy_worker_thread(void* arg) {
    run_task((RudyLFM3GreedyTask*)arg);
    return NULL;
}
#endif

bool rudy_lfm3_greedy_top1_workers(const RudyLFM3ModelDescriptor* model,
                                   const float* final_normed,
                                   uint64_t* out_token,
                                   float* out_logit,
                                   uint32_t workers) {
    if (!valid_sampling_input(model, final_normed, out_token, out_logit) ||
        workers == 0 || workers > RUDY_LFM3_GREEDY_MAX_WORKERS ||
        workers > RUDY_LFM3_VOCAB_SIZE)
        return false;
    RudyLFM3GreedyTask task[RUDY_LFM3_GREEDY_MAX_WORKERS] = {0};
    const uint64_t vocab = RUDY_LFM3_VOCAB_SIZE;
    for (uint32_t i = 0; i < workers; ++i) {
        task[i].model = model;
        task[i].hidden = final_normed;
        task[i].start = (vocab * i) / workers;
        task[i].end = (vocab * (i + 1u)) / workers;
    }
#ifdef _WIN32
    HANDLE handles[RUDY_LFM3_GREEDY_MAX_WORKERS-1u] = {0};
    uint32_t started = 0;
    bool launched = true;
    for (uint32_t i = 1; i < workers; ++i) {
        uintptr_t handle = _beginthreadex(
            NULL, 0, greedy_worker_thread, &task[i], 0, NULL);
        if (!handle) { launched = false; break; }
        handles[started++] = (HANDLE)handle;
    }
    if (launched) run_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < started; ++i) {
        if (WaitForSingleObject(handles[i], INFINITE) != WAIT_OBJECT_0)
            joined = false;
        CloseHandle(handles[i]);
    }
    if (!launched || !joined) return false;
#else
    pthread_t threads[RUDY_LFM3_GREEDY_MAX_WORKERS-1u];
    uint32_t started = 0;
    bool launched = true;
    for (uint32_t i = 1; i < workers; ++i) {
        if (pthread_create(&threads[started], NULL, greedy_worker_thread,
                           &task[i]) != 0) { launched = false; break; }
        ++started;
    }
    if (launched) run_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < started; ++i)
        if (pthread_join(threads[i], NULL) != 0) joined = false;
    if (!launched || !joined) return false;
#endif
    bool found = false;
    float winner_score = 0.f;
    uint64_t winner_id = 0;
    for (uint32_t i = 0; i < workers; ++i) {
        if (!task[i].ok) return false;
        if (!found || task[i].best_score > winner_score ||
            (task[i].best_score == winner_score &&
             task[i].best_token < winner_id)) {
            winner_score = task[i].best_score;
            winner_id = task[i].best_token;
            found = true;
        }
    }
    if (!found) return false;
    *out_token = winner_id;
    *out_logit = winner_score;
    return true;
}

bool rudy_lfm3_greedy_top1(const RudyLFM3ModelDescriptor* model,
                           const float* final_normed,
                           uint64_t* out_token,
                           float* out_logit) {
#ifdef _WIN32
    const DWORD cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    const uint32_t nworkers = cores >= 4u ? 4u : (cores >= 2u ? 2u : 1u);
#else
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    const uint32_t nworkers = cores >= 4 ? 4u : (cores >= 2 ? 2u : 1u);
#endif
    return rudy_lfm3_greedy_top1_workers(model, final_normed, out_token,
                                        out_logit, nworkers);
}
