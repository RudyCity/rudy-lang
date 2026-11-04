#include "rudy/ai/native/lfm3_sampling.h"
#ifndef _WIN32
#include "rudy/ai/native/cpu/lfm3_worker_policy.h"
#endif

#include <float.h>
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

typedef struct RudyLFM3Top5Task {
    const RudyLFM3ModelDescriptor* model;
    const float* hidden;
    uint64_t start;
    uint64_t end;
    float score[5];
    uint64_t token[5];
    bool ok;
} RudyLFM3Top5Task;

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

static void top5_insert(float score, uint64_t token,
                        float out_score[5], uint64_t out_token[5]) {
    size_t pos = 5u;
    for (size_t i = 0; i < 5u; ++i) {
        if (score > out_score[i] ||
            (score == out_score[i] && token < out_token[i])) {
            pos = i;
            break;
        }
    }
    if (pos == 5u) return;
    for (size_t i = 4u; i > pos; --i) {
        out_score[i] = out_score[i - 1u];
        out_token[i] = out_token[i - 1u];
    }
    out_score[pos] = score;
    out_token[pos] = token;
}

static void run_top5_task(RudyLFM3Top5Task* task) {
    task->ok = false;
    for (size_t i = 0; i < 5u; ++i) {
        task->score[i] = -FLT_MAX;
        task->token[i] = UINT64_MAX;
    }
    for (uint64_t token = task->start; token < task->end; ++token) {
        float score = 0.f;
        if (!rudy_native_compute_logit(&task->model->base,
                                       task->hidden, token, &score) ||
            !isfinite(score))
            return;
        top5_insert(score, token, task->score, task->token);
    }
    task->ok = task->token[0] != UINT64_MAX;
}

#ifdef _WIN32
static unsigned __stdcall greedy_worker_thread(void* arg) {
    run_task((RudyLFM3GreedyTask*)arg);
    return 0u;
}
static unsigned __stdcall top5_worker_thread(void* arg) {
    run_top5_task((RudyLFM3Top5Task*)arg);
    return 0u;
}
#else
static void* greedy_worker_thread(void* arg) {
    run_task((RudyLFM3GreedyTask*)arg);
    return NULL;
}
static void* top5_worker_thread(void* arg) {
    run_top5_task((RudyLFM3Top5Task*)arg);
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
    const uint32_t nworkers = rudy_lfm3_default_posix_workers();
#endif
    return rudy_lfm3_greedy_top1_workers(model, final_normed, out_token,
                                        out_logit, nworkers);
}

bool rudy_lfm3_top5_workers(const RudyLFM3ModelDescriptor* model,
                            const float* final_normed,
                            uint64_t out_tokens[5],
                            float out_logits[5],
                            uint32_t workers) {
    uint64_t dummy_token = 0;
    float dummy_score = 0.f;
    if (!out_tokens || !out_logits ||
        !valid_sampling_input(model, final_normed, &dummy_token, &dummy_score) ||
        workers == 0 || workers > RUDY_LFM3_GREEDY_MAX_WORKERS)
        return false;
    RudyLFM3Top5Task task[RUDY_LFM3_GREEDY_MAX_WORKERS] = {0};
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
            NULL, 0, top5_worker_thread, &task[i], 0, NULL);
        if (!handle) { launched = false; break; }
        handles[started++] = (HANDLE)handle;
    }
    if (launched) run_top5_task(&task[0]);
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
        if (pthread_create(&threads[started], NULL, top5_worker_thread,
                           &task[i]) != 0) { launched = false; break; }
        ++started;
    }
    if (launched) run_top5_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < started; ++i)
        if (pthread_join(threads[i], NULL) != 0) joined = false;
    if (!launched || !joined) return false;
#endif
    float merged_score[5] = {-FLT_MAX,-FLT_MAX,-FLT_MAX,-FLT_MAX,-FLT_MAX};
    uint64_t merged_token[5] = {UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    for (uint32_t w = 0; w < workers; ++w) {
        if (!task[w].ok) return false;
        for (size_t i = 0; i < 5u; ++i)
            top5_insert(task[w].score[i], task[w].token[i],
                        merged_score, merged_token);
    }
    if (merged_token[4] == UINT64_MAX) return false;
    for (size_t i = 0; i < 5u; ++i) {
        out_tokens[i] = merged_token[i];
        out_logits[i] = merged_score[i];
    }
    return true;
}
