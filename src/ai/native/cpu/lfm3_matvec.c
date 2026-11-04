#include "rudy/ai/native/cpu/lfm3_matvec.h"
#ifndef _WIN32
#include "rudy/ai/native/cpu/lfm3_worker_policy.h"
#endif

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
#include <stdatomic.h>
#include <unistd.h>
#endif

#define RUDY_LFM3_MATVEC_MAX_WORKERS 8u
/* Most native LFM3 FFN projections have <=7680 rows; a 32 KiB bounded
 * caller-stack staging buffer avoids per-projection malloc/free. Larger
 * matrices retain the checked heap fallback and transactional publication. */
#define RUDY_LFM3_MATVEC_STACK_ROWS 8192u

#ifndef _WIN32
/* LFM3 native E32: opt-in process-wide helper admission. Each calling
 * thread computes its own shard. A nonblocking reservation bounds only the
 * extra pthreads, not the number of independent caller/model sessions. */
static atomic_int g_lfm3_extra_helpers = ATOMIC_VAR_INIT(0);
#ifdef RUDY_LFM3_E32_FAULT_TEST
static atomic_int g_lfm3_extra_peak = ATOMIC_VAR_INIT(0);
static atomic_int g_lfm3_serial_fallbacks = ATOMIC_VAR_INIT(0);
int rudy_lfm3_e32_test_active_helpers(void) {
    return atomic_load_explicit(&g_lfm3_extra_helpers,memory_order_acquire);
}
int rudy_lfm3_e32_test_peak_helpers(void) {
    return atomic_load_explicit(&g_lfm3_extra_peak,memory_order_relaxed);
}
int rudy_lfm3_e32_test_serial_fallbacks(void) {
    return atomic_load_explicit(&g_lfm3_serial_fallbacks,memory_order_relaxed);
}
void rudy_lfm3_e32_test_reset_metrics(void) {
    atomic_store_explicit(&g_lfm3_extra_peak,0,memory_order_release);
    atomic_store_explicit(&g_lfm3_serial_fallbacks,0,memory_order_release);
}
#endif
/* 1/2/4/8 means caller+helpers allowed for this process. Malformed input
 * fails closed to serial. Bound even an explicitly set value to the POSIX
 * detected host/affinity/cgroup policy (max 4), for small containers. */
static uint32_t lfm3_extra_worker_budget(const char* option) {
    uint32_t requested=1u;
    if(strcmp(option,"2")==0) requested=2u;
    else if(strcmp(option,"4")==0) requested=4u;
    else if(strcmp(option,"8")==0) requested=8u;
    else if(strcmp(option,"1")!=0) return 1u;
    const uint32_t detected=rudy_lfm3_default_posix_workers();
    return detected<requested ? detected : requested;
}
static uint32_t lfm3_reserve_extra_helpers(uint32_t requested,
                                            uint32_t cpu_budget) {
    if(requested<2u || cpu_budget<2u)return 0u;
    const int capacity=(int)(cpu_budget-1u);
    const int desired=(int)(requested-1u);
    int in_use=atomic_load_explicit(
        &g_lfm3_extra_helpers,memory_order_relaxed);
    for(;;) {
        if(in_use>=capacity)return 0u;
        const int room=capacity-in_use;
        const int granted=desired<room ? desired : room;
        if(atomic_compare_exchange_weak_explicit(
                &g_lfm3_extra_helpers,&in_use,in_use+granted,
                memory_order_acq_rel,memory_order_relaxed)) {
#ifdef RUDY_LFM3_E32_FAULT_TEST
            const int active=in_use+granted;
            int old=atomic_load_explicit(
                &g_lfm3_extra_peak,memory_order_relaxed);
            while(active>old && !atomic_compare_exchange_weak_explicit(
                    &g_lfm3_extra_peak,&old,active,
                    memory_order_relaxed,memory_order_relaxed)) {}
#endif
            return (uint32_t)granted;
        }
    }
}
static void lfm3_release_extra_helpers(uint32_t grant) {
    if(grant)
        atomic_fetch_sub_explicit(&g_lfm3_extra_helpers,
                                  (int)grant,memory_order_release);
}
#endif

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

/* Windows native threadpool reuses system-managed workers across matvecs.
 * Unlike per-call _beginthreadex, each work callback is lightweight and
 * independent calls can safely execute concurrently. Opt-in until full
 * model latency and CPU quota benchmarks are certified. */
static void CALLBACK lfm3_matvec_pool_worker(
        PTP_CALLBACK_INSTANCE instance, void* context, PTP_WORK work) {
    (void)instance;
    (void)work;
    execute_matvec_task((RudyLFM3MatvecTask*)context);
}

static bool use_win32_matvec_pool(void) {
    const char* env = getenv("RUDY_LFM3_EXPERIMENTAL_WINPOOL");
    return env && strcmp(env, "1") == 0;
}
#else
static void* lfm3_matvec_worker(void* arg) {
    execute_matvec_task((RudyLFM3MatvecTask*)arg);
    return NULL;
}
#endif

/* Scratch ownership is external to the dispatcher, which never releases
 * task storage until every successfully submitted worker has joined. */
static bool run_checked_matvec(const RudyNativeTensorView* weight,
                               const float* input, size_t columns,
                               float* output, size_t rows,
                               uint32_t workers, float* temp) {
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
    if (workers > 1u && use_win32_matvec_pool()) {
        PTP_WORK jobs[RUDY_LFM3_MATVEC_MAX_WORKERS-1u] = {0};
        bool created = true;
        for (uint32_t i = 1; i < workers; ++i) {
            jobs[i-1u] = CreateThreadpoolWork(
                lfm3_matvec_pool_worker, &task[i], NULL);
            if (!jobs[i-1u]) { created = false; break; }
        }
        /* Create every job before submitting any, so creation failure
         * never leaves detached workers accessing caller stack storage. */
        if (!created) {
            for (uint32_t i = 1; i < workers; ++i)
                if (jobs[i-1u]) CloseThreadpoolWork(jobs[i-1u]);
            return false;
        }
        for (uint32_t i = 1; i < workers; ++i)
            SubmitThreadpoolWork(jobs[i-1u]);
        execute_matvec_task(&task[0]);
        for (uint32_t i = 1; i < workers; ++i) {
            WaitForThreadpoolWorkCallbacks(jobs[i-1u], FALSE);
            CloseThreadpoolWork(jobs[i-1u]);
        }
    } else {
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
    if (!created || !joined) return false;
    }
#else
    pthread_t threads[RUDY_LFM3_MATVEC_MAX_WORKERS-1u];
    uint32_t started = 0;
    bool created = true;
    for (uint32_t i = 1; i < workers; ++i) {
#ifdef RUDY_LFM3_E32_FAULT_TEST
        /* Standalone-only resource failure injection; do not compile this
         * branch into Rudy's normal binary. */
        const char* fail=getenv("RUDY_LFM3_E32_TEST_FAIL_THREAD_AT");
        if(fail && fail[0]==(char)('0'+i) && fail[1]=='\0') {
            created=false;break;
        }
#endif
        if (pthread_create(&threads[started], NULL, lfm3_matvec_worker,
                           &task[i]) != 0) { created = false; break; }
        ++started;
    }
    if (created) execute_matvec_task(&task[0]);
    bool joined = true;
    for (uint32_t i = 0; i < started; ++i)
        if (pthread_join(threads[i], NULL) != 0) joined = false;
    /* Never release task scratch or admission permits if an OS worker
     * might still own them. Join failure here is unrecoverable: fail-stop. */
    if (!joined) abort();
    if (!created) return false;
#endif
    for (uint32_t i = 0; i < workers; ++i) {
        if (!task[i].ok) return false;
    }
    memcpy(output, temp, rows * sizeof(float));
    return true;
}

/* Isolate this 32 KiB local scratch from the default heap path's stack frame.
 * It is never sized from untrusted tensor metadata and lives through all
 * joins in run_checked_matvec. */
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static bool run_stack_matvec(const RudyNativeTensorView* weight,
                             const float* input, size_t columns,
                             float* output, size_t rows, uint32_t workers) {
    float scratch[RUDY_LFM3_MATVEC_STACK_ROWS];
    return run_checked_matvec(weight,input,columns,output,rows,workers,scratch);
}

bool rudy_lfm3_matvec_f32_checked(const RudyNativeTensorView* weight,
                                   const float* input,
                                   size_t columns, float* output,
                                   size_t rows, uint32_t workers) {
    if (!weight || !weight->is_valid || !weight->desc || !input || !output ||
        weight->desc->n_dims != 2 || weight->desc->dims[0] != columns ||
        weight->desc->dims[1] != rows || !columns || !rows ||
        workers == 0 || workers > RUDY_LFM3_MATVEC_MAX_WORKERS ||
        rows > SIZE_MAX / sizeof(float))
        return false;
    for (size_t j = 0; j < columns; ++j)
        if (!isfinite(input[j])) return false;

    if (workers > rows) workers = (uint32_t)rows;
#ifndef _WIN32
    uint32_t reserved=0u;
    const char* helper_opt=getenv("RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET");
    if(helper_opt && workers>1u) {
        const uint32_t budget=lfm3_extra_worker_budget(helper_opt);
        reserved=lfm3_reserve_extra_helpers(workers,budget);
        workers=reserved+1u;
#ifdef RUDY_LFM3_E32_FAULT_TEST
        if(!reserved)
            atomic_fetch_add_explicit(&g_lfm3_serial_fallbacks,1,
                                      memory_order_relaxed);
#endif
    }
#endif
    bool ok=false;
    const char* opt = getenv("RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH");
    if (rows <= RUDY_LFM3_MATVEC_STACK_ROWS &&
        opt && strcmp(opt, "1") == 0) {
        ok=run_stack_matvec(weight,input,columns,output,rows,workers);
    } else {
#ifdef RUDY_LFM3_E32_FAULT_TEST
        const char* fail_alloc=getenv("RUDY_LFM3_E32_TEST_FAIL_SCRATCH");
        float* scratch=fail_alloc && strcmp(fail_alloc,"1")==0
            ? NULL : (float*)malloc(rows*sizeof(float));
#else
        float* scratch = (float*)malloc(rows * sizeof(float));
#endif
        if (scratch) {
            ok=run_checked_matvec(
                weight,input,columns,output,rows,workers,scratch);
            free(scratch);
        }
    }
#ifndef _WIN32
    lfm3_release_extra_helpers(reserved);
#endif
    return ok;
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
    return rudy_lfm3_default_posix_workers();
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
