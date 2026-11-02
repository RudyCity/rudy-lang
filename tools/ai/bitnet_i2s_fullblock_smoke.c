#include "rudy/ai/native/cpu/scalar.h"
#include "rudy/ai/native/model.h"

/* Standalone kernel probe links scalar.c without the complete model binder.
 * This unused symbol is referenced by another scalar.c function, but is
 * never invoked by the five isolated I2_S matvec tests below. */
bool rudy_native_compute_logit(const RudyNativeModelBinding* model,
                               const float* x, uint64_t token,
                               float* result) {
    (void)model; (void)x; (void)token; (void)result;
    return false;
}
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
long rudy_bitnet_e27_test_active_helpers(void);
long rudy_bitnet_e27_test_peak_helpers(void);
long rudy_bitnet_e27_test_serial_fallbacks(void);
void rudy_bitnet_e27_test_reset_metrics(void);
#endif

static double now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, tick;
    assert(QueryPerformanceFrequency(&freq));
    assert(QueryPerformanceCounter(&tick));
    return (double)tick.QuadPart*1000.0/(double)freq.QuadPart;
#else
    return (double)clock()*1000.0/CLOCKS_PER_SEC;
#endif
}

static void mode(bool optimized) {
#ifdef _WIN32
    assert(_putenv_s("RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32", optimized ? "1" : "0") == 0);
#else
    assert(setenv("RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32", optimized ? "1" : "0", 1) == 0);
#endif
}
static void parallel_mode(unsigned workers) {
#ifdef _WIN32
    char count[8];
    assert(snprintf(count,sizeof(count),"%u",workers)>0);
    assert(_putenv_s("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32",count)==0);
#else
    (void)workers;
#endif
}
#ifdef _WIN32
typedef struct BitNetConcurrentProbe {
    const uint8_t* weights;
    const float* input;
    const float* expected;
    size_t rows;
    size_t cols;
    float scale;
    bool passed;
} BitNetConcurrentProbe;
static unsigned __stdcall bitnet_parallel_caller(void* ptr) {
    BitNetConcurrentProbe* probe = (BitNetConcurrentProbe*)ptr;
    float* output = (float*)malloc(probe->rows*sizeof(float));
    if (!output) return 1;
    probe->passed = true;
    for (int trial=0;trial<5;++trial) {
        if (!rudy_native_scalar_matvec_i2_s_scale(
                probe->weights,probe->input,NULL,output,
                probe->rows,probe->cols,probe->scale) ||
            memcmp(probe->expected,output,probe->rows*sizeof(float))!=0) {
            probe->passed = false;
            break;
        }
    }
    free(output);
    return probe->passed ? 0 : 1;
}
#endif

#ifdef _WIN32
static void e27_cpu_budget(unsigned budget) {
    char arg[8] = {0};
    assert(snprintf(arg,sizeof(arg),"%u",budget)>0);
    assert(_putenv_s("RUDY_BITNET_PARALLEL_CPU_BUDGET",arg)==0);
}
static void e27_creation_fail_at(unsigned helper_id) {
    char arg[8] = {0};
    if (helper_id)
        assert(snprintf(arg,sizeof(arg),"%u",helper_id)>0);
    assert(_putenv_s("RUDY_BITNET_E27_TEST_FAIL_WORK_AT",arg)==0);
}
static void e27_budget_and_failure_tests(
        const uint8_t* weights,const float* x,
        const float* expected,size_t rows,size_t cols,float scale) {
    if (rows<1024u || cols%128u) return;
    float* result=(float*)malloc(rows*sizeof(float));
    assert(result);
    mode(true);
    parallel_mode(4);
    for (unsigned budget=1u;budget<=4u;budget*=2u) {
        e27_cpu_budget(budget);
        rudy_bitnet_e27_test_reset_metrics();
        assert(rudy_native_scalar_matvec_i2_s_scale(
            weights,x,NULL,result,rows,cols,scale));
        assert(memcmp(expected,result,rows*sizeof(float))==0);
        assert(rudy_bitnet_e27_test_active_helpers()==0);
        assert(rudy_bitnet_e27_test_peak_helpers()==(long)(budget-1u));
        if(budget==1u) assert(rudy_bitnet_e27_test_serial_fallbacks()==1);
        printf("[PASS] E27 budget=%u peak_extra_helpers=%ld "
               "serial_fallbacks=%ld rows=%zu cols=%zu\n",
               budget,rudy_bitnet_e27_test_peak_helpers(),
               rudy_bitnet_e27_test_serial_fallbacks(),rows,cols);
    }
    e27_cpu_budget(4);
    for (unsigned fail=1u;fail<=2u;++fail) {
        e27_creation_fail_at(fail);
        for (size_t i=0;i<rows;++i) result[i]=12345.f;
        assert(!rudy_native_scalar_matvec_i2_s_scale(
            weights,x,NULL,result,rows,cols,scale));
        for (size_t i=0;i<rows;++i) assert(result[i]==12345.f);
        assert(rudy_bitnet_e27_test_active_helpers()==0);
        printf("[PASS] E27 injected work-creation failure at helper %u, "
               "unchanged public output, no leaked helper reservations\n",fail);
    }
    e27_creation_fail_at(0);
    assert(_putenv_s("RUDY_BITNET_E27_TEST_FAIL_ALLOC","1")==0);
    for(size_t i=0;i<rows;++i) result[i]=12345.f;
    assert(!rudy_native_scalar_matvec_i2_s_scale(
        weights,x,NULL,result,rows,cols,scale));
    for(size_t i=0;i<rows;++i) assert(result[i]==12345.f);
    assert(rudy_bitnet_e27_test_active_helpers()==0);
    assert(_putenv_s("RUDY_BITNET_E27_TEST_FAIL_ALLOC","")==0);
    printf("[PASS] E27 injected staged-output allocation failure, "
           "no helper leak, no public output mutation\n");

    assert(_putenv_s("RUDY_BITNET_PARALLEL_CPU_BUDGET","invalid")==0);
    rudy_bitnet_e27_test_reset_metrics();
    assert(rudy_native_scalar_matvec_i2_s_scale(
        weights,x,NULL,result,rows,cols,scale));
    assert(memcmp(expected,result,rows*sizeof(float))==0);
    assert(rudy_bitnet_e27_test_peak_helpers()==0);
    assert(rudy_bitnet_e27_test_serial_fallbacks()==1);
    assert(rudy_bitnet_e27_test_active_helpers()==0);
    printf("[PASS] E27 invalid CPU budget fails closed to serial\n");

    e27_cpu_budget(4);
    assert(rudy_native_scalar_matvec_i2_s_scale(
        weights,x,NULL,result,rows,cols,scale));
    assert(memcmp(expected,result,rows*sizeof(float))==0);
    assert(rudy_bitnet_e27_test_active_helpers()==0);
    free(result);
}
#endif

static void run_case(size_t rows, size_t cols) {
    const size_t rb = ((cols + 127u) / 128u) * 32u;
    const size_t size = rb * rows + sizeof(float);
    uint8_t* weights = (uint8_t*)malloc(size);
    float* x = (float*)malloc(cols*sizeof(float));
    float* legacy = (float*)malloc(rows*sizeof(float));
    float* opt = (float*)malloc(rows*sizeof(float));
    float* bias = (float*)malloc(rows*sizeof(float));
    assert(weights && x && legacy && opt && bias);
    uint32_t state=0x123459u;
    for(size_t i=0;i<size-sizeof(float);++i) {
        state=state*1664525u+1013904223u;
        weights[i]=(uint8_t)(state>>24);
    }
    const float scale=0.375f;
    memcpy(weights+size-sizeof(float),&scale,sizeof(float));
    for(size_t i=0;i<cols;++i)
        x[i]=(float)((int)(i*17u%191u)-95)/103.0f;
    for(size_t i=0;i<rows;++i)
        bias[i]=(float)((int)(i%17u)-8)/32.0f;

    parallel_mode(0);
    mode(false);
    assert(rudy_native_scalar_matvec_i2_s_scale(
        weights,x,NULL,legacy,rows,cols,scale));
    mode(true);
    assert(rudy_native_scalar_matvec_i2_s_scale(
        weights,x,NULL,opt,rows,cols,scale));
    for(size_t i=0;i<rows;++i) {
        if(memcmp(&legacy[i],&opt[i],sizeof(float))!=0) {
            fprintf(stderr,"MISMATCH rows=%zu cols=%zu index=%zu ref=%.9g opt=%.9g\n",
                    rows,cols,i,(double)legacy[i],(double)opt[i]);
            exit(2);
        }
    }
#ifdef _WIN32
    e27_budget_and_failure_tests(weights,x,legacy,rows,cols,scale);
#endif
    /* E26: Windows native pool 2 / 4 workers, both legacy dot and
     * experimental fullblock dot, exact comparison against serial reference.
     * Also verify that invalid scale cannot corrupt sentinel output. */
    for (unsigned workers=2u;workers<=4u;workers+=2u) {
        parallel_mode(workers);
        for (unsigned variant=0;variant<2u;++variant) {
            mode(variant!=0);
            assert(rudy_native_scalar_matvec_i2_s_scale(
                weights,x,NULL,opt,rows,cols,scale));
            assert(memcmp(legacy,opt,rows*sizeof(float))==0);
            for(size_t j=0;j<rows;++j) opt[j]=12345.f;
            assert(!rudy_native_scalar_matvec_i2_s_scale(
                weights,x,NULL,opt,rows,cols,-1.0f));
            for(size_t j=0;j<rows;++j) assert(opt[j]==12345.f);
        }
        parallel_mode(0);
        mode(false);
        assert(rudy_native_scalar_matvec_i2_s_scale(
            weights,x,bias,opt,rows,cols,scale));
        parallel_mode(workers);
        mode(true);
        float* biased=(float*)malloc(rows*sizeof(float));
        assert(biased);
        assert(rudy_native_scalar_matvec_i2_s_scale(
            weights,x,bias,biased,rows,cols,scale));
        assert(memcmp(opt,biased,rows*sizeof(float))==0);
        free(biased);
    }
    parallel_mode(0);
    const unsigned iterations=6u;
    double timings[2]={0,0};
    /* ABBA order minimizes warming/host-load ordering bias. */
    const unsigned order[4]={0,1,1,0};
    for (unsigned batch=0;batch<4u;++batch) {
        const unsigned variant=order[batch];
        mode(variant==1);
        const double start=now_ms();
        for(unsigned rep=0;rep<iterations;++rep)
            assert(rudy_native_scalar_matvec_i2_s_scale(
                weights,x,NULL,opt,rows,cols,scale));
        timings[variant]+=(now_ms()-start)/(2.0*iterations);
    }
    printf("[PASS] BitNet I2_S full-block parity rows=%zu cols=%zu "
           "legacy_wall_ms=%.4f opt_wall_ms=%.4f\n",
           rows,cols,timings[0],timings[1]);
#ifdef _WIN32
    if (rows >= 1024u && cols % 128u == 0u) {
        const unsigned workers_seq[6] = {0,2,4,4,2,0};
        double sum_ms[3] = {0,0,0};
        unsigned samples[3] = {0,0,0};
        mode(true);
        for (unsigned batch=0;batch<6u;++batch) {
            const unsigned workers = workers_seq[batch];
            const unsigned index = workers == 4u ? 2u : workers == 2u ? 1u : 0u;
            parallel_mode(workers);
            const double begin = now_ms();
            for (unsigned rep=0;rep<5u;++rep) {
                assert(rudy_native_scalar_matvec_i2_s_scale(
                    weights,x,NULL,opt,rows,cols,scale));
                assert(memcmp(legacy,opt,rows*sizeof(float))==0);
            }
            sum_ms[index] += (now_ms()-begin)/5.0;
            samples[index]++;
        }
        printf("[E26_PARALLEL_AB] rows=%zu cols=%zu "
               "serial_ms=%.4f winpool2_ms=%.4f winpool4_ms=%.4f\n",
               rows,cols,sum_ms[0]/samples[0],sum_ms[1]/samples[1],
               sum_ms[2]/samples[2]);

        /* Three simultaneous independent callers, each with dedicated
         * output. Bound the sum of supplemental pool workers globally. */
        parallel_mode(4);
        for (unsigned budget=1u;budget<=4u;budget*=2u) {
            e27_cpu_budget(budget);
            rudy_bitnet_e27_test_reset_metrics();
            BitNetConcurrentProbe probes[3] = {0};
            uintptr_t handles[3] = {0};
            for (unsigned n=0;n<3;++n) {
                probes[n].weights=weights;
                probes[n].input=x;
                probes[n].expected=legacy;
                probes[n].rows=rows;
                probes[n].cols=cols;
                probes[n].scale=scale;
                handles[n]=_beginthreadex(NULL,0,bitnet_parallel_caller,
                                          &probes[n],0,NULL);
                assert(handles[n]!=0);
            }
            for (unsigned n=0;n<3;++n) {
                assert(WaitForSingleObject((HANDLE)handles[n],INFINITE)==WAIT_OBJECT_0);
                DWORD exit_code=1;
                assert(GetExitCodeThread((HANDLE)handles[n],&exit_code));
                assert(exit_code==0 && probes[n].passed);
                assert(CloseHandle((HANDLE)handles[n]));
            }
            assert(rudy_bitnet_e27_test_active_helpers()==0);
            assert(rudy_bitnet_e27_test_peak_helpers()<=(long)(budget-1u));
            if (budget==1u)
                assert(rudy_bitnet_e27_test_serial_fallbacks()==15);
            printf("[PASS] E27 3 concurrent callers x 5 projections "
                   "budget=%u peak_helpers=%ld fallback=%ld "
                   "exact parity rows=%zu cols=%zu\n",
                   budget,rudy_bitnet_e27_test_peak_helpers(),
                   rudy_bitnet_e27_test_serial_fallbacks(),rows,cols);
        }
        e27_cpu_budget(4);
    }
#endif
    parallel_mode(0);
    free(weights);free(x);free(legacy);free(opt);free(bias);
}
int main(void) {
    run_case(2560,2560);
    run_case(6912,2560);
    run_case(2560,6912);
    run_case(17,257);
    run_case(17,128);
    mode(false);
    parallel_mode(0);
    puts("PASS BitNet I2_S F32 fullblock and Windows parallel 2/4 worker parity (five shapes)");
    return 0;
}
