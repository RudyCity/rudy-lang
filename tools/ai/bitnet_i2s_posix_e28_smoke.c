/* E28 genuine Linux/POSIX pthread parity, concurrency and fail-atomic probe.
 * Self-contained: links Rudy's scalar.c without external inference runtimes.
 * Compile on Linux:
 * gcc -std=c11 -O2 -pthread -DRUDY_BITNET_E28_FAULT_TEST \
 *   -Iinclude tools/ai/bitnet_i2s_posix_e28_smoke.c \
 *   src/ai/native/cpu/scalar.c -lm -o /tmp/rudy-bitnet-e28
 */
#define _POSIX_C_SOURCE 200809L
#include "rudy/ai/native/cpu/scalar.h"
#include "rudy/ai/native/model.h"

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef NDEBUG
#error "E28 probe must have active assertions"
#endif
#ifndef RUDY_BITNET_E28_FAULT_TEST
#error "E28 standalone probe needs RUDY_BITNET_E28_FAULT_TEST"
#endif
#ifdef _WIN32
#error "E28 standalone probe must exercise genuine POSIX backend"
#endif

/* Standalone scalar linkage only: unrelated LM head is never invoked. */
bool rudy_native_compute_logit(const RudyNativeModelBinding* model,
                               const float* x,uint64_t token,float* result) {
    (void)model; (void)x; (void)token; (void)result;
    return false;
}
int rudy_bitnet_e28_test_active_helpers(void);
int rudy_bitnet_e28_test_peak_helpers(void);
int rudy_bitnet_e28_test_serial_fallbacks(void);
void rudy_bitnet_e28_test_reset_metrics(void);

static void config(const char* key,const char* value) {
    assert(setenv(key,value,1)==0);
}
static double ms(void) {
    struct timespec ts;
    assert(clock_gettime(CLOCK_MONOTONIC,&ts)==0);
    return (double)ts.tv_sec*1000.0+(double)ts.tv_nsec/1e6;
}
typedef struct {
    const uint8_t* packed;
    const float* input;
    const float* expected;
    uint64_t rows,cols;
    float scale;
    atomic_bool* start;
    bool passed;
    double elapsed_ms;
} Call;
static void* caller(void* context) {
    Call* call=(Call*)context;
    float* output=malloc(call->rows*sizeof(float));
    assert(output);
    while (!atomic_load_explicit(call->start,memory_order_acquire)) {
        /* Intentional short-lived synchronization for deterministic
         * simultaneous start; no shared intermediate output. */
    }
    const double start_ms=ms();
    call->passed=true;
    for (int rep=0;rep<5;++rep) {
        if (!rudy_native_scalar_matvec_i2_s_scale(
                call->packed,call->input,NULL,output,
                call->rows,call->cols,call->scale) ||
            memcmp(call->expected,output,call->rows*sizeof(float))!=0) {
            call->passed=false;
            break;
        }
    }
    call->elapsed_ms=ms()-start_ms;
    free(output);
    return NULL;
}

/* E30: baseline tenant-admission proxy. Matvec only has helper-slot
 * arbitration; it does not schedule the caller threads or enforce fairness.
 * Report per-caller completion times instead of claiming a nonexistent SLA. */
static void measure_multiclient(
        const uint8_t* packed,const float* input,const float* expected,
        uint64_t rows,uint64_t cols,float scale,unsigned client_count) {
    assert(client_count>=1u && client_count<=8u);
    config("RUDY_BITNET_PARALLEL_CPU_BUDGET","4");
    config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","4");
    rudy_bitnet_e28_test_reset_metrics();
    Call calls[8]={0};
    pthread_t threads[8];
    atomic_bool start=ATOMIC_VAR_INIT(false);
    for (unsigned i=0;i<client_count;++i) {
        calls[i].packed=packed;
        calls[i].input=input;
        calls[i].expected=expected;
        calls[i].rows=rows;
        calls[i].cols=cols;
        calls[i].scale=scale;
        calls[i].start=&start;
        assert(pthread_create(&threads[i],NULL,caller,&calls[i])==0);
    }
    atomic_store_explicit(&start,true,memory_order_release);
    double min_ms=1e15,max_ms=0.0,sum_ms=0.0;
    for(unsigned i=0;i<client_count;++i) {
        assert(pthread_join(threads[i],NULL)==0);
        assert(calls[i].passed);
        if(calls[i].elapsed_ms<min_ms) min_ms=calls[i].elapsed_ms;
        if(calls[i].elapsed_ms>max_ms) max_ms=calls[i].elapsed_ms;
        sum_ms+=calls[i].elapsed_ms;
    }
    assert(rudy_bitnet_e28_test_active_helpers()==0);
    assert(rudy_bitnet_e28_test_peak_helpers()<=3);
    assert(min_ms>0.0 && max_ms>=min_ms);
    printf("[E30_MULTICLIENT] clients=%u projections_each=5 budget=4 "
           "min_ms=%.3f mean_ms=%.3f max_ms=%.3f max_over_min=%.3f "
           "peak_helpers=%d serial_fallbacks=%d exact_parity=PASS\n",
           client_count,min_ms,sum_ms/(double)client_count,max_ms,
           max_ms/min_ms,rudy_bitnet_e28_test_peak_helpers(),
           rudy_bitnet_e28_test_serial_fallbacks());
}
static void test_shape(uint64_t rows,uint64_t cols) {
    const size_t rb=(size_t)((cols+127u)/128u)*32u;
    const size_t span=(size_t)rows*rb;
    uint8_t* packed=malloc(span+4u);
    float* input=malloc((size_t)cols*sizeof(float));
    float* bias=malloc((size_t)rows*sizeof(float));
    float* expected=malloc((size_t)rows*sizeof(float));
    float* got=malloc((size_t)rows*sizeof(float));
    float* biased=malloc((size_t)rows*sizeof(float));
    assert(packed && input && bias && expected && got && biased);
    uint32_t seed=0x192803u;
    for(size_t i=0;i<span;++i) {
        seed=seed*1664525u+1013904223u;
        packed[i]=(uint8_t)(seed>>24);
    }
    for(uint64_t i=0;i<cols;++i)
        input[i]=(float)((int)((i*17u)%191u)-95)/103.0f;
    for(uint64_t i=0;i<rows;++i)
        bias[i]=(float)((int)(i%17u)-8)/32.0f;
    const float scale=0.375f;
    memcpy(packed+span,&scale,4u);

    config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","0");
    config("RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32","0");
    assert(rudy_native_scalar_matvec_i2_s_scale(
        packed,input,NULL,expected,rows,cols,scale));
    config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","4");
    config("RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32","1");
    for (unsigned budget=1;budget<=4;budget*=2) {
        char value[8];
        snprintf(value,sizeof(value),"%u",budget);
        config("RUDY_BITNET_PARALLEL_CPU_BUDGET",value);
        rudy_bitnet_e28_test_reset_metrics();
        assert(rudy_native_scalar_matvec_i2_s_scale(
            packed,input,NULL,got,rows,cols,scale));
        assert(memcmp(expected,got,(size_t)rows*sizeof(float))==0);
        assert(rudy_bitnet_e28_test_active_helpers()==0);
        if (rows>=1024u && cols%128u==0u) {
            assert(rudy_bitnet_e28_test_peak_helpers()==(int)(budget-1u));
            if(budget==1) assert(rudy_bitnet_e28_test_serial_fallbacks()==1);
            printf("[PASS] POSIX budget=%u peak_extra=%d fallback=%d geometry=%llux%llu\n",
                   budget,rudy_bitnet_e28_test_peak_helpers(),
                   rudy_bitnet_e28_test_serial_fallbacks(),
                   (unsigned long long)rows,(unsigned long long)cols);
        }
    }
    if (rows>=1024u && cols%128u==0u) {
        config("RUDY_BITNET_PARALLEL_CPU_BUDGET","4");
        for (int failure=1;failure<=2;++failure) {
            char value[8];
            snprintf(value,sizeof(value),"%d",failure);
            config("RUDY_BITNET_E28_TEST_FAIL_THREAD_AT",value);
            for(uint64_t i=0;i<rows;++i) got[i]=12345.f;
            assert(!rudy_native_scalar_matvec_i2_s_scale(
                packed,input,NULL,got,rows,cols,scale));
            for(uint64_t i=0;i<rows;++i) assert(got[i]==12345.f);
            assert(rudy_bitnet_e28_test_active_helpers()==0);
        }
        config("RUDY_BITNET_E28_TEST_FAIL_THREAD_AT","");
        config("RUDY_BITNET_E28_TEST_FAIL_ALLOC","1");
        for(uint64_t i=0;i<rows;++i) got[i]=12345.f;
        assert(!rudy_native_scalar_matvec_i2_s_scale(
            packed,input,NULL,got,rows,cols,scale));
        for(uint64_t i=0;i<rows;++i) assert(got[i]==12345.f);
        assert(rudy_bitnet_e28_test_active_helpers()==0);
        config("RUDY_BITNET_E28_TEST_FAIL_ALLOC","");
        printf("[PASS] POSIX pthread-create failure #1/#2 and staged alloc failure, "
               "unchanged output, zero leaked reservations\n");

        config("RUDY_BITNET_PARALLEL_CPU_BUDGET","invalid");
        rudy_bitnet_e28_test_reset_metrics();
        assert(rudy_native_scalar_matvec_i2_s_scale(
            packed,input,NULL,got,rows,cols,scale));
        assert(memcmp(expected,got,(size_t)rows*sizeof(float))==0);
        assert(rudy_bitnet_e28_test_peak_helpers()==0);
        assert(rudy_bitnet_e28_test_serial_fallbacks()==1);
        printf("[PASS] POSIX invalid CPU budget fails closed to caller-only serial\n");
        config("RUDY_BITNET_PARALLEL_CPU_BUDGET","4");

        assert(rudy_native_scalar_matvec_i2_s_scale(
            packed,input,bias,biased,rows,cols,scale));
        config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","0");
        float* reference_biased=malloc((size_t)rows*sizeof(float));
        assert(reference_biased);
        assert(rudy_native_scalar_matvec_i2_s_scale(
            packed,input,bias,reference_biased,rows,cols,scale));
        assert(memcmp(reference_biased,biased,(size_t)rows*sizeof(float))==0);
        free(reference_biased);
        config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","4");

        for(unsigned budget=1;budget<=4;budget*=2) {
            char value[8];
            snprintf(value,sizeof(value),"%u",budget);
            config("RUDY_BITNET_PARALLEL_CPU_BUDGET",value);
            rudy_bitnet_e28_test_reset_metrics();
            Call calls[3] = {0};
            pthread_t threads[3];
            atomic_bool start=ATOMIC_VAR_INIT(false);
            for(int i=0;i<3;++i) {
                calls[i].packed=packed;
                calls[i].input=input;
                calls[i].expected=expected;
                calls[i].rows=rows;
                calls[i].cols=cols;
                calls[i].scale=scale;
                calls[i].start=&start;
                assert(pthread_create(&threads[i],NULL,caller,&calls[i])==0);
            }
            atomic_store_explicit(&start,true,memory_order_release);
            for(int i=0;i<3;++i) {
                assert(pthread_join(threads[i],NULL)==0);
                assert(calls[i].passed);
            }
            assert(rudy_bitnet_e28_test_active_helpers()==0);
            assert(rudy_bitnet_e28_test_peak_helpers()<=(int)(budget-1u));
            if (budget==1u)
                assert(rudy_bitnet_e28_test_serial_fallbacks()==15);
            printf("[PASS] POSIX 3 concurrent clients x 5 matvec budget=%u "
                   "peak_extra=%d fallback=%d exact parity\n",
                   budget,rudy_bitnet_e28_test_peak_helpers(),
                   rudy_bitnet_e28_test_serial_fallbacks());
        }
        const int order[6]={0,2,4,4,2,0};
        double total[3]={0};
        int samples[3]={0};
        for(int k=0;k<6;++k) {
            const int count=order[k];
            char option[8];
            snprintf(option,sizeof(option),"%d",count);
            config("RUDY_BITNET_PARALLEL_CPU_BUDGET","4");
            config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32",option);
            double start=ms();
            for(int iter=0;iter<4;++iter) {
                assert(rudy_native_scalar_matvec_i2_s_scale(
                    packed,input,NULL,got,rows,cols,scale));
                assert(memcmp(expected,got,(size_t)rows*sizeof(float))==0);
            }
            total[count==4 ? 2 : count==2 ? 1 : 0]+=(ms()-start)/4.0;
            samples[count==4 ? 2 : count==2 ? 1 : 0]++;
        }
        printf("[E28_POSIX_AB] rows=%llu cols=%llu serial_ms=%.4f "
               "posix2_ms=%.4f posix4_ms=%.4f\n",
               (unsigned long long)rows,(unsigned long long)cols,
               total[0]/samples[0],total[1]/samples[1],total[2]/samples[2]);
        /* Only run the 1/2/4/8-caller pressure matrix for the larger FFN
         * projection to keep this test bounded and repeatable. */
        if(rows==6912u && cols==2560u) {
            for(unsigned clients=1u;clients<=8u;clients*=2u)
                measure_multiclient(
                    packed,input,expected,rows,cols,scale,clients);
        }
    }
    free(packed);free(input);free(bias);free(expected);free(got);free(biased);
}
int main(void) {
    test_shape(2560,2560);
    test_shape(6912,2560);
    test_shape(2560,6912);
    test_shape(17,257);
    test_shape(17,128);
    config("RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32","0");
    puts("PASS E28 Linux/POSIX C11 pthread bounded BitNet I2_S F32 parity");
    return 0;
}
