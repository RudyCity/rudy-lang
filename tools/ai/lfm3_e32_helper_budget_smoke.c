/* E32 first-party Rudy LFM3 POSIX helper admission / contention smoke.
 * Linux: gcc -std=c11 -O2 -Wall -Wextra -Werror -pthread
 *  -DRUDY_LFM3_E32_FAULT_TEST -Iinclude
 *  tools/ai/lfm3_e32_helper_budget_smoke.c src/ai/native/cpu/lfm3_matvec.c
 *  -lm -o /tmp/rudy-lfm3-e32-helper-probe
 * Uses deterministic tensor row-dot stubs, not actual GGUF math.
 */
#define _POSIX_C_SOURCE 200809L
#include "rudy/ai/native/cpu/lfm3_matvec.h"
#include "rudy/ai/native/cpu/lfm3_worker_policy.h"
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
#error "E32 probe must retain active assertions"
#endif
#ifndef RUDY_LFM3_E32_FAULT_TEST
#error "E32 test introspection must be standalone-only"
#endif
int rudy_lfm3_e32_test_active_helpers(void);
int rudy_lfm3_e32_test_peak_helpers(void);
int rudy_lfm3_e32_test_serial_fallbacks(void);
void rudy_lfm3_e32_test_reset_metrics(void);
static atomic_int force_bad_row=ATOMIC_VAR_INIT(-1);
bool rudy_native_tensor_view_row_dot_f32(
        const RudyNativeTensorView* weight,uint64_t row,
        const float* hidden,size_t columns,float* result) {
    if(!weight || !weight->is_valid || columns!=4u ||
       atomic_load_explicit(&force_bad_row,memory_order_relaxed)==(int)row)
        return false;
    *result=(float)row*0.125f+hidden[row%columns];
    /* Make simultaneous clients actually overlap under contention;
     * do not simulate this sleep as a real native LFM3 kernel benchmark. */
    struct timespec delay={0,100000};
    (void)nanosleep(&delay,NULL);
    return true;
}
typedef struct Caller {
    const RudyNativeTensorView* weight;
    const float* input;
    const float* oracle;
    atomic_bool* start;
    bool pass;
} Caller;
static void* call(void* opaque) {
    Caller* c=(Caller*)opaque;
    float results[256];
    while(!atomic_load_explicit(c->start,memory_order_acquire)) {
        struct timespec delay={0,100000};
        (void)nanosleep(&delay,NULL);
    }
    c->pass=true;
    for(unsigned run=0;run<5;run++)
        if(!rudy_lfm3_matvec_f32_checked(
                c->weight,c->input,4,results,256,4) ||
           memcmp(results,c->oracle,sizeof(results))!=0) {
            c->pass=false;
            break;
        }
    return NULL;
}
static void policy(const char* cap,const RudyNativeTensorView* view,
                   const float* input,const float* expected,
                   unsigned concurrent) {
    assert(setenv("RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET",cap,1)==0);
    rudy_lfm3_e32_test_reset_metrics();
    pthread_t threads[8];
    Caller calls[8]={0};
    atomic_bool start=ATOMIC_VAR_INIT(false);
    for(unsigned i=0;i<concurrent;i++) {
        calls[i].weight=view;
        calls[i].input=input;
        calls[i].oracle=expected;
        calls[i].start=&start;
        assert(pthread_create(&threads[i],NULL,call,&calls[i])==0);
    }
    atomic_store_explicit(&start,true,memory_order_release);
    for(unsigned i=0;i<concurrent;i++) {
        assert(pthread_join(threads[i],NULL)==0);
        assert(calls[i].pass);
    }
    const int online=(int)rudy_lfm3_default_posix_workers();
    const int capnum=atoi(cap);
    const int effective=(capnum>=1 && capnum<=8 &&
                         (capnum==1 || capnum==2 || capnum==4 || capnum==8))
        ? (capnum<online ? capnum : online) : 1;
    const int peak=rudy_lfm3_e32_test_peak_helpers();
    assert(rudy_lfm3_e32_test_active_helpers()==0);
    assert(peak<=effective-1);
    if(effective==1)
        assert(rudy_lfm3_e32_test_serial_fallbacks()==(int)concurrent*5);
    printf("[PASS] E32 LFM3 native helpers: budget=%s effective=%d "
           "clients=%u peak_extra=%d serial_fallbacks=%d exact=YES\n",
           cap,effective,concurrent,peak,
           rudy_lfm3_e32_test_serial_fallbacks());
}
int main(void) {
    RudyNativeTensorDesc desc={0};
    desc.n_dims=2; desc.dims[0]=4; desc.dims[1]=256;
    RudyNativeTensorView view={0};
    view.is_valid=true; view.desc=&desc;
    const float input[4]={0.5f,1.25f,-0.75f,3.5f};
    float oracle[256]={0},results[256]={0};
    assert(unsetenv("RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET")==0);
    assert(rudy_lfm3_matvec_f32_checked(&view,input,4,oracle,256,1));
    for(unsigned clients=1;clients<=8;clients*=2) {
        policy("1",&view,input,oracle,clients);
        policy("2",&view,input,oracle,clients);
        policy("4",&view,input,oracle,clients);
    }
    policy("invalid",&view,input,oracle,3);
    policy("8",&view,input,oracle,3);
    assert(setenv("RUDY_LFM3_EXPERIMENTAL_GLOBAL_HELPER_BUDGET","4",1)==0);
    atomic_store_explicit(&force_bad_row,57,memory_order_release);
    for(unsigned i=0;i<256;i++) results[i]=98765.f;
    assert(!rudy_lfm3_matvec_f32_checked(
        &view,input,4,results,256,4));
    for(unsigned i=0;i<256;i++) assert(results[i]==98765.f);
    assert(rudy_lfm3_e32_test_active_helpers()==0);
    atomic_store_explicit(&force_bad_row,-1,memory_order_release);

    const unsigned host_limit=rudy_lfm3_default_posix_workers();
    if(host_limit>=2u) {
        for(unsigned fail=1;fail<=(host_limit>=3u ? 2u : 1u);++fail) {
            char which[8];
            snprintf(which,sizeof(which),"%u",fail);
            assert(setenv("RUDY_LFM3_E32_TEST_FAIL_THREAD_AT",
                          which,1)==0);
            for(unsigned i=0;i<256;i++) results[i]=98765.f;
            assert(!rudy_lfm3_matvec_f32_checked(
                &view,input,4,results,256,4));
            for(unsigned i=0;i<256;i++) assert(results[i]==98765.f);
            assert(rudy_lfm3_e32_test_active_helpers()==0);
            printf("[PASS] E32 injected pthread-create failure helper=%u; "
                   "unchanged output, zero leaked permits\n",fail);
        }
        assert(unsetenv("RUDY_LFM3_E32_TEST_FAIL_THREAD_AT")==0);
    }
    assert(setenv("RUDY_LFM3_E32_TEST_FAIL_SCRATCH","1",1)==0);
    assert(setenv("RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH","0",1)==0);
    for(unsigned i=0;i<256;i++) results[i]=98765.f;
    assert(!rudy_lfm3_matvec_f32_checked(
        &view,input,4,results,256,4));
    for(unsigned i=0;i<256;i++) assert(results[i]==98765.f);
    assert(rudy_lfm3_e32_test_active_helpers()==0);
    assert(unsetenv("RUDY_LFM3_E32_TEST_FAIL_SCRATCH")==0);
    puts("[PASS] E32 injected staged scratch allocation failure: "
         "unchanged output, zero leaked permits");
    puts("PASS Rudy native LFM3 E32 helper admission, concurrency and fail-atomic");
    return 0;
}
