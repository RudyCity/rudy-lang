/* LFM3 Linux default-worker quota/cpuset contract.
 * Pure parser vectors avoid modifying real cgroup quotas. A one-time runtime
 * probe is checked on this host but is NOT an Instabox certification.
 */
#include "rudy/ai/native/cpu/lfm3_worker_policy.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>

typedef struct PolicyTask {
    uint32_t n;
} PolicyTask;
static void* policy_thread(void* ptr) {
    PolicyTask* task=(PolicyTask*)ptr;
    task->n=rudy_lfm3_default_posix_workers();
    return NULL;
}
int main(void) {
    struct {
        const char* text;
        bool valid;
        uint32_t cap;
    } quota[]={
        {"100000 100000",true,1u},
        {"150000 100000",true,1u},
        {"200000 100000\n",true,2u},
        {"400000 100000",true,4u},
        {"800000 100000",true,8u},
        {"500000 200000",true,2u},
        {"1 100000",true,1u},
        {"max 100000",true,0u},
        {"0 100000",false,0u},
        {"100000 0",false,0u},
        {"-1 100000",false,0u},
        {"123",false,0u},
        {"bad 100000",false,0u},
        {"200000 100000 extra",false,0u},
        {"9999999999999999999999 100000",false,0u},
        {"150000 9999999999999999999999",false,0u},
        {"100000 -2",false,0u},
        {"max 0",false,0u}
    };
    for (size_t i=0; i<sizeof(quota)/sizeof(quota[0]); ++i) {
        uint32_t n=999u;
        bool valid=rudy_lfm3_cpu_quota_parse(quota[i].text,&n);
        if (valid!=quota[i].valid ||
            (valid && n!=quota[i].cap)) {
            fprintf(stderr,"quota[%zu] '%s' valid=%d n=%u\n",
                    i,quota[i].text,valid,n);
            assert(0);
        }
        if (!valid) assert(n==999u);
    }
    struct {
        const char* text;
        bool valid;
        uint32_t count;
    } cpus[]={
        {"0-3",true,4u},
        {"0",true,1u},
        {"0-1,4-5",true,4u},
        {"0-1,4-8",true,7u},
        {"0-15",true,8u},
        {"0,3,5",true,3u},
        {"",true,0u},
        {"\n",true,0u},
        {"3-2",false,0u},
        {"2,2",false,0u},
        {"1-3,3",false,0u},
        {"1-3,2-5",false,0u},
        {"0,",false,0u},
        {",0",false,0u},
        {"1,,2",false,0u},
        {"-1",false,0u},
        {"2-2",true,1u},
        {"9999999999999999999999",false,0u},
        {"0-8 random",false,0u}
    };
    for (size_t i=0; i<sizeof(cpus)/sizeof(cpus[0]); ++i) {
        uint32_t n=999u;
        bool valid=rudy_lfm3_cpuset_parse(cpus[i].text,&n);
        if (valid!=cpus[i].valid || (valid && n!=cpus[i].count)) {
            fprintf(stderr,"cpuset[%zu] '%s' valid=%d n=%u\n",
                    i,cpus[i].text,valid,n);
            assert(0);
        }
        if (!valid) assert(n==999u);
    }
    struct {
        const char* quota;
        const char* period;
        bool valid;
        uint32_t result;
    } cfs[]={
        {"-1\n","100000\n",true,0u},
        {"100000\n","100000\n",true,1u},
        {"150000\n","100000\n",true,1u},
        {"200000","100000",true,2u},
        {"400000","100000",true,4u},
        {"500000","200000",true,2u},
        {"1","100000",true,1u},
        {"0","100000",false,0u},
        {"-1","0",false,0u},
        {"-2","100000",false,0u},
        {"100000","-1",false,0u},
        {"100000","100000 tail",false,0u},
        {"x","100000",false,0u},
        {"100000","",false,0u},
        {"18446744073709551616","100000",false,0u},
        {"12345","18446744073709551616",false,0u},
    };
    for (size_t i=0;i<sizeof(cfs)/sizeof(cfs[0]);++i) {
        uint32_t result=999u;
        const bool ok=rudy_lfm3_v1_cfs_parse(
            cfs[i].quota,cfs[i].period,&result);
        if (ok!=cfs[i].valid || (ok && result!=cfs[i].result)) {
            fprintf(stderr,"cfs[%zu] %s / %s -> %u (%d)\n",
                    i,cfs[i].quota,cfs[i].period,result,ok);
            assert(0);
        }
        if (!ok) assert(result==999u);
    }
#ifdef __linux__
    uint32_t allowed=0u;
    assert(rudy_lfm3_proc_allowed_cpus(&allowed));
    assert(allowed>=1u);
#endif
    /* Simulated Linux cgroup cases: host can expose 32/64 CPUs while
     * the container only allows 1, 2, or 4. Combine conservatively. */
    assert(rudy_lfm3_combine_cpu_limits(64,1,8)==1u);
    assert(rudy_lfm3_combine_cpu_limits(64,2,4)==2u);
    assert(rudy_lfm3_combine_cpu_limits(64,4,8)==4u);
    assert(rudy_lfm3_combine_cpu_limits(64,0,1)==1u);
    assert(rudy_lfm3_combine_cpu_limits(64,0,2)==2u);
    assert(rudy_lfm3_combine_cpu_limits(64,0,0)==4u);
    assert(rudy_lfm3_combine_cpu_limits(2,4,4)==2u);
    assert(rudy_lfm3_combine_cpu_limits(1,8,8)==1u);
    assert(rudy_lfm3_combine_cpu_limits(0,0,0)==1u);
    /* Every concurrent caller must receive the same pthread_once snapshot. */
    pthread_t threads[8];
    PolicyTask tasks[8]={0};
    const uint32_t expected=rudy_lfm3_default_posix_workers();
    assert(expected>=1u && expected<=4u);
    for (size_t i=0;i<8;++i)
        assert(pthread_create(&threads[i],NULL,policy_thread,&tasks[i])==0);
    for (size_t i=0;i<8;++i) {
        assert(pthread_join(threads[i],NULL)==0);
        assert(tasks[i].n==expected);
    }
    printf("[PASS] Linux cgroup v1/v2 quota/cpuset + proc affinity "
           "(18+19+16 vectors), thread-safe default cap=%u\n",expected);
    return 0;
}
