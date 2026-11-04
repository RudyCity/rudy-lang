/* Deterministic E29 Linux cgroup-path and quota resolver fixtures.
 * gcc -std=c11 -O2 -pthread -DRUDY_BITNET_E28_FAULT_TEST -Iinclude
 *     tools/ai/bitnet_e29_cgroup_fixture_test.c src/ai/native/cpu/scalar.c
 *     -lm -o /tmp/rudy-e29-cgroup-fixture
 * No real cgroup writes: synthetic mountinfo + directories under /tmp.
 */
#define _GNU_SOURCE
#include "rudy/ai/native/cpu/scalar.h"
#include "rudy/ai/native/model.h"
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef _WIN32
#error "Linux-only E29 cgroup fixture harness"
#endif
bool rudy_native_compute_logit(const RudyNativeModelBinding* model,
                               const float* x,uint64_t token,float* result) {
    (void)model;(void)x;(void)token;(void)result;
    return false;
}
unsigned rudy_bitnet_e29_test_budget_from(const char* groups,
    const char* mounts,unsigned cap);
unsigned rudy_bitnet_e29_test_effective_budget(void);
void rudy_bitnet_e30_test_reset_quota_cache(void);
unsigned rudy_bitnet_e30_test_cached_quota_from(
    const char* groups,const char* mounts,uint64_t now_ns);
unsigned rudy_bitnet_e30_test_uncached_runtime_quota(void);
unsigned rudy_bitnet_e30_test_cached_runtime_quota(void);

static void make_dir(const char* dir) {
    if (mkdir(dir,0700)!=0 && errno!=EEXIST) {perror(dir);abort();}
}
static void write_text(const char* path,const char* contents) {
    FILE* f=fopen(path,"w");
    assert(f);
    assert(fputs(contents,f)>=0);
    assert(fclose(f)==0);
}
static void join(char* out,size_t n,const char* a,const char* b) {
    int written=snprintf(out,n,"%s/%s",a,b);
    assert(written>0 && (size_t)written<n);
}
int main(void) {
    char root[]="/tmp/rudy-e29-cgroup-XXXXXX";
    assert(mkdtemp(root));
    char v2[768],v2parent[768],v2child[768];
    char v1[768],v1child[768],groups[768],mounts[768];
    char file[1024],line[2000];
    join(v2,sizeof(v2),root,"unified");
    join(v2parent,sizeof(v2parent),v2,"tenant");
    join(v2child,sizeof(v2child),v2parent,"worker");
    join(v1,sizeof(v1),root,"cpu");
    join(v1child,sizeof(v1child),v1,"child");
    join(groups,sizeof(groups),root,"proc-self-cgroup");
    join(mounts,sizeof(mounts),root,"proc-self-mountinfo");
    make_dir(v2);make_dir(v2parent);make_dir(v2child);
    make_dir(v1);make_dir(v1child);
    join(file,sizeof(file),v2,"cpu.max");write_text(file,"max 100000\n");
    join(file,sizeof(file),v2parent,"cpu.max");
    write_text(file,"150000 100000\n"); /* 1 effective CPU */
    join(file,sizeof(file),v2child,"cpu.max");
    write_text(file,"400000 100000\n"); /* leaf claims 4 */
    write_text(groups,"0::/tenant/worker\n");
    assert(snprintf(line,sizeof(line),
        "90 89 0:1 / %s rw - cgroup2 cgroup2 rw\n",v2)>0);
    write_text(mounts,line);
    assert(rudy_bitnet_e29_test_budget_from(groups,mounts,4)==1);
    puts("[PASS] E29 cgroup v2 nested parent quota 1 overrides leaf 4");

    join(file,sizeof(file),v2parent,"cpu.max");
    write_text(file,"200000 100000\n"); /* 2 */
    assert(rudy_bitnet_e29_test_budget_from(groups,mounts,4)==2);
    puts("[PASS] E29 cgroup v2 nested parent quota 2 overrides leaf 4");

    /* E30 synthetic nanosecond clock: changes to a live container quota
     * must become visible no later than 50 ms, including reductions AND
     * relaxation. Explicit clock regression causes synchronous refresh. */
    const uint64_t t0=UINT64_C(1000000000);
    rudy_bitnet_e30_test_reset_quota_cache();
    assert(rudy_bitnet_e30_test_cached_quota_from(groups,mounts,t0)==2);
    write_text(file,"100000 100000\n");
    assert(rudy_bitnet_e30_test_cached_quota_from(
        groups,mounts,t0+UINT64_C(49999999))==2);
    assert(rudy_bitnet_e30_test_cached_quota_from(
        groups,mounts,t0+UINT64_C(50000000))==1);
    puts("[PASS] E30 nested cgroup tightens from 2 to 1 within 50ms");

    write_text(file,"300000 100000\n");
    assert(rudy_bitnet_e30_test_cached_quota_from(
        groups,mounts,t0+UINT64_C(75000000))==1);
    assert(rudy_bitnet_e30_test_cached_quota_from(
        groups,mounts,t0+UINT64_C(100000000))==3);
    puts("[PASS] E30 nested cgroup relaxes from 1 to 3 within 50ms");

    write_text(file,"200000 100000\n");
    assert(rudy_bitnet_e30_test_cached_quota_from(
        groups,mounts,t0-UINT64_C(1))==2);
    puts("[PASS] E30 regressed monotonic timestamp forces immediate refresh");

    /* v1 cgroup is /parent/child, but mount root already /parent.
     * A correct resolver appends only /child to the mountpoint. */
    join(file,sizeof(file),v1,"cpu.cfs_quota_us");
    write_text(file,"200000\n");
    join(file,sizeof(file),v1,"cpu.cfs_period_us");
    write_text(file,"100000\n");
    join(file,sizeof(file),v1child,"cpu.cfs_quota_us");
    write_text(file,"400000\n");
    join(file,sizeof(file),v1child,"cpu.cfs_period_us");
    write_text(file,"100000\n");
    write_text(groups,"2:cpu,cpuacct:/parent/child\n");
    assert(snprintf(line,sizeof(line),
        "91 89 0:2 /parent %s rw - cgroup cgroup rw,cpu,cpuacct\n",v1)>0);
    write_text(mounts,line);
    assert(rudy_bitnet_e29_test_budget_from(groups,mounts,4)==2);
    puts("[PASS] E29 v1 remapped mount root and ancestor quota 2");

    join(file,sizeof(file),v1,"cpu.cfs_quota_us");
    write_text(file,"-1\n");
    assert(rudy_bitnet_e29_test_budget_from(groups,mounts,4)==4);
    puts("[PASS] E29 v1 unlimited root no artificial worker reduction");

    write_text(groups,"0::/../escape\n");
    assert(snprintf(line,sizeof(line),
        "90 89 0:1 / %s rw - cgroup2 cgroup2 rw\n",v2)>0);
    write_text(mounts,line);
    assert(rudy_bitnet_e29_test_budget_from(groups,mounts,4)==4);
    puts("[PASS] E29 rejects cgroup traversal path");

    assert(rudy_bitnet_e29_test_budget_from(
        "/proc/self/cgroup","/proc/self/mountinfo",4)>=1);
    puts("[PASS] E29 real host proc mount/cgroup resolver reads successfully");
    const unsigned real_budget=rudy_bitnet_e29_test_effective_budget();
    assert(real_budget>=1u && real_budget<=4u);
    printf("[PASS] E29 effective online+affinity+cgroup CPU budget=%u\n",
           real_budget);
    const unsigned fresh=rudy_bitnet_e30_test_uncached_runtime_quota();
    assert(fresh>=1u && fresh<=4u);
    printf("[PASS] E30 uncached live cgroup quota budget=%u\n",fresh);
    assert(rudy_bitnet_e30_test_cached_runtime_quota()==fresh);

    /* Diagnostic comparison on the same host. Cache miss refresh is
     * included; performance is not a standardized benchmark. */
    const unsigned iterations=1000u;
    struct timespec t_start,t_end;
    volatile unsigned checksum=0;
    assert(clock_gettime(CLOCK_MONOTONIC,&t_start)==0);
    for(unsigned i=0;i<iterations;++i)
        checksum+=rudy_bitnet_e30_test_uncached_runtime_quota();
    assert(clock_gettime(CLOCK_MONOTONIC,&t_end)==0);
    const double uncached_ms=(double)(t_end.tv_sec-t_start.tv_sec)*1000.0+
        (double)(t_end.tv_nsec-t_start.tv_nsec)/1e6;
    assert(clock_gettime(CLOCK_MONOTONIC,&t_start)==0);
    for(unsigned i=0;i<iterations;++i)
        checksum+=rudy_bitnet_e30_test_cached_runtime_quota();
    assert(clock_gettime(CLOCK_MONOTONIC,&t_end)==0);
    const double cached_ms=(double)(t_end.tv_sec-t_start.tv_sec)*1000.0+
        (double)(t_end.tv_nsec-t_start.tv_nsec)/1e6;
    assert(checksum>=iterations*2u);
    printf("[E30_CGROUP_CACHE_AB] calls=%u uncached_wall_ms=%.4f "
           "cached_wall_ms=%.4f ratio=%.3f checksum=%u\n",
           iterations,uncached_ms,cached_ms,
           cached_ms>0.0 ? uncached_ms/cached_ms : 0.0,(unsigned)checksum);
    return 0;
}
