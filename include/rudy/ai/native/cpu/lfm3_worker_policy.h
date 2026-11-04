#ifndef RUDY_AI_NATIVE_CPU_LFM3_WORKER_POLICY_H
#define RUDY_AI_NATIVE_CPU_LFM3_WORKER_POLICY_H

/* Conservative default LFM3 worker admission. Linux cgroup v2, v1 and
 * process affinity can be stricter than the host CPU count from sysconf.
 * Probe once per translation unit (matvec + greedy); the cache is immutable
 * and thread-safe. Runtime cgroup changes require process restart or a
 * future explicit scheduler policy refresh. Explicit *_workers APIs can
 * still override the default and must be admission-controlled by the caller.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#endif

/* cgroup v2 cpu.max => "quota period" or "max period".
 * out=0 is unlimited; fractional quotas round down to prevent CPU overload.
 * Input is limited to an already bounded read buffer, not an arbitrary file.
 */
static inline bool rudy_lfm3_cpu_quota_parse(const char* line,
                                             uint32_t* out) {
    if (!line || !out) return false;
    const char* p=line;
    while (*p==' ' || *p=='\t') ++p;
    bool unlimited=false;
    if (strncmp(p,"max",3)==0 && (p[3]==' ' || p[3]=='\t')) {
        unlimited=true;
        p+=3;
    } else if (*p>='0' && *p<='9') {
        /* Parse the quota first; period parsing happens below. */
    } else return false;
    unsigned long long quota=0;
    char* end=NULL;
    if (!unlimited) {
        errno=0;
        quota=strtoull(p,&end,10);
        if (errno==ERANGE || end==p || (*end!=' ' && *end!='\t'))
            return false;
        p=end;
    }
    while (*p==' ' || *p=='\t') ++p;
    if (*p<'0' || *p>'9') return false;
    errno=0;
    const unsigned long long period=strtoull(p,&end,10);
    if (errno==ERANGE || end==p || !period || (!unlimited && !quota))
        return false;
    while (*end==' ' || *end=='\t') ++end;
    if (*end && *end!='\n' && *end!='\r') return false;
    if (unlimited) { *out=0; return true; }
    const unsigned long long n=quota/period;
    *out=n==0?1u:(n>UINT32_MAX?UINT32_MAX:(uint32_t)n);
    return true;
}

/* Kernel cpuset grammar: "0-3,8,10-11". Refuse duplicates or overlaps.
 * Count saturates at 8 (default runtime only uses up to four workers).
 * Empty cpuset means no restriction supplied. */
static inline bool rudy_lfm3_cpuset_parse(const char* line,
                                          uint32_t* out) {
    if (!line || !out) return false;
    const char* p=line;
    while (*p==' ' || *p=='\t') ++p;
    if (!*p || *p=='\n') { *out=0; return true; }
    bool previous_valid=false;
    unsigned long long previous=0;
    uint32_t count=0;
    for (;;) {
        if (*p<'0' || *p>'9') return false;
        char* end=NULL;
        errno=0;
        const unsigned long long first=strtoull(p,&end,10);
        if (errno==ERANGE || end==p || first>UINT_MAX ||
            (previous_valid && first<=previous)) return false;
        p=end;
        unsigned long long last=first;
        if (*p=='-') {
            ++p;
            if (*p<'0' || *p>'9') return false;
            errno=0;
            last=strtoull(p,&end,10);
            if (errno==ERANGE || end==p || last<first || last>UINT_MAX)
                return false;
            p=end;
        }
        const unsigned long long length=last-first+1u;
        count=length>8u-count?8u:count+(uint32_t)length;
        previous=last;
        previous_valid=true;
        if (*p==',') { ++p; continue; }
        while (*p==' ' || *p=='\t') ++p;
        if (*p && *p!='\n' && *p!='\r') return false;
        *out=count;
        return true;
    }
}

/* Strict cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us pair.
 * Negative quota -1 denotes unlimited, not an error. We reject overflow,
 * non-numeric trailing text and nonpositive periods; untrusted input is
 * bounded by the caller's read buffer. */
static inline bool rudy_lfm3_v1_cfs_parse(const char* quota_text,
                                           const char* period_text,
                                           uint32_t* out) {
    if (!quota_text || !period_text || !out) return false;
    const char* q=quota_text;
    while (*q==' ' || *q=='\t') ++q;
    bool unlimited=false;
    if (*q=='-') { unlimited=true; ++q; }
    if (*q<'0' || *q>'9') return false;
    errno=0;
    char* end=NULL;
    const unsigned long long quota=strtoull(q,&end,10);
    if (errno==ERANGE || end==q) return false;
    while (*end==' ' || *end=='\t') ++end;
    if (*end && *end!='\n' && *end!='\r') return false;
    if ((unlimited && quota!=1ULL) || (!unlimited && !quota))
        return false;
    const char* p=period_text;
    while (*p==' ' || *p=='\t') ++p;
    if (*p<'0' || *p>'9') return false;
    errno=0;
    const unsigned long long period=strtoull(p,&end,10);
    if (errno==ERANGE || end==p || !period) return false;
    while (*end==' ' || *end=='\t') ++end;
    if (*end && *end!='\n' && *end!='\r') return false;
    if (unlimited) { *out=0u; return true; }
    const unsigned long long n=quota/period;
    *out=n==0u?1u:(n>UINT32_MAX?UINT32_MAX:(uint32_t)n);
    return true;
}

/* Container/proc logical CPU restrictions are only ever allowed to narrow
 * the number of workers chosen by the default policy. */
static inline uint32_t rudy_lfm3_cpu_cap_min(uint32_t current,
                                              uint32_t maybe_limit) {
    return maybe_limit && maybe_limit<current ? maybe_limit : current;
}

/* Pure effective-limit combiner, convenient for quota/cpuset tests without
 * attempting to change host cgroups or processor affinity. */
static inline uint32_t rudy_lfm3_combine_cpu_limits(
        uint32_t online, uint32_t quota, uint32_t cpuset) {
    uint32_t cap=online<=1u?1u:(online>=4u?4u:online);
    if (quota && quota<cap) cap=quota;
    if (cpuset && cpuset<cap) cap=cpuset;
    return cap;
}

#ifndef _WIN32
/* Files are kernel-provided text; strict bounded reads and error-on-truncation
 * prevent malformed cgroup contents from widening admitted CPU capacity. */
static inline bool rudy_lfm3_read_kernel_text(const char* path,
                                               char* dest, size_t cap) {
    if (!path || !dest || cap<2u) return false;
    FILE* f=fopen(path,"r");
    if (!f) return false;
    bool ok=fgets(dest,(int)cap,f)!=NULL;
    if (ok && !strchr(dest,'\n') && strlen(dest)==cap-1u) ok=false;
    fclose(f);
    return ok;
}
#ifdef __linux__
/* cgroup v1 CPU hierarchy may be mounted at either common default path.
 * Optional restrictions absent on this host remain unknown, not zero. */
static inline bool rudy_lfm3_v1_cpu_probe(uint32_t* out) {
    if (!out) return false;
    static const char* const bases[] = {
        "/sys/fs/cgroup/cpu/",
        "/sys/fs/cgroup/cpu,cpuacct/"
    };
    for (size_t i=0;i<sizeof(bases)/sizeof(bases[0]);++i) {
        char path[128], quota[128], period[128];
        if (snprintf(path,sizeof(path),"%scpu.cfs_quota_us",
                     bases[i])<0) return false;
        FILE* f=fopen(path,"r");
        if (!f) continue;
        bool ok=fgets(quota,sizeof(quota),f)!=NULL;
        fclose(f);
        if (!ok) return false;
        if (snprintf(path,sizeof(path),"%scpu.cfs_period_us",
                     bases[i])<0) return false;
        if (!rudy_lfm3_read_kernel_text(path,period,sizeof(period)))
            return false;
        return rudy_lfm3_v1_cfs_parse(quota,period,out);
    }
    *out=0u;
    return true;
}
/* /proc/self/status reflects effective affinity even when the cgroup mount
 * is absent or not visible to the process (WSL, restricted namespaces). */
static inline bool rudy_lfm3_proc_allowed_cpus(uint32_t* out) {
    if (!out) return false;
    FILE* f=fopen("/proc/self/status","r");
    if (!f) return false;
    char line[4096];
    bool found=false, ok=false;
    while (fgets(line,sizeof(line),f)) {
        if (strncmp(line,"Cpus_allowed_list:",18)==0) {
            found=true;
            ok=rudy_lfm3_cpuset_parse(line+18,out);
            break;
        }
    }
    fclose(f);
    return found && ok;
}
#endif
static inline uint32_t rudy_lfm3_detect_posix_cpu_cap(void) {
    const long online=sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t cap=rudy_lfm3_combine_cpu_limits(
        online<=1?1u:(online>=INT_MAX?UINT32_MAX:(uint32_t)online),0u,0u);
#ifdef __linux__
    FILE* f=fopen("/sys/fs/cgroup/cpu.max","r");
    if (f) {
        char line[128]={0};
        uint32_t quota=0;
        const bool ok=fgets(line,sizeof(line),f)!=NULL &&
                      rudy_lfm3_cpu_quota_parse(line,&quota);
        fclose(f);
        if (!ok) return 1u;
        if (quota && quota<cap) cap=quota;
    }
    f=fopen("/sys/fs/cgroup/cpuset.cpus.effective","r");
    if (f) {
        char line[4096]={0};
        uint32_t cpus=0;
        const bool ok=fgets(line,sizeof(line),f)!=NULL &&
                      rudy_lfm3_cpuset_parse(line,&cpus);
        fclose(f);
        if (!ok) return 1u;
        if (cpus && cpus<cap) cap=cpus;
    }
#endif
#ifdef __linux__
    uint32_t v1=0u;
    if (!rudy_lfm3_v1_cpu_probe(&v1)) return 1u;
    cap=rudy_lfm3_cpu_cap_min(cap,v1);
    uint32_t allowed=0u;
    if (rudy_lfm3_proc_allowed_cpus(&allowed))
        cap=rudy_lfm3_cpu_cap_min(cap,allowed);
#endif
    return cap<1u?1u:cap;
}
/* Internal-linkage singleton for each consumer translation unit. */
static pthread_once_t rudy_lfm3_cpu_policy_once=PTHREAD_ONCE_INIT;
static uint32_t rudy_lfm3_cpu_policy_cap=1u;
static void rudy_lfm3_initialize_cpu_policy(void) {
    rudy_lfm3_cpu_policy_cap=rudy_lfm3_detect_posix_cpu_cap();
}
static inline uint32_t rudy_lfm3_default_posix_workers(void) {
    if (pthread_once(&rudy_lfm3_cpu_policy_once,
                     rudy_lfm3_initialize_cpu_policy)!=0) return 1u;
    return rudy_lfm3_cpu_policy_cap;
}
#endif
#endif
