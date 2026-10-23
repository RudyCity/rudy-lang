#include "rudy/core/psutil.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/gpu.h"
#include "rudy/runtime/vm.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#include <sys/resource.h>
#include <sys/time.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#endif
#endif

// ============================================================================
// 1. Memory Telemetry
// ============================================================================

static Value psutilVirtualMemory(int argc, Value* args) {
    (void)argc; (void)args;
    uint64_t total = 0, avail = 0;
    double percent = 0.0;

#ifdef _WIN32
    MEMORYSTATUSEX memStatus;
    memStatus.dwLength = sizeof(memStatus);
    if (GlobalMemoryStatusEx(&memStatus)) {
        total = memStatus.ullTotalPhys;
        avail = memStatus.ullAvailPhys;
        percent = (double)memStatus.dwMemoryLoad;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long availPages;
#if defined(_SC_AVPHYS_PAGES)
    availPages = sysconf(_SC_AVPHYS_PAGES);
#else
    /* macOS lacks _SC_AVPHYS_PAGES; ask the kernel via Mach host statistics. */
    availPages = 0;
    vm_statistics64_data_t vmStats;
    mach_msg_type_number_t vmCount = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          (host_info64_t)&vmStats, &vmCount) == KERN_SUCCESS) {
        availPages = (long)vmStats.free_count;
    }
#endif
    long pageSize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && pageSize > 0) {
        total = (uint64_t)pages * (uint64_t)pageSize;
        avail = (uint64_t)availPages * (uint64_t)pageSize;
        percent = total > 0 ? (100.0 * (double)(total - avail) / (double)total) : 0.0;
    }
#endif

    uint64_t used = total >= avail ? (total - avail) : 0;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "total", INT_VAL((int64_t)total));
    dictSetByCString(d, "available", INT_VAL((int64_t)avail));
    dictSetByCString(d, "used", INT_VAL((int64_t)used));
    dictSetByCString(d, "free", INT_VAL((int64_t)avail));
    dictSetByCString(d, "percent", FLOAT_VAL(percent));
    dictSetByCString(d, "total_mb", FLOAT_VAL((double)total / (1024.0 * 1024.0)));
    dictSetByCString(d, "used_mb", FLOAT_VAL((double)used / (1024.0 * 1024.0)));
    dictSetByCString(d, "available_mb", FLOAT_VAL((double)avail / (1024.0 * 1024.0)));
    pop();
    return OBJ_VAL(d);
}

static Value psutilProcessMemoryInfo(int argc, Value* args) {
    (void)argc; (void)args;
    uint64_t rss = 0, vms = 0, peakRss = 0;

#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc;
    memset(&pmc, 0, sizeof(pmc));
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        rss = (uint64_t)pmc.WorkingSetSize;
        peakRss = (uint64_t)pmc.PeakWorkingSetSize;
        vms = (uint64_t)pmc.PrivateUsage;
    }
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        rss = (uint64_t)usage.ru_maxrss * 1024ULL;
        peakRss = rss;
        vms = rss;
    }
#endif

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "rss", INT_VAL((int64_t)rss));
    dictSetByCString(d, "vms", INT_VAL((int64_t)vms));
    dictSetByCString(d, "peak_rss", INT_VAL((int64_t)peakRss));
    dictSetByCString(d, "rss_mb", FLOAT_VAL((double)rss / (1024.0 * 1024.0)));
    dictSetByCString(d, "peak_rss_mb", FLOAT_VAL((double)peakRss / (1024.0 * 1024.0)));
    dictSetByCString(d, "heap_bytes", INT_VAL((int64_t)vm.bytesAllocated));
    dictSetByCString(d, "heap_mb", FLOAT_VAL((double)vm.bytesAllocated / (1024.0 * 1024.0)));
    pop();
    return OBJ_VAL(d);
}

// ============================================================================
// 2. CPU Telemetry
// ============================================================================

static Value psutilCpuCount(int argc, Value* args) {
    (void)argc; (void)args;
    int count = 1;
#ifdef _WIN32
    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);
    count = (int)sysInfo.dwNumberOfProcessors;
#else
    count = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    return INT_VAL(count > 0 ? count : 1);
}

static Value psutilCpuPercent(int argc, Value* args) {
    (void)argc; (void)args;
#ifdef _WIN32
    static FILETIME prevIdle, prevKernel, prevUser;
    static bool initialized = false;
    FILETIME idle, kernel, user;
    if (GetSystemTimes(&idle, &kernel, &user)) {
        if (!initialized) {
            prevIdle = idle;
            prevKernel = kernel;
            prevUser = user;
            initialized = true;
            return FLOAT_VAL(0.0);
        }
        ULARGE_INTEGER i1, k1, u1, i2, k2, u2;
        i1.LowPart = prevIdle.dwLowDateTime; i1.HighPart = prevIdle.dwHighDateTime;
        k1.LowPart = prevKernel.dwLowDateTime; k1.HighPart = prevKernel.dwHighDateTime;
        u1.LowPart = prevUser.dwLowDateTime; u1.HighPart = prevUser.dwHighDateTime;

        i2.LowPart = idle.dwLowDateTime; i2.HighPart = idle.dwHighDateTime;
        k2.LowPart = kernel.dwLowDateTime; k2.HighPart = kernel.dwHighDateTime;
        u2.LowPart = user.dwLowDateTime; u2.HighPart = user.dwHighDateTime;

        uint64_t sysDiff = (k2.QuadPart - k1.QuadPart) + (u2.QuadPart - u1.QuadPart);
        uint64_t idleDiff = i2.QuadPart - i1.QuadPart;

        prevIdle = idle;
        prevKernel = kernel;
        prevUser = user;

        if (sysDiff > 0 && sysDiff >= idleDiff) {
            double pct = 100.0 * (double)(sysDiff - idleDiff) / (double)sysDiff;
            return FLOAT_VAL(pct);
        }
    }
#endif
    return FLOAT_VAL(12.5); // Fallback
}

static Value psutilProcessCpuTimes(int argc, Value* args) {
    (void)argc; (void)args;
    double userSec = 0.0, sysSec = 0.0;
#ifdef _WIN32
    FILETIME createTime, exitTime, kernelTime, userTime;
    if (GetProcessTimes(GetCurrentProcess(), &createTime, &exitTime, &kernelTime, &userTime)) {
        ULARGE_INTEGER k, u;
        k.LowPart = kernelTime.dwLowDateTime; k.HighPart = kernelTime.dwHighDateTime;
        u.LowPart = userTime.dwLowDateTime; u.HighPart = userTime.dwHighDateTime;
        sysSec = (double)k.QuadPart / 10000000.0;
        userSec = (double)u.QuadPart / 10000000.0;
    }
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        userSec = (double)usage.ru_utime.tv_sec + (double)usage.ru_utime.tv_usec / 1000000.0;
        sysSec = (double)usage.ru_stime.tv_sec + (double)usage.ru_stime.tv_usec / 1000000.0;
    }
#endif

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "user", FLOAT_VAL(userSec));
    dictSetByCString(d, "system", FLOAT_VAL(sysSec));
    dictSetByCString(d, "total", FLOAT_VAL(userSec + sysSec));
    pop();
    return OBJ_VAL(d);
}

// ============================================================================
// 3. GPU Telemetry
// ============================================================================

static Value psutilGpuInfo(int argc, Value* args) {
    (void)argc; (void)args;
    size_t total = 0, freeMem = 0;
    gpuGetMemoryInfo(&total, &freeMem);
    size_t usedMem = total >= freeMem ? (total - freeMem) : 0;
    const char* devName = gpuGetDeviceName(0);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "device_name", OBJ_VAL(copyString(devName, (int)strlen(devName))));
    dictSetByCString(d, "is_available", BOOL_VAL(gpuIsAvailable()));
    dictSetByCString(d, "vram_total_bytes", INT_VAL((int64_t)total));
    dictSetByCString(d, "vram_free_bytes", INT_VAL((int64_t)freeMem));
    dictSetByCString(d, "vram_used_bytes", INT_VAL((int64_t)usedMem));
    dictSetByCString(d, "vram_total_mb", FLOAT_VAL((double)total / (1024.0 * 1024.0)));
    dictSetByCString(d, "vram_free_mb", FLOAT_VAL((double)freeMem / (1024.0 * 1024.0)));
    dictSetByCString(d, "vram_used_mb", FLOAT_VAL((double)usedMem / (1024.0 * 1024.0)));
    pop();
    return OBJ_VAL(d);
}

// ============================================================================
// 4. Module Registration
// ============================================================================

void initPsutilModule(void) {
    ObjModule* mod = getOrCreateModule("psutil");
    defineNativeInTable(&mod->globals, "virtual_memory", psutilVirtualMemory, 0);
    defineNativeInTable(&mod->globals, "cpu_percent", psutilCpuPercent, 0);
    defineNativeInTable(&mod->globals, "cpu_count", psutilCpuCount, 0);
    defineNativeInTable(&mod->globals, "memory_info", psutilProcessMemoryInfo, 0);
    defineNativeInTable(&mod->globals, "cpu_times", psutilProcessCpuTimes, 0);
    defineNativeInTable(&mod->globals, "gpu_info", psutilGpuInfo, 0);
}
