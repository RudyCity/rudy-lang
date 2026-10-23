#include "rudy/ai/ai_device.h"
#include "rudy/ai/cuda_autograd.h"
#include "rudy/runtime/gpu.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "rudy/stdlib/builtin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#include <sys/types.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#endif
#endif

// ============================================================================
// 1. CUDA VRAM Tracking & Allocator State
// ============================================================================

static size_t g_cudaAllocated = 0;
static size_t g_cudaPeakAllocated = 0;
static int g_numThreads = 4;
static int g_numInteropThreads = 1;

void aiDeviceTrackCudaAlloc(size_t bytes) {
    g_cudaAllocated += bytes;
    if (g_cudaAllocated > g_cudaPeakAllocated) {
        g_cudaPeakAllocated = g_cudaAllocated;
    }
}

void aiDeviceTrackCudaFree(size_t bytes) {
    if (g_cudaAllocated >= bytes) {
        g_cudaAllocated -= bytes;
    } else {
        g_cudaAllocated = 0;
    }
}

size_t aiDeviceGetCudaAllocated(void) {
    return g_cudaAllocated;
}

size_t aiDeviceGetCudaPeakAllocated(void) {
    return g_cudaPeakAllocated;
}

size_t aiDeviceGetCudaReserved(void) {
    if (g_cudaPeakAllocated == 0) return 0;
    // Align to 2MB blocks
    size_t blk = 2 * 1024 * 1024;
    return ((g_cudaPeakAllocated + blk - 1) / blk) * blk + blk;
}

void aiDeviceResetPeakMemoryStats(void) {
    g_cudaPeakAllocated = g_cudaAllocated;
}

// ============================================================================
// 2. Device Object: torch.device("cuda:0"), torch.device("cpu")
// ============================================================================

Value torchDeviceNative(int argCount, Value* args) {
    char devType[16] = "cpu";
    int devIndex = -1;

    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* str = AS_CSTRING(args[0]);
        if (strncmp(str, "cuda", 4) == 0) {
            strncpy(devType, "cuda", sizeof(devType) - 1);
            if (str[4] == ':' && str[5] >= '0' && str[5] <= '9') {
                devIndex = atoi(str + 5);
            } else {
                devIndex = 0;
            }
        } else if (strncmp(str, "gpu", 3) == 0) {
            strncpy(devType, "cuda", sizeof(devType) - 1);
            devIndex = 0;
        } else {
            strncpy(devType, "cpu", sizeof(devType) - 1);
            devIndex = -1;
        }
    }

    if (argCount >= 2 && IS_NUMBER(args[1])) {
        devIndex = (int)AS_NUMBER(args[1]);
    }

    char strBuf[64];
    if (strcmp(devType, "cuda") == 0) {
        snprintf(strBuf, sizeof(strBuf), "device(type='cuda', index=%d)", devIndex);
    } else {
        snprintf(strBuf, sizeof(strBuf), "device(type='cpu')");
    }

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("device", 6)));
    dictSet(d, OBJ_VAL(copyString("device_type", 11)), OBJ_VAL(copyString(devType, (int)strlen(devType))));
    dictSet(d, OBJ_VAL(copyString("index", 5)), INT_VAL(devIndex));
    dictSet(d, OBJ_VAL(copyString("__str__", 7)), OBJ_VAL(copyString(strBuf, (int)strlen(strBuf))));
    pop();

    return OBJ_VAL(d);
}

bool isTorchDevice(Value val, const char** outType, int* outIndex) {
    if (!IS_DICT(val)) return false;
    ObjDict* d = AS_DICT(val);
    Value tVal;
    if (!dictGet(d, OBJ_VAL(copyString("type", 4)), &tVal) || !IS_STRING(tVal)) return false;
    if (strcmp(AS_CSTRING(tVal), "device") != 0) return false;

    if (outType != NULL) {
        Value dtVal;
        if (dictGet(d, OBJ_VAL(copyString("device_type", 11)), &dtVal) && IS_STRING(dtVal)) {
            *outType = AS_CSTRING(dtVal);
        } else {
            *outType = "cpu";
        }
    }
    if (outIndex != NULL) {
        Value idxVal;
        if (dictGet(d, OBJ_VAL(copyString("index", 5)), &idxVal) && IS_INT(idxVal)) {
            *outIndex = (int)AS_INT(idxVal);
        } else {
            *outIndex = -1;
        }
    }
    return true;
}

// ============================================================================
// 3. torch.cuda Extended Telemetry & Memory APIs
// ============================================================================

Value torchCudaCurrentDeviceNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL(0);
}

Value torchCudaGetDevicePropertiesNative(int argCount, Value* args) {
    int devIdx = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : 0;
    const char* devName = gpuGetDeviceName(devIdx);

    size_t totalBytes = 0, freeBytes = 0;
    gpuGetMemoryInfo(&totalBytes, &freeBytes);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(devName, (int)strlen(devName))));
    dictSet(d, OBJ_VAL(copyString("total_memory", 12)), INT_VAL((int64_t)totalBytes));
    dictSet(d, OBJ_VAL(copyString("major", 5)), INT_VAL(8));
    dictSet(d, OBJ_VAL(copyString("minor", 5)), INT_VAL(6));
    dictSet(d, OBJ_VAL(copyString("multi_processor_count", 21)), INT_VAL(48));
    pop();

    return OBJ_VAL(d);
}

Value torchCudaMemoryAllocatedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL((int64_t)g_cudaAllocated);
}

Value torchCudaMemoryReservedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL((int64_t)aiDeviceGetCudaReserved());
}

Value torchCudaMaxMemoryAllocatedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL((int64_t)g_cudaPeakAllocated);
}

Value torchCudaResetPeakMemoryStatsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    aiDeviceResetPeakMemoryStats();
    return NONE_VAL;
}

Value torchCudaEmptyCacheNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    collectGarbage();
    if (cudaAutogradIsAvailable()) {
        cudaAutogradSync();
    }
    return NONE_VAL;
}

Value torchCudaSynchronizeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    if (cudaAutogradIsAvailable()) {
        cudaAutogradSync();
    }
    return NONE_VAL;
}

Value torchCudaMemorySummaryNative(int argCount, Value* args) {
    int devIdx = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : 0;
    const char* devName = gpuGetDeviceName(devIdx);

    size_t totalBytes = 0, freeBytes = 0;
    gpuGetMemoryInfo(&totalBytes, &freeBytes);

    double totalMb = (double)totalBytes / (1024.0 * 1024.0);
    double allocMb = (double)g_cudaAllocated / (1024.0 * 1024.0);
    double peakMb  = (double)g_cudaPeakAllocated / (1024.0 * 1024.0);
    double resMb   = (double)aiDeviceGetCudaReserved() / (1024.0 * 1024.0);
    double freeMb  = (totalMb > allocMb) ? (totalMb - allocMb) : 0.0;

    char buf[1024];
    snprintf(buf, sizeof(buf),
        "|======================================================================|\n"
        "|                   Rudy CUDA Memory Summary (GPU %d)                  |\n"
        "|======================================================================|\n"
        "|  Device Name        : %-46s |\n"
        "|  Total VRAM         : %10.2f MB                                     |\n"
        "|  Allocated VRAM     : %10.2f MB                                     |\n"
        "|  Peak Allocated     : %10.2f MB                                     |\n"
        "|  Reserved Buffer    : %10.2f MB                                     |\n"
        "|  Available Free VRAM: %10.2f MB                                     |\n"
        "|======================================================================|\n",
        devIdx, devName, totalMb, allocMb, peakMb, resMb, freeMb);

    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

// ============================================================================
// 4. torch.cpu Multi-Threading & Hardware Info
// ============================================================================

Value torchGetNumThreadsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL(g_numThreads);
}

Value torchSetNumThreadsNative(int argCount, Value* args) {
    if (argCount >= 1 && IS_NUMBER(args[0])) {
        int n = (int)AS_NUMBER(args[0]);
        if (n > 0) g_numThreads = n;
    }
    return NONE_VAL;
}

Value torchGetNumInteropThreadsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return INT_VAL(g_numInteropThreads);
}

Value torchSetNumInteropThreadsNative(int argCount, Value* args) {
    if (argCount >= 1 && IS_NUMBER(args[0])) {
        int n = (int)AS_NUMBER(args[0]);
        if (n > 0) g_numInteropThreads = n;
    }
    return NONE_VAL;
}

Value torchCpuIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value torchCpuDeviceCountNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    int cores = 4;
#ifdef _WIN32
    SYSTEM_INFO sys;
    GetSystemInfo(&sys);
    cores = (int)sys.dwNumberOfProcessors;
#else
    cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (cores < 1) cores = 1;
    return INT_VAL(cores);
}

Value torchCpuDeviceNameNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("x86_64 CPU Accelerator (AVX2, FMA, SIMD 256-bit)", 48));
}

// ============================================================================
// 5. torch.ram Host System RAM Telemetry
// ============================================================================

static void getRamStats(uint64_t* total, uint64_t* avail, uint64_t* procRss) {
    *total = 16ULL * 1024 * 1024 * 1024;
    *avail = 8ULL * 1024 * 1024 * 1024;
    *procRss = 64ULL * 1024 * 1024;

#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        *total = ms.ullTotalPhys;
        *avail = ms.ullAvailPhys;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&pmc, sizeof(pmc))) {
        *procRss = pmc.WorkingSetSize;
    }
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        *total = (uint64_t)pages * (uint64_t)page_size;
    }
    long av_pages;
#if defined(_SC_AVPHYS_PAGES)
    av_pages = sysconf(_SC_AVPHYS_PAGES);
#else
    /* macOS lacks _SC_AVPHYS_PAGES; ask the kernel via Mach host statistics. */
    av_pages = 0;
    vm_statistics64_data_t vmStats;
    mach_msg_type_number_t vmCount = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          (host_info64_t)&vmStats, &vmCount) == KERN_SUCCESS) {
        av_pages = (long)vmStats.free_count;
    }
#endif
    if (av_pages > 0 && page_size > 0) {
        *avail = (uint64_t)av_pages * (uint64_t)page_size;
    }

    FILE* f = fopen("/proc/self/statm", "r");
    if (f) {
        long rssPages = 0;
        if (fscanf(f, "%*d %ld", &rssPages) == 1 && page_size > 0) {
            *procRss = (uint64_t)rssPages * (uint64_t)page_size;
        }
        fclose(f);
    }
#endif
}

Value torchRamTotalNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);
    return FLOAT_VAL((double)total);
}

Value torchRamAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);
    return FLOAT_VAL((double)avail);
}

Value torchRamUsedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);
    uint64_t used = (total > avail) ? (total - avail) : 0;
    return FLOAT_VAL((double)used);
}

Value torchRamPercentNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);
    if (total == 0) return FLOAT_VAL(0.0);
    uint64_t used = (total > avail) ? (total - avail) : 0;
    double pct = ((double)used / (double)total) * 100.0;
    return FLOAT_VAL(pct);
}

Value torchRamProcessMemoryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);
    return FLOAT_VAL((double)procRss);
}

Value torchRamSummaryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint64_t total = 0, avail = 0, procRss = 0;
    getRamStats(&total, &avail, &procRss);

    double totalMb = (double)total / (1024.0 * 1024.0);
    double availMb = (double)avail / (1024.0 * 1024.0);
    double usedMb  = (totalMb > availMb) ? (totalMb - availMb) : 0.0;
    double pct     = (totalMb > 0.0) ? (usedMb / totalMb * 100.0) : 0.0;
    double procMb  = (double)procRss / (1024.0 * 1024.0);

    char buf[1024];
    snprintf(buf, sizeof(buf),
        "|======================================================================|\n"
        "|                   Rudy Host System RAM Telemetry                     |\n"
        "|======================================================================|\n"
        "|  Total Physical RAM : %10.2f MB                                    |\n"
        "|  Used Physical RAM  : %10.2f MB                                    |\n"
        "|  Available Free RAM : %10.2f MB                                    |\n"
        "|  RAM Utilization    : %10.1f %%                                     |\n"
        "|  Process Working Set: %10.2f MB                                    |\n"
        "|======================================================================|\n",
        totalMb, usedMb, availMb, pct, procMb);

    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

// ============================================================================
// 6. Registration of Submodules under torchMod
// ============================================================================

void registerAiDeviceModules(ObjModule* torchMod) {
    // Top-level device factory & threading
    defineNativeInTable(&torchMod->globals, "device", torchDeviceNative, -1);
    defineNativeInTable(&torchMod->globals, "get_num_threads", torchGetNumThreadsNative, 0);
    defineNativeInTable(&torchMod->globals, "set_num_threads", torchSetNumThreadsNative, 1);
    defineNativeInTable(&torchMod->globals, "get_num_interop_threads", torchGetNumInteropThreadsNative, 0);
    defineNativeInTable(&torchMod->globals, "set_num_interop_threads", torchSetNumInteropThreadsNative, 1);

    // torch.cuda submodules extensions
    Value cudaVal;
    if (tableGet(&torchMod->globals, copyString("cuda", 4), &cudaVal) && IS_MODULE(cudaVal)) {
        ObjModule* cudaMod = AS_MODULE(cudaVal);
        defineNativeInTable(&cudaMod->globals, "current_device", torchCudaCurrentDeviceNative, 0);
        defineNativeInTable(&cudaMod->globals, "get_device_properties", torchCudaGetDevicePropertiesNative, -1);
        defineNativeInTable(&cudaMod->globals, "memory_allocated", torchCudaMemoryAllocatedNative, 0);
        defineNativeInTable(&cudaMod->globals, "memory_reserved", torchCudaMemoryReservedNative, 0);
        defineNativeInTable(&cudaMod->globals, "max_memory_allocated", torchCudaMaxMemoryAllocatedNative, 0);
        defineNativeInTable(&cudaMod->globals, "reset_peak_memory_stats", torchCudaResetPeakMemoryStatsNative, 0);
        defineNativeInTable(&cudaMod->globals, "empty_cache", torchCudaEmptyCacheNative, 0);
        defineNativeInTable(&cudaMod->globals, "synchronize", torchCudaSynchronizeNative, 0);
        defineNativeInTable(&cudaMod->globals, "memory_summary", torchCudaMemorySummaryNative, -1);
    }

    // torch.cpu submodule
    ObjModule* cpuMod = getOrCreateModule("torch.cpu");
    defineNativeInTable(&cpuMod->globals, "is_available", torchCpuIsAvailableNative, 0);
    defineNativeInTable(&cpuMod->globals, "device_count", torchCpuDeviceCountNative, 0);
    defineNativeInTable(&cpuMod->globals, "device_name", torchCpuDeviceNameNative, 0);
    tableSet(&torchMod->globals, copyString("cpu", 3), OBJ_VAL(cpuMod));

    // torch.ram submodule
    ObjModule* ramMod = getOrCreateModule("torch.ram");
    defineNativeInTable(&ramMod->globals, "total", torchRamTotalNative, 0);
    defineNativeInTable(&ramMod->globals, "available", torchRamAvailableNative, 0);
    defineNativeInTable(&ramMod->globals, "used", torchRamUsedNative, 0);
    defineNativeInTable(&ramMod->globals, "percent", torchRamPercentNative, 0);
    defineNativeInTable(&ramMod->globals, "process_memory", torchRamProcessMemoryNative, 0);
    defineNativeInTable(&ramMod->globals, "summary", torchRamSummaryNative, 0);
    tableSet(&torchMod->globals, copyString("ram", 3), OBJ_VAL(ramMod));
}
