// =============================================================================
// webgpu_native.c — real WebGPU compute through wgpu-native
// =============================================================================
// Loads third_party/webgpu/lib/wgpu_native.dll (or a system copy) at runtime
// and binds the small subset of webgpu.h needed for compute: instance, adapter,
// device, WGSL shader, storage buffers, bind group, pipeline, dispatch and
// read-back. When the DLL or an adapter is missing every entry point returns
// false/NULL and webgpu.c keeps the documented simulation.
// =============================================================================

#include "rudy/polyglot/webgpu_native.h"
#include "webgpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
static HMODULE g_lib = NULL;
#else
#include <dlfcn.h>
#include <unistd.h>
static void* g_lib = NULL;
#endif

/* --- dynamically bound entry points ------------------------------------- */
typedef WGPUInstance (*PFN_wgpuCreateInstance)(WGPUInstanceDescriptor const*);
typedef void (*PFN_wgpuInstanceRelease)(WGPUInstance);
typedef WGPUFuture (*PFN_wgpuInstanceRequestAdapter)(WGPUInstance, WGPURequestAdapterOptions const*, WGPURequestAdapterCallbackInfo);
typedef void (*PFN_wgpuInstanceProcessEvents)(WGPUInstance);
typedef WGPUFuture (*PFN_wgpuAdapterRequestDevice)(WGPUAdapter, WGPUDeviceDescriptor const*, WGPURequestDeviceCallbackInfo);
typedef WGPUStatus (*PFN_wgpuAdapterGetInfo)(WGPUAdapter, WGPUAdapterInfo*);
typedef void (*PFN_wgpuAdapterRelease)(WGPUAdapter);
typedef WGPUQueue (*PFN_wgpuDeviceGetQueue)(WGPUDevice);
typedef WGPUBuffer (*PFN_wgpuDeviceCreateBuffer)(WGPUDevice, WGPUBufferDescriptor const*);
typedef WGPUShaderModule (*PFN_wgpuDeviceCreateShaderModule)(WGPUDevice, WGPUShaderModuleDescriptor const*);
typedef WGPUComputePipeline (*PFN_wgpuDeviceCreateComputePipeline)(WGPUDevice, WGPUComputePipelineDescriptor const*);
typedef WGPUBindGroup (*PFN_wgpuDeviceCreateBindGroup)(WGPUDevice, WGPUBindGroupDescriptor const*);
typedef WGPUCommandEncoder (*PFN_wgpuDeviceCreateCommandEncoder)(WGPUDevice, WGPUCommandEncoderDescriptor const*);
typedef void (*PFN_wgpuDeviceRelease)(WGPUDevice);
typedef WGPUBindGroupLayout (*PFN_wgpuComputePipelineGetBindGroupLayout)(WGPUComputePipeline, uint32_t);
typedef void (*PFN_wgpuComputePipelineRelease)(WGPUComputePipeline);
typedef void (*PFN_wgpuQueueWriteBuffer)(WGPUQueue, WGPUBuffer, uint64_t, void const*, size_t);
typedef void (*PFN_wgpuQueueSubmit)(WGPUQueue, size_t, WGPUCommandBuffer const*);
typedef WGPUComputePassEncoder (*PFN_wgpuCommandEncoderBeginComputePass)(WGPUCommandEncoder, WGPUComputePassDescriptor const*);
typedef void (*PFN_wgpuCommandEncoderCopyBufferToBuffer)(WGPUCommandEncoder, WGPUBuffer, uint64_t, WGPUBuffer, uint64_t, uint64_t);
typedef WGPUCommandBuffer (*PFN_wgpuCommandEncoderFinish)(WGPUCommandEncoder, WGPUCommandBufferDescriptor const*);
typedef void (*PFN_wgpuCommandEncoderRelease)(WGPUCommandEncoder);
typedef void (*PFN_wgpuComputePassEncoderSetPipeline)(WGPUComputePassEncoder, WGPUComputePipeline);
typedef void (*PFN_wgpuComputePassEncoderSetBindGroup)(WGPUComputePassEncoder, uint32_t, WGPUBindGroup, size_t, uint32_t const*);
typedef void (*PFN_wgpuComputePassEncoderDispatchWorkgroups)(WGPUComputePassEncoder, uint32_t, uint32_t, uint32_t);
typedef void (*PFN_wgpuComputePassEncoderEnd)(WGPUComputePassEncoder);
typedef void (*PFN_wgpuComputePassEncoderRelease)(WGPUComputePassEncoder);
typedef void (*PFN_wgpuCommandBufferRelease)(WGPUCommandBuffer);
typedef void (*PFN_wgpuBindGroupRelease)(WGPUBindGroup);
typedef void (*PFN_wgpuShaderModuleRelease)(WGPUShaderModule);
typedef void (*PFN_wgpuBufferRelease)(WGPUBuffer);
typedef void (*PFN_wgpuBufferDestroy)(WGPUBuffer);
typedef WGPUFuture (*PFN_wgpuBufferMapAsync)(WGPUBuffer, WGPUMapMode, size_t, size_t, WGPUBufferMapCallbackInfo);
typedef void* (*PFN_wgpuBufferGetMappedRange)(WGPUBuffer, size_t, size_t);
typedef void (*PFN_wgpuBufferUnmap)(WGPUBuffer);
typedef void (*PFN_wgpuDevicePushErrorScope)(WGPUDevice, WGPUErrorFilter);
typedef WGPUFuture (*PFN_wgpuDevicePopErrorScope)(WGPUDevice, WGPUPopErrorScopeCallbackInfo);

static PFN_wgpuCreateInstance p_wgpuCreateInstance;
static PFN_wgpuInstanceRelease p_wgpuInstanceRelease;
static PFN_wgpuInstanceRequestAdapter p_wgpuInstanceRequestAdapter;
static PFN_wgpuInstanceProcessEvents p_wgpuInstanceProcessEvents;
static PFN_wgpuAdapterRequestDevice p_wgpuAdapterRequestDevice;
static PFN_wgpuAdapterGetInfo p_wgpuAdapterGetInfo;
static PFN_wgpuAdapterRelease p_wgpuAdapterRelease;
static PFN_wgpuDeviceGetQueue p_wgpuDeviceGetQueue;
static PFN_wgpuDeviceCreateBuffer p_wgpuDeviceCreateBuffer;
static PFN_wgpuDeviceCreateShaderModule p_wgpuDeviceCreateShaderModule;
static PFN_wgpuDeviceCreateComputePipeline p_wgpuDeviceCreateComputePipeline;
static PFN_wgpuDeviceCreateBindGroup p_wgpuDeviceCreateBindGroup;
static PFN_wgpuDeviceCreateCommandEncoder p_wgpuDeviceCreateCommandEncoder;
static PFN_wgpuDeviceRelease p_wgpuDeviceRelease;
static PFN_wgpuComputePipelineGetBindGroupLayout p_wgpuComputePipelineGetBindGroupLayout;
static PFN_wgpuComputePipelineRelease p_wgpuComputePipelineRelease;
static PFN_wgpuQueueWriteBuffer p_wgpuQueueWriteBuffer;
static PFN_wgpuQueueSubmit p_wgpuQueueSubmit;
static PFN_wgpuCommandEncoderBeginComputePass p_wgpuCommandEncoderBeginComputePass;
static PFN_wgpuCommandEncoderCopyBufferToBuffer p_wgpuCommandEncoderCopyBufferToBuffer;
static PFN_wgpuCommandEncoderFinish p_wgpuCommandEncoderFinish;
static PFN_wgpuCommandEncoderRelease p_wgpuCommandEncoderRelease;
static PFN_wgpuComputePassEncoderSetPipeline p_wgpuComputePassEncoderSetPipeline;
static PFN_wgpuComputePassEncoderSetBindGroup p_wgpuComputePassEncoderSetBindGroup;
static PFN_wgpuComputePassEncoderDispatchWorkgroups p_wgpuComputePassEncoderDispatchWorkgroups;
static PFN_wgpuComputePassEncoderEnd p_wgpuComputePassEncoderEnd;
static PFN_wgpuComputePassEncoderRelease p_wgpuComputePassEncoderRelease;
static PFN_wgpuCommandBufferRelease p_wgpuCommandBufferRelease;
static PFN_wgpuBindGroupRelease p_wgpuBindGroupRelease;
static PFN_wgpuShaderModuleRelease p_wgpuShaderModuleRelease;
static PFN_wgpuBufferRelease p_wgpuBufferRelease;
static PFN_wgpuBufferDestroy p_wgpuBufferDestroy;
static PFN_wgpuBufferMapAsync p_wgpuBufferMapAsync;
static PFN_wgpuBufferGetMappedRange p_wgpuBufferGetMappedRange;
static PFN_wgpuBufferUnmap p_wgpuBufferUnmap;
static PFN_wgpuDevicePushErrorScope p_wgpuDevicePushErrorScope;
static PFN_wgpuDevicePopErrorScope p_wgpuDevicePopErrorScope;

static char g_error[512] = "";
static bool g_tried = false;
static bool g_ok = false;
static WGPUInstance g_instance = NULL;
static WGPUAdapter g_adapter = NULL;
static WGPUDevice g_device = NULL;
static WGPUQueue g_queue = NULL;
static char g_adapterName[256] = "unavailable";
static char g_backendName[64] = "none";

struct WgpuNativeShader { WGPUShaderModule module; };
struct WgpuNativeBuffer { WGPUBuffer buffer; uint64_t size; };

static void setError(const char* msg) {
    snprintf(g_error, sizeof(g_error), "%s", msg ? msg : "webgpu: unknown error");
}

const char* wgpuNativeLastError(void) { return g_error; }

static void* libSymbol(const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress(g_lib, name);
#else
    return dlsym(g_lib, name);
#endif
}

static bool loadLibrary(void) {
#ifdef _WIN32
    g_lib = LoadLibraryA("wgpu_native.dll");
    if (!g_lib) g_lib = LoadLibraryA("third_party\\webgpu\\lib\\wgpu_native.dll");
#else
    g_lib = dlopen("libwgpu_native.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_lib) g_lib = dlopen("third_party/webgpu/lib/libwgpu_native.so", RTLD_NOW | RTLD_LOCAL);
#endif
    return g_lib != NULL;
}

#define BIND(name) do { \
        void* sym = libSymbol(#name); \
        if (!sym) { setError("webgpu: missing symbol " #name); g_ok = false; return false; } \
        memcpy(&p_##name, &sym, sizeof(p_##name)); \
    } while (0)

static bool bindAll(void) {
    BIND(wgpuCreateInstance);
    BIND(wgpuInstanceRelease);
    BIND(wgpuInstanceRequestAdapter);
    BIND(wgpuInstanceProcessEvents);
    BIND(wgpuAdapterRequestDevice);
    BIND(wgpuAdapterGetInfo);
    BIND(wgpuAdapterRelease);
    BIND(wgpuDeviceGetQueue);
    BIND(wgpuDeviceCreateBuffer);
    BIND(wgpuDeviceCreateShaderModule);
    BIND(wgpuDeviceCreateComputePipeline);
    BIND(wgpuDeviceCreateBindGroup);
    BIND(wgpuDeviceCreateCommandEncoder);
    BIND(wgpuDeviceRelease);
    BIND(wgpuComputePipelineGetBindGroupLayout);
    BIND(wgpuComputePipelineRelease);
    BIND(wgpuQueueWriteBuffer);
    BIND(wgpuQueueSubmit);
    BIND(wgpuCommandEncoderBeginComputePass);
    BIND(wgpuCommandEncoderCopyBufferToBuffer);
    BIND(wgpuCommandEncoderFinish);
    BIND(wgpuCommandEncoderRelease);
    BIND(wgpuComputePassEncoderSetPipeline);
    BIND(wgpuComputePassEncoderSetBindGroup);
    BIND(wgpuComputePassEncoderDispatchWorkgroups);
    BIND(wgpuComputePassEncoderEnd);
    BIND(wgpuComputePassEncoderRelease);
    BIND(wgpuCommandBufferRelease);
    BIND(wgpuBindGroupRelease);
    BIND(wgpuShaderModuleRelease);
    BIND(wgpuBufferRelease);
    BIND(wgpuBufferDestroy);
    BIND(wgpuBufferMapAsync);
    BIND(wgpuBufferGetMappedRange);
    BIND(wgpuBufferUnmap);
    BIND(wgpuDevicePushErrorScope);
    BIND(wgpuDevicePopErrorScope);
    return true;
}

/* --- async callbacks ---------------------------------------------------- */
static volatile int g_adapterDone = 0;
static volatile int g_deviceDone = 0;
static volatile int g_mapDone = 0;
static volatile int g_scopeDone = 0;
static volatile int g_scopeFailed = 0;

static void onErrorScope(WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message,
                         void* userdata1, void* userdata2) {
    (void)userdata1; (void)userdata2;
    if (status != WGPUPopErrorScopeStatus_Success || type != WGPUErrorType_NoError) {
        g_scopeFailed = 1;
        if (message.data) setError(message.data);
        else setError("webgpu: validation error");
    }
    g_scopeDone = 1;
}

static void onAdapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message,
                      void* userdata1, void* userdata2) {
    (void)userdata1; (void)userdata2;
    if (status == WGPURequestAdapterStatus_Success) {
        g_adapter = adapter;
    } else {
        setError(message.data ? message.data : "webgpu: adapter request failed");
    }
    g_adapterDone = 1;
}

static void onDevice(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message,
                     void* userdata1, void* userdata2) {
    (void)userdata1; (void)userdata2;
    if (status == WGPURequestDeviceStatus_Success) {
        g_device = device;
    } else {
        setError(message.data ? message.data : "webgpu: device request failed");
    }
    g_deviceDone = 1;
}

static void onMap(WGPUMapAsyncStatus status, WGPUStringView message, void* userdata1, void* userdata2) {
    (void)userdata1; (void)userdata2;
    if (status != WGPUMapAsyncStatus_Success) {
        setError(message.data ? message.data : "webgpu: buffer map failed");
    }
    g_mapDone = 1;
}

static void pumpEvents(int iterations) {
    for (int i = 0; i < iterations; i++) {
        if (p_wgpuInstanceProcessEvents && g_instance) p_wgpuInstanceProcessEvents(g_instance);
#ifdef _WIN32
        Sleep(2);
#else
        usleep(2000);
#endif
    }
}

bool wgpuNativeInit(void) {
    if (g_ok) return true;
    if (g_tried && !g_ok) return false;
    g_tried = true;
    g_ok = false;

    if (!loadLibrary()) {
        setError("webgpu: wgpu_native DLL not found");
        return false;
    }
    if (!bindAll()) return false;

    g_instance = p_wgpuCreateInstance(NULL);
    if (!g_instance) { setError("webgpu: cannot create instance"); return false; }

    WGPURequestAdapterOptions options;
    memset(&options, 0, sizeof(options));
    options.powerPreference = WGPUPowerPreference_HighPerformance;

    WGPURequestAdapterCallbackInfo adapterCb;
    memset(&adapterCb, 0, sizeof(adapterCb));
    adapterCb.mode = WGPUCallbackMode_AllowProcessEvents;
    adapterCb.callback = onAdapter;
    g_adapterDone = 0;
    p_wgpuInstanceRequestAdapter(g_instance, &options, adapterCb);
    for (int i = 0; i < 2000 && !g_adapterDone; i++) pumpEvents(1);
    if (!g_adapter) { setError("webgpu: no GPU adapter available"); return false; }

    WGPUAdapterInfo info;
    memset(&info, 0, sizeof(info));
    if (p_wgpuAdapterGetInfo(g_adapter, &info) == WGPUStatus_Success) {
        if (info.device.data) {
            size_t n = info.device.length < sizeof(g_adapterName) - 1 ? info.device.length : sizeof(g_adapterName) - 1;
            memcpy(g_adapterName, info.device.data, n);
            g_adapterName[n] = '\0';
        }
        switch (info.backendType) {
            case WGPUBackendType_Vulkan: snprintf(g_backendName, sizeof(g_backendName), "Vulkan"); break;
            case WGPUBackendType_D3D12: snprintf(g_backendName, sizeof(g_backendName), "Direct3D 12"); break;
            case WGPUBackendType_Metal: snprintf(g_backendName, sizeof(g_backendName), "Metal"); break;
            case WGPUBackendType_OpenGL: snprintf(g_backendName, sizeof(g_backendName), "OpenGL"); break;
            default: snprintf(g_backendName, sizeof(g_backendName), "WebGPU"); break;
        }
    }

    WGPURequestDeviceCallbackInfo deviceCb;
    memset(&deviceCb, 0, sizeof(deviceCb));
    deviceCb.mode = WGPUCallbackMode_AllowProcessEvents;
    deviceCb.callback = onDevice;
    g_deviceDone = 0;
    p_wgpuAdapterRequestDevice(g_adapter, NULL, deviceCb);
    for (int i = 0; i < 2000 && !g_deviceDone; i++) pumpEvents(1);
    if (!g_device) { setError("webgpu: cannot create device"); return false; }

    g_queue = p_wgpuDeviceGetQueue(g_device);
    if (!g_queue) { setError("webgpu: cannot get queue"); return false; }
    g_ok = true;
    return true;
}

bool wgpuNativeAvailable(void) { return wgpuNativeInit(); }
const char* wgpuNativeAdapterName(void) { return g_ok ? g_adapterName : "unavailable"; }
const char* wgpuNativeBackendName(void) { return g_ok ? g_backendName : "none"; }

WgpuNativeShader* wgpuNativeCreateShader(const char* wgsl) {
    if (!wgpuNativeInit() || !wgsl) return NULL;
    WGPUShaderSourceWGSL source;
    memset(&source, 0, sizeof(source));
    source.chain.sType = WGPUSType_ShaderSourceWGSL;
    source.code.data = wgsl;
    source.code.length = strlen(wgsl);

    WGPUShaderModuleDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.nextInChain = &source.chain;
    WGPUShaderModule module = p_wgpuDeviceCreateShaderModule(g_device, &desc);
    if (!module) { setError("webgpu: shader compilation failed"); return NULL; }
    WgpuNativeShader* shader = (WgpuNativeShader*)calloc(1, sizeof(WgpuNativeShader));
    if (!shader) { p_wgpuShaderModuleRelease(module); return NULL; }
    shader->module = module;
    return shader;
}

void wgpuNativeDestroyShader(WgpuNativeShader* shader) {
    if (!shader) return;
    if (shader->module && p_wgpuShaderModuleRelease) p_wgpuShaderModuleRelease(shader->module);
    free(shader);
}

WgpuNativeBuffer* wgpuNativeCreateBuffer(uint64_t size, uint32_t usage, const void* data) {
    if (!wgpuNativeInit() || size == 0) return NULL;
    WGPUBufferDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.usage = (WGPUBufferUsage)usage;
    desc.size = size;
    desc.mappedAtCreation = false;
    WGPUBuffer buffer = p_wgpuDeviceCreateBuffer(g_device, &desc);
    if (!buffer) { setError("webgpu: buffer creation failed"); return NULL; }
    WgpuNativeBuffer* out = (WgpuNativeBuffer*)calloc(1, sizeof(WgpuNativeBuffer));
    if (!out) { p_wgpuBufferRelease(buffer); return NULL; }
    out->buffer = buffer;
    out->size = size;
    if (data) p_wgpuQueueWriteBuffer(g_queue, buffer, 0, data, (size_t)size);
    return out;
}

void wgpuNativeDestroyBuffer(WgpuNativeBuffer* buffer) {
    if (!buffer) return;
    if (buffer->buffer) {
        p_wgpuBufferDestroy(buffer->buffer);
        p_wgpuBufferRelease(buffer->buffer);
    }
    free(buffer);
}

bool wgpuNativeWriteBuffer(WgpuNativeBuffer* buffer, const void* data, uint64_t size) {
    if (!buffer || !data || size > buffer->size) return false;
    p_wgpuQueueWriteBuffer(g_queue, buffer->buffer, 0, data, (size_t)size);
    return true;
}

bool wgpuNativeDispatch(WgpuNativeShader* shader, WgpuNativeBuffer** buffers, int bufferCount,
                        uint32_t x, uint32_t y, uint32_t z) {
    if (!shader || !wgpuNativeInit()) return false;

    /* Capture validation errors instead of letting wgpu-native's uncaptured
     * error handler abort the process. */
    g_scopeDone = 0;
    g_scopeFailed = 0;
    p_wgpuDevicePushErrorScope(g_device, WGPUErrorFilter_Validation);

    WGPUComputeState state;
    memset(&state, 0, sizeof(state));
    state.module = shader->module;
    state.entryPoint.data = "main";
    state.entryPoint.length = 4;

    WGPUComputePipelineDescriptor pipelineDesc;
    memset(&pipelineDesc, 0, sizeof(pipelineDesc));
    pipelineDesc.layout = NULL;          /* auto layout */
    pipelineDesc.compute = state;

    WGPUComputePipeline pipeline = p_wgpuDeviceCreateComputePipeline(g_device, &pipelineDesc);
    if (!pipeline) { setError("webgpu: compute pipeline creation failed"); return false; }

    WGPUBindGroupLayout layout = p_wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    WGPUBindGroupEntry* entries = (WGPUBindGroupEntry*)calloc((size_t)(bufferCount > 0 ? bufferCount : 1), sizeof(WGPUBindGroupEntry));
    if (!entries) { p_wgpuComputePipelineRelease(pipeline); return false; }
    for (int i = 0; i < bufferCount; i++) {
        entries[i].binding = (uint32_t)i;
        entries[i].buffer = buffers[i]->buffer;
        entries[i].offset = 0;
        entries[i].size = buffers[i]->size;
    }

    WGPUBindGroupDescriptor bgDesc;
    memset(&bgDesc, 0, sizeof(bgDesc));
    bgDesc.layout = layout;
    bgDesc.entryCount = (size_t)bufferCount;
    bgDesc.entries = entries;
    WGPUBindGroup bindGroup = NULL;
    if (bufferCount > 0) {
        bindGroup = p_wgpuDeviceCreateBindGroup(g_device, &bgDesc);
        free(entries);
        if (!bindGroup) {
            p_wgpuComputePipelineRelease(pipeline);
            setError("webgpu: bind group creation failed (shader bindings do not match the buffers)");
            /* Pop the validation scope so the error is consumed. */
            WGPUPopErrorScopeCallbackInfo failCb;
            memset(&failCb, 0, sizeof(failCb));
            failCb.mode = WGPUCallbackMode_AllowProcessEvents;
            failCb.callback = onErrorScope;
            p_wgpuDevicePopErrorScope(g_device, failCb);
            for (int i = 0; i < 2000 && !g_scopeDone; i++) pumpEvents(1);
            return false;
        }
    } else {
        free(entries);
    }

    WGPUCommandEncoder encoder = p_wgpuDeviceCreateCommandEncoder(g_device, NULL);
    WGPUComputePassEncoder pass = p_wgpuCommandEncoderBeginComputePass(encoder, NULL);
    p_wgpuComputePassEncoderSetPipeline(pass, pipeline);
    if (bindGroup) p_wgpuComputePassEncoderSetBindGroup(pass, 0, bindGroup, 0, NULL);
    p_wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
    p_wgpuComputePassEncoderEnd(pass);
    WGPUCommandBuffer commands = p_wgpuCommandEncoderFinish(encoder, NULL);
    p_wgpuQueueSubmit(g_queue, 1, &commands);

    p_wgpuCommandBufferRelease(commands);
    p_wgpuComputePassEncoderRelease(pass);
    p_wgpuCommandEncoderRelease(encoder);
    if (bindGroup) p_wgpuBindGroupRelease(bindGroup);
    p_wgpuComputePipelineRelease(pipeline);

    WGPUPopErrorScopeCallbackInfo scopeCb;
    memset(&scopeCb, 0, sizeof(scopeCb));
    scopeCb.mode = WGPUCallbackMode_AllowProcessEvents;
    scopeCb.callback = onErrorScope;
    p_wgpuDevicePopErrorScope(g_device, scopeCb);
    for (int i = 0; i < 2000 && !g_scopeDone; i++) pumpEvents(1);
    if (g_scopeFailed) return false;
    return true;
}

bool wgpuNativeReadBuffer(WgpuNativeBuffer* buffer, void* out, uint64_t size) {
    if (!buffer || !out || size > buffer->size || !wgpuNativeInit()) return false;

    WGPUBufferDescriptor desc;
    memset(&desc, 0, sizeof(desc));
    desc.usage = (WGPUBufferUsage)(WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
    desc.size = buffer->size;
    WGPUBuffer staging = p_wgpuDeviceCreateBuffer(g_device, &desc);
    if (!staging) { setError("webgpu: staging buffer creation failed"); return false; }

    WGPUCommandEncoder encoder = p_wgpuDeviceCreateCommandEncoder(g_device, NULL);
    p_wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer->buffer, 0, staging, 0, buffer->size);
    WGPUCommandBuffer commands = p_wgpuCommandEncoderFinish(encoder, NULL);
    p_wgpuQueueSubmit(g_queue, 1, &commands);
    p_wgpuCommandBufferRelease(commands);
    p_wgpuCommandEncoderRelease(encoder);

    WGPUBufferMapCallbackInfo mapCb;
    memset(&mapCb, 0, sizeof(mapCb));
    mapCb.mode = WGPUCallbackMode_AllowProcessEvents;
    mapCb.callback = onMap;
    g_mapDone = 0;
    p_wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, (size_t)buffer->size, mapCb);
    for (int i = 0; i < 5000 && !g_mapDone; i++) pumpEvents(1);
    if (!g_mapDone) {
        p_wgpuBufferRelease(staging);
        setError("webgpu: buffer map timed out");
        return false;
    }

    const void* mapped = p_wgpuBufferGetMappedRange(staging, 0, (size_t)buffer->size);
    if (!mapped) {
        p_wgpuBufferUnmap(staging);
        p_wgpuBufferRelease(staging);
        setError("webgpu: mapped range unavailable");
        return false;
    }
    memcpy(out, mapped, (size_t)size);
    p_wgpuBufferUnmap(staging);
    p_wgpuBufferRelease(staging);
    return true;
}
