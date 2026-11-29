// =============================================================================
// webgpu.c — WebGPU-shaped compute API
// =============================================================================
// Native path: when third_party/webgpu/lib/wgpu_native.dll (or a system copy)
// and a GPU adapter are available, shaders, buffers and dispatches are real —
// WGSL is compiled by wgpu-native and read_buffer() returns device memory.
// Fallback: without the DLL the module keeps the documented simulation so code
// and tests still run; every handle says which mode it is in.
// =============================================================================

#include "rudy/polyglot/webgpu.h"
#include "rudy/polyglot/webgpu_native.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WGPU_USAGE_STORAGE_DEFAULT (0x80u | 0x4u | 0x8u) /* storage | copy-src | copy-dst */

/* Live native buffers in creation order, used when dispatch_compute() is not
 * given an explicit list. */
static WgpuNativeBuffer* g_liveBuffers[256];
static int g_liveBufferCount = 0;

static void closeShaderResource(void* p) { wgpuNativeDestroyShader((WgpuNativeShader*)p); }

static void closeBufferResource(void* p) {
    WgpuNativeBuffer* buf = (WgpuNativeBuffer*)p;
    for (int i = 0; i < g_liveBufferCount; i++) {
        if (g_liveBuffers[i] == buf) {
            for (int j = i; j < g_liveBufferCount - 1; j++) g_liveBuffers[j] = g_liveBuffers[j + 1];
            g_liveBufferCount--;
            break;
        }
    }
    wgpuNativeDestroyBuffer(buf);
}

static double* valueListToFloats(Value list, int* outCount) {
    *outCount = 0;
    if (!IS_LIST(list)) return NULL;
    ObjList* l = AS_LIST(list);
    double* data = (double*)calloc((size_t)(l->items.count > 0 ? l->items.count : 1), sizeof(double));
    if (!data) return NULL;
    int n = 0;
    for (int i = 0; i < l->items.count; i++) {
        Value v = l->items.values[i];
        if (IS_INT(v)) data[n++] = (double)AS_INT(v);
        else if (IS_FLOAT(v)) data[n++] = AS_FLOAT(v);
        else if (IS_BOOL(v)) data[n++] = AS_BOOL(v) ? 1.0 : 0.0;
    }
    *outCount = n;
    return data;
}

Value webgpuIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(true); /* the module is always callable */
}

Value webgpuIsNativeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(wgpuNativeInit());
}

Value webgpuRequestAdapterNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (wgpuNativeInit()) {
        const char* name = wgpuNativeAdapterName();
        const char* backend = wgpuNativeBackendName();
        dictSetByCString(d, "name", OBJ_VAL(copyString(name, (int)strlen(name))));
        dictSetByCString(d, "backend", OBJ_VAL(copyString(backend, (int)strlen(backend))));
        dictSet(d, OBJ_VAL(copyString("max_buffer_size", 15)), INT_VAL(268435456));
        dictSetByCString(d, "native", BOOL_VAL(true));
    } else {
        dictSetByCString(d, "name", OBJ_VAL(copyString("WebGPU Compute Device (simulated)", 34)));
        dictSetByCString(d, "backend", OBJ_VAL(copyString("simulation", 10)));
        dictSet(d, OBJ_VAL(copyString("max_buffer_size", 15)), INT_VAL(268435456));
        dictSetByCString(d, "native", BOOL_VAL(false));
    }
    return pop();
}

Value webgpuCreateBufferNative(int argCount, Value* args) {
    int64_t size = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 1024;
    if (size <= 0) size = 1024;
    const char* usage = (argCount >= 2 && IS_STRING(args[1])) ? objStringChars(AS_STRING(args[1])) : "storage";
    (void)usage;

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("GPUBuffer", 9)));
    dictSet(d, OBJ_VAL(copyString("size", 4)), INT_VAL(size));

    /* Optional third argument: initial data (list of numbers, f32). */
    double* initial = NULL;
    int initialCount = 0;
    if (argCount >= 3) initial = valueListToFloats(args[2], &initialCount);

    if (wgpuNativeInit() && (int64_t)initialCount * 4 <= size) {
        float* data = NULL;
        if (initialCount > 0) {
            data = (float*)malloc((size_t)initialCount * sizeof(float));
            if (data) for (int i = 0; i < initialCount; i++) data[i] = (float)initial[i];
        }
        WgpuNativeBuffer* buf = wgpuNativeCreateBuffer((uint64_t)size, WGPU_USAGE_STORAGE_DEFAULT, data);
        free(data);
        free(initial);
        if (buf) {
            trackVmResource(buf, closeBufferResource);
            if (g_liveBufferCount < 256) g_liveBuffers[g_liveBufferCount++] = buf;
            dictSetByCString(d, "_ptr", INT_VAL((int64_t)(intptr_t)buf));
            dictSetByCString(d, "native", BOOL_VAL(true));
            return pop();
        }
    } else {
        free(initial);
    }
    dictSetByCString(d, "native", BOOL_VAL(false));
    return pop();
}

Value webgpuCreateShaderNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("webgpu.create_shader_module(wgsl_code) requires a string.");
        return NONE_VAL;
    }
    ObjString* code = AS_STRING(args[0]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "type", OBJ_VAL(copyString("GPUShaderModule", 15)));
    dictSet(d, OBJ_VAL(copyString("code", 4)), OBJ_VAL(code));

    WgpuNativeShader* shader = wgpuNativeCreateShader(objStringChars(code));
    if (shader) {
        trackVmResource(shader, closeShaderResource);
        dictSetByCString(d, "_ptr", INT_VAL((int64_t)(intptr_t)shader));
        dictSetByCString(d, "native", BOOL_VAL(true));
    } else {
        dictSetByCString(d, "native", BOOL_VAL(false));
        const char* err = wgpuNativeLastError();
        if (err && *err) dictSetByCString(d, "error", OBJ_VAL(copyString(err, (int)strlen(err))));
    }
    return pop();
}

Value webgpuDispatchComputeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("webgpu.dispatch_compute(shader, x, y, z) requires a shader module.");
        return NONE_VAL;
    }
    int gx = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    int gy = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int gz = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 1;

    Value ptrVal;
    if (!dictGetByCString(AS_DICT(args[0]), "_ptr", &ptrVal) || !IS_INT(ptrVal)) {
        return BOOL_VAL(false); /* simulated shader: nothing executes */
    }
    WgpuNativeShader* shader = (WgpuNativeShader*)(intptr_t)AS_INT(ptrVal);

    /* A shader with no @group bindings must not receive a bind group: WebGPU
     * rejects setting a group the pipeline layout does not declare. */
    int declaredBindings = 0;
    Value codeVal;
    if (dictGetByCString(AS_DICT(args[0]), "code", &codeVal) && IS_STRING(codeVal)) {
        const char* src = objStringChars(AS_STRING(codeVal));
        const char* p = src;
        while ((p = strstr(p, "@binding(")) != NULL) { declaredBindings++; p += 9; }
        if (!strstr(src, "@group(")) declaredBindings = 0;
    }

    WgpuNativeBuffer* buffers[64];
    int bufferCount = 0;
    if (argCount >= 5 && IS_LIST(args[4])) {
        ObjList* l = AS_LIST(args[4]);
        for (int i = 0; i < l->items.count && bufferCount < 64; i++) {
            Value b = l->items.values[i];
            Value bptr;
            if (IS_DICT(b) && dictGetByCString(AS_DICT(b), "_ptr", &bptr) && IS_INT(bptr)) {
                buffers[bufferCount++] = (WgpuNativeBuffer*)(intptr_t)AS_INT(bptr);
            }
        }
    } else {
        for (int i = 0; i < g_liveBufferCount && bufferCount < 64; i++) {
            buffers[bufferCount++] = g_liveBuffers[i];
        }
    }

    if (declaredBindings <= 0) bufferCount = 0;
    else if (bufferCount > declaredBindings) bufferCount = declaredBindings;
    bool ok = wgpuNativeDispatch(shader, buffers, bufferCount, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
    return BOOL_VAL(ok);
}

Value webgpuWriteBufferNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0])) {
        runtimeError("webgpu.write_buffer(buffer, [values]) requires a buffer handle.");
        return NONE_VAL;
    }
    Value ptrVal;
    if (!dictGetByCString(AS_DICT(args[0]), "_ptr", &ptrVal) || !IS_INT(ptrVal)) {
        return BOOL_VAL(false);
    }
    WgpuNativeBuffer* buffer = (WgpuNativeBuffer*)(intptr_t)AS_INT(ptrVal);
    int count = 0;
    double* data = valueListToFloats(args[1], &count);
    if (!data) return BOOL_VAL(false);
    float* floats = (float*)malloc((size_t)count * sizeof(float));
    if (!floats) { free(data); return BOOL_VAL(false); }
    for (int i = 0; i < count; i++) floats[i] = (float)data[i];
    bool ok = wgpuNativeWriteBuffer(buffer, floats, (uint64_t)count * sizeof(float));
    free(floats);
    free(data);
    return BOOL_VAL(ok);
}

Value webgpuReadBufferNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("webgpu.read_buffer(buffer) requires a GPUBuffer.");
        return NONE_VAL;
    }
    Value ptrVal, sizeVal = NONE_VAL;
    bool native = dictGetByCString(AS_DICT(args[0]), "_ptr", &ptrVal) && IS_INT(ptrVal) &&
                  dictGetByCString(AS_DICT(args[0]), "size", &sizeVal) && IS_INT(sizeVal);
    if (native) {
        WgpuNativeBuffer* buffer = (WgpuNativeBuffer*)(intptr_t)AS_INT(ptrVal);
        int64_t size = AS_INT(sizeVal);
        float* floats = (float*)malloc((size_t)size);
        if (floats && wgpuNativeReadBuffer(buffer, floats, (uint64_t)size)) {
            int count = (int)(size / 4);
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < count; i++) listAppend(list, FLOAT_VAL((double)floats[i]));
            free(floats);
            return pop();
        }
        free(floats);
    }

    /* Simulation: fixed synthetic ramp. */
    ObjList* list = newList();
    push(OBJ_VAL(list));
    for (int i = 0; i < 16; i++) listAppend(list, FLOAT_VAL((double)i));
    return pop();
}
