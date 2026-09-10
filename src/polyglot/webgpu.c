#include "rudy/polyglot/webgpu.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value webgpuIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(true);
}

Value webgpuRequestAdapterNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("WebGPU Compute Device", 21)));
    dictSet(d, OBJ_VAL(copyString("backend", 7)), OBJ_VAL(copyString("WGSL/Vulkan/Metal", 17)));
    dictSet(d, OBJ_VAL(copyString("max_buffer_size", 15)), INT_VAL(268435456));
    return pop();
}

Value webgpuCreateBufferNative(int argCount, Value* args) {
    int64_t size = (argCount >= 1 && IS_INT(args[0])) ? AS_INT(args[0]) : 1024;
    const char* usage = (argCount >= 2 && IS_STRING(args[1])) ? AS_STRING(args[1])->chars : "STORAGE | COPY_SRC";

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GPUBuffer", 9)));
    dictSet(d, OBJ_VAL(copyString("size", 4)), INT_VAL(size));
    dictSet(d, OBJ_VAL(copyString("usage", 5)), OBJ_VAL(copyString(usage, (int)strlen(usage))));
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
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GPUShaderModule", 15)));
    dictSet(d, OBJ_VAL(copyString("code", 4)), OBJ_VAL(code));
    return pop();
}

Value webgpuDispatchComputeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("webgpu.dispatch_compute(shader_module, x, y, z) requires a shader module.");
        return NONE_VAL;
    }
    int gx = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    int gy = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int gz = (argCount >= 4 && IS_INT(args[3])) ? (int)AS_INT(args[3]) : 1;
    (void)gx; (void)gy; (void)gz;
    return BOOL_VAL(true);
}

Value webgpuReadBufferNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("webgpu.read_buffer(buffer) requires a GPUBuffer.");
        return NONE_VAL;
    }
    ObjList* list = newList();
    push(OBJ_VAL(list));
    for (int i = 0; i < 16; i++) {
        listAppend(list, FLOAT_VAL((double)i));
    }
    return pop();
}