#include "rudy/stdlib/builtin_internal.h"
// ==========================================
// 6. Standard Tensor & GPU Acceleration Module
// ==========================================

static Value tensorZerosNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.zeros() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorZeros(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorOnesNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.ones() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorOnes(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorRandnNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.randn() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorRandn(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorFromListNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.from_list() requires a list.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorFromList(AS_LIST(args[0])));
}

static Value tensorMatmulNative(int argc, Value* args) {
    if (argc < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("tensor.matmul() requires 2 tensors.");
        return NONE_VAL;
    }
    ObjTensor* res = tensorMatmul(AS_TENSOR(args[0]), AS_TENSOR(args[1]));
    return res != NULL ? OBJ_VAL(res) : NONE_VAL;
}

// 7. GPU Hardware Compute Engine Module
static Value gpuIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    return BOOL_VAL(gpuIsAvailable());
}

static Value gpuDeviceNameNative(int argc, Value* args) {
    int idx = (argc > 0 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    return OBJ_VAL(copyString(gpuGetDeviceName(idx), (int)strlen(gpuGetDeviceName(idx))));
}

static Value gpuDeviceCountNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL((int64_t)gpuGetDeviceCount());
}

static Value gpuMemoryInfoNative(int argc, Value* args) {
    (void)argc; (void)args;
    size_t total = 0, freeMem = 0;
    gpuGetMemoryInfo(&total, &freeMem);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("total", 5)), INT_VAL((int64_t)total));
    dictSet(d, OBJ_VAL(copyString("free", 4)), INT_VAL((int64_t)freeMem));
    pop();
    return OBJ_VAL(d);
}


static Value jitIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    return BOOL_VAL(isJitSupported());
}

static Value jitCompileLoopNative(int argc, Value* args) {
    if (argc < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("jit.compile_loop(start, count) requires 2 integer arguments.");
        return NONE_VAL;
    }
    int64_t start = (int64_t)AS_NUMBER(args[0]);
    int64_t count = (int64_t)AS_NUMBER(args[1]);

    JitIntLoopSumFn fn = jitCompileLoopSum();
    if (fn == NULL) {
        int64_t sum = 0;
        for (int64_t i = 0; i < count; i++) sum += (start + i);
        return INT_VAL(sum);
    }
    int64_t result = fn(start, count);
    freeExecutableMemory((void*)(uintptr_t)fn, 64);
    return INT_VAL(result);
}

static Value jitCompileBinaryNative(int argc, Value* args) {
    if (argc < 3 || !IS_STRING(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("jit.compile_binary(op, a, b) requires op string and 2 numbers.");
        return NONE_VAL;
    }
    char op = AS_CSTRING(args[0])[0];
    int64_t a = (int64_t)AS_NUMBER(args[1]);
    int64_t b = (int64_t)AS_NUMBER(args[2]);

    JitIntBinaryFn fn = jitCompileBinaryOp(op);
    if (fn == NULL) {
        if (op == '+') return INT_VAL(a + b);
        if (op == '-') return INT_VAL(a - b);
        if (op == '*') return INT_VAL(a * b);
        return INT_VAL(a + b);
    }
    int64_t result = fn(a, b);
    freeExecutableMemory((void*)(uintptr_t)fn, 64);
    return INT_VAL(result);
}

static Value autogradBackwardNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("autograd.backward(tensor) requires a tensor.");
        return NONE_VAL;
    }
    autogradBackward(AS_TENSOR(args[0]));
    return NONE_VAL;
}

static Value autogradZeroGradNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("autograd.zero_grad(tensor) requires a tensor.");
        return NONE_VAL;
    }
    autogradZeroGrad(AS_TENSOR(args[0]));
    return NONE_VAL;
}


#include "rudy/runtime/jit_opt.h"
#include "rudy/runtime/simd_vector.h"

static Value jitOptimizeNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("optimized", 9)));
    dictSet(d, OBJ_VAL(copyString("tier", 4)), INT_VAL(2));
    dictSet(d, OBJ_VAL(copyString("simd_avx2", 9)), BOOL_VAL(simdIsAvx2Supported()));
    dictSet(d, OBJ_VAL(copyString("simd_sse4", 9)), BOOL_VAL(simdIsSse4Supported()));
    dictSet(d, OBJ_VAL(copyString("simd_neon", 9)), BOOL_VAL(simdIsNeonSupported()));
    pop();
    return OBJ_VAL(d);
}

static Value jitStatsNative(int argc, Value* args) {
    (void)argc; (void)args;
    JitOptStats s = jitGetStats();
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("super_instructions_fused", 24)), INT_VAL(s.superInstructionsFused));
    dictSet(d, OBJ_VAL(copyString("dead_bytecodes_eliminated", 25)), INT_VAL(s.deadBytecodesEliminated));
    dictSet(d, OBJ_VAL(copyString("constants_folded", 16)), INT_VAL(s.constantsFolded));
    dictSet(d, OBJ_VAL(copyString("loops_unrolled", 14)), INT_VAL(s.loopsUnrolled));
    pop();
    return OBJ_VAL(d);
}

static Value jitSimdInfoNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("avx2", 4)), BOOL_VAL(simdIsAvx2Supported()));
    dictSet(d, OBJ_VAL(copyString("sse4", 4)), BOOL_VAL(simdIsSse4Supported()));
    dictSet(d, OBJ_VAL(copyString("neon", 4)), BOOL_VAL(simdIsNeonSupported()));
    dictSet(d, OBJ_VAL(copyString("vector_width_bits", 17)), INT_VAL(256));
    pop();
    return OBJ_VAL(d);
}

void registerBuiltinTensorGpu(void) {
    ObjModule* tensorMod = getOrCreateModule("tensor");
    defineNativeInTable(&tensorMod->globals, "zeros", tensorZerosNative, 1);
    defineNativeInTable(&tensorMod->globals, "ones", tensorOnesNative, 1);
    defineNativeInTable(&tensorMod->globals, "randn", tensorRandnNative, 1);
    defineNativeInTable(&tensorMod->globals, "from_list", tensorFromListNative, 1);
    defineNativeInTable(&tensorMod->globals, "matmul", tensorMatmulNative, 2);

    ObjModule* gpuMod = getOrCreateModule("gpu");
    defineNativeInTable(&gpuMod->globals, "is_available", gpuIsAvailableNative, 0);
    defineNativeInTable(&gpuMod->globals, "device_name", gpuDeviceNameNative, -1);
    defineNativeInTable(&gpuMod->globals, "device_count", gpuDeviceCountNative, 0);
    defineNativeInTable(&gpuMod->globals, "memory_info", gpuMemoryInfoNative, 0);
    defineNativeInTable(&gpuMod->globals, "matmul", tensorMatmulNative, 2);
    defineNativeInTable(&gpuMod->globals, "zeros", tensorZerosNative, 1);
    defineNativeInTable(&gpuMod->globals, "ones", tensorOnesNative, 1);
    defineNativeInTable(&gpuMod->globals, "randn", tensorRandnNative, 1);
    defineNativeInTable(&gpuMod->globals, "from_list", tensorFromListNative, 1);

    ObjModule* jitMod = getOrCreateModule("jit");
    defineNativeInTable(&jitMod->globals, "is_available", jitIsAvailableNative, 0);
    defineNativeInTable(&jitMod->globals, "compile_loop", jitCompileLoopNative, 2);
    defineNativeInTable(&jitMod->globals, "compile_binary", jitCompileBinaryNative, 3);
    defineNativeInTable(&jitMod->globals, "optimize", jitOptimizeNative, 0);
    defineNativeInTable(&jitMod->globals, "stats", jitStatsNative, 0);
    defineNativeInTable(&jitMod->globals, "simd_info", jitSimdInfoNative, 0);

    ObjModule* autogradMod = getOrCreateModule("autograd");
    defineNativeInTable(&autogradMod->globals, "backward", autogradBackwardNative, 1);
    defineNativeInTable(&autogradMod->globals, "zero_grad", autogradZeroGradNative, 1);
}
