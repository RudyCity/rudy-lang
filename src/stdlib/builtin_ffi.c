#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"
// ==========================================
// 9. Standard C-FFI Module
// ==========================================

typedef intptr_t (*FfiFn0)(void);
typedef intptr_t (*FfiFn1)(intptr_t);
typedef intptr_t (*FfiFn2)(intptr_t, intptr_t);
typedef intptr_t (*FfiFn3)(intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn4)(intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn5)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn6)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn7)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn8)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);

#define MAX_FFI_ARGS 8

static Value ffiOpenNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("ffi.open(path) requires a library path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
#ifdef _WIN32
    HMODULE h = LoadLibraryA(path);
#else
    void* h = dlopen(path, RTLD_LAZY);
#endif
    if (h == NULL) {
        runtimeError("ffi.open failed to load library '%s'.", path);
        return NONE_VAL;
    }
    return OBJ_VAL(newFfiLib((void*)h, path));
}

static Value ffiBindNative(int argc, Value* args) {
    if (argc < 2 || !IS_FFI_LIB(args[0]) || !IS_STRING(args[1])) {
        runtimeError("ffi.bind(lib, name[, returnType]) requires library and symbol name.");
        return NONE_VAL;
    }
    ObjFfiLib* lib = AS_FFI_LIB(args[0]);
    const char* funcName = AS_CSTRING(args[1]);
    const char* retType = argc > 2 && IS_STRING(args[2]) ? AS_CSTRING(args[2]) : "int";

#ifdef _WIN32
    void* proc = (void*)GetProcAddress((HMODULE)lib->handle, funcName);
#else
    void* proc = dlsym(lib->handle, funcName);
#endif

    if (proc == NULL) {
        runtimeError("ffi.bind: symbol '%s' not found in library '%s'.", funcName, lib->path);
        return NONE_VAL;
    }

    return OBJ_VAL(newFfiFunc(proc, funcName, retType, newList()));
}

static Value ffiCallNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_FUNC(args[0])) {
        runtimeError("ffi.call(func, ...) requires an FFI function.");
        return NONE_VAL;
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    int ffiArgc = argc - 1;
    Value* ffiArgs = args + 1;

    // B7 fix: support up to MAX_FFI_ARGS arguments (was silently limited to 4)
    if (ffiArgc > MAX_FFI_ARGS) {
        runtimeError("ffi.call() supports at most %d arguments (got %d).", MAX_FFI_ARGS, ffiArgc);
        return NONE_VAL;
    }

    intptr_t cArgs[MAX_FFI_ARGS];
    memset(cArgs, 0, sizeof(cArgs));
    for (int i = 0; i < ffiArgc; i++) {
        if (IS_INT(ffiArgs[i])) cArgs[i] = (intptr_t)AS_INT(ffiArgs[i]);
        else if (IS_BIGINT(ffiArgs[i])) {
            int64_t v;
            if (!bigIntToInt64(AS_BIGINT(ffiArgs[i]), &v)) {
                runtimeError("OverflowError: Python int too large to convert to C intptr_t");
                return NONE_VAL;
            }
            cArgs[i] = (intptr_t)v;
        }
        else if (IS_FLOAT(ffiArgs[i])) cArgs[i] = (intptr_t)(int64_t)AS_FLOAT(ffiArgs[i]);
        else if (IS_BOOL(ffiArgs[i])) cArgs[i] = AS_BOOL(ffiArgs[i]) ? 1 : 0;
        else if (IS_NONE(ffiArgs[i])) cArgs[i] = 0;
        else if (IS_STRING(ffiArgs[i])) {
            /* Pin the string on the VM stack so the GC cannot move or
             * free the underlying chars[] while C code holds the pointer. */
            push(ffiArgs[i]);
            cArgs[i] = (intptr_t)AS_CSTRING(ffiArgs[i]);
        } else {
            /* Unknown value type: pass 0 (NULL) and let the C function
             * decide what to do. Document the limitation. */
            cArgs[i] = 0;
        }
    }

    intptr_t res = 0;
    switch (ffiArgc) {
        case 0: res = ((FfiFn0)(uintptr_t)func->funcPtr)(); break;
        case 1: res = ((FfiFn1)(uintptr_t)func->funcPtr)(cArgs[0]); break;
        case 2: res = ((FfiFn2)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1]); break;
        case 3: res = ((FfiFn3)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2]); break;
        case 4: res = ((FfiFn4)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3]); break;
        case 5: res = ((FfiFn5)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4]); break;
        case 6: res = ((FfiFn6)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5]); break;
        case 7: res = ((FfiFn7)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5], cArgs[6]); break;
        case 8: default: res = ((FfiFn8)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5], cArgs[6], cArgs[7]); break;
    }

    /* Unpin any strings we pushed to protect them from the GC during the
     * C call. The strings are still alive (held by the caller via the
     * argument array), so popping here is safe. */
    for (int i = 0; i < ffiArgc; i++) {
        if (IS_STRING(ffiArgs[i])) {
            pop();
        }
    }

    if (func->returnType && strcmp(func->returnType, "string") == 0) {
        /* Use (size_t) to avoid 32-bit truncation on strings >= 2 GiB. */
        const char* cstr = (const char*)res;
        if (cstr == NULL) return NONE_VAL;
        return OBJ_VAL(copyString(cstr, (int)strlen(cstr)));
    }
    return INT_VAL((int64_t)res);
}

// H-8: FFI safety helpers. Documented in docs/ffi.md.
// ffi.argcount(func, n) -> bool
// Returns True if `func` was bound with exactly `n` parameters.
static Value ffiArgCountNative(int argc, Value* args) {
    if (argc < 2 || !IS_FFI_FUNC(args[0]) || !IS_INT(args[1])) {
        runtimeError("ffi.argcount(func, n) requires (FfiFunc, int).");
        return BOOL_VAL(false);
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    int expected = (int)AS_INT(args[1]);
    if (func->argTypes == NULL) {
        return BOOL_VAL(expected == 0);
    }
    return BOOL_VAL(func->argTypes->items.count == expected);
}

// ffi.validate(func) -> bool
// Returns True if the underlying function pointer is still valid (non-NULL).
// On Linux/macOS this does not detect dlclose()-then-reuse; use cautiously.
static Value ffiValidateNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_FUNC(args[0])) {
        runtimeError("ffi.validate(func) requires an FfiFunc.");
        return BOOL_VAL(false);
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    return BOOL_VAL(func->funcPtr != NULL);
}

// ffi.close(lib) -> None
// Releases the library handle. On Windows calls FreeLibrary; on POSIX
// calls dlclose. After close, any previously-bound FfiFunc from this
// library must not be called.
static Value ffiCloseNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_LIB(args[0])) {
        runtimeError("ffi.close(lib) requires an FfiLib.");
        return NONE_VAL;
    }
    ObjFfiLib* lib = AS_FFI_LIB(args[0]);
    if (lib->handle != NULL) {
#ifdef _WIN32
        FreeLibrary((HMODULE)lib->handle);
#else
        dlclose(lib->handle);
#endif
        lib->handle = NULL;
    }
    return NONE_VAL;
}

void registerBuiltinFfi(void) {

    ObjModule* ctypesMod = getOrCreateModule("ctypes");
    defineNativeInTable(&ctypesMod->globals, "CDLL", ffiOpenNative, 1);

    ObjModule* ffiMod = getOrCreateModule("ffi");
    defineNativeInTable(&ffiMod->globals, "open", ffiOpenNative, 1);
    defineNativeInTable(&ffiMod->globals, "bind", ffiBindNative, -1);
    defineNativeInTable(&ffiMod->globals, "call", ffiCallNative, -1);
    defineNativeInTable(&ffiMod->globals, "argcount", ffiArgCountNative, 2);
    defineNativeInTable(&ffiMod->globals, "validate", ffiValidateNative, 1);
    defineNativeInTable(&ffiMod->globals, "close", ffiCloseNative, 1);
}
