#include "rudy/tooling/mobile.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Value mobilePlatformNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(__ANDROID__)
    return OBJ_VAL(copyString("android", 7));
#elif defined(__APPLE__) && defined(TARGET_OS_IPHONE)
    return OBJ_VAL(copyString("ios", 3));
#elif defined(_WIN32) || defined(_WIN64)
    return OBJ_VAL(copyString("windows", 7));
#elif defined(__APPLE__)
    return OBJ_VAL(copyString("macos", 5));
#elif defined(__linux__)
    return OBJ_VAL(copyString("linux", 5));
#else
    return OBJ_VAL(copyString("unknown", 7));
#endif
}

Value mobileIsMobileNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(__ANDROID__) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE))
    return BOOL_VAL(true);
#else
    return BOOL_VAL(false);
#endif
}

Value mobileShowToastNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("mobile.show_toast(message) requires a string message.");
        return NONE_VAL;
    }
    const char* msg = objStringChars(AS_STRING(args[0]));
    printf("[Mobile Toast]: %s\n", msg);
    return BOOL_VAL(true);
}

Value mobileVibrateNative(int argCount, Value* args) {
    int durationMs = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : 100;
    (void)durationMs;
    return BOOL_VAL(true);
}

Value mobileGetBatteryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return FLOAT_VAL(100.0);
}

Value mobileScreenSizeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("width", 5)), INT_VAL(1080));
    dictSet(d, OBJ_VAL(copyString("height", 6)), INT_VAL(2400));
    dictSet(d, OBJ_VAL(copyString("density", 7)), FLOAT_VAL(3.0));
    return pop();
}

Value mobileCameraCaptureNative(int argCount, Value* args) {
    int w = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 224;
    int h = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 224;
    int64_t shape[] = {3, h, w};
    ObjTensor* tensor = tensorZeros(3, shape);
    return OBJ_VAL(tensor);
}