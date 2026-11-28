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





Value mobileCameraCaptureNative(int argCount, Value* args) {
    /* No camera backend (Android/iOS capture, Media Foundation, V4L2) is
     * compiled in. Returning a zero tensor used to look like a real photo, so
     * report the missing capability instead. */
    (void)argCount; (void)args;
    runtimeError("mobile.camera_capture() is not available: this build has no camera backend.");
    return NONE_VAL;
}
/* ---------------------------------------------------------------------------
 * Desktop telemetry: report the real host values instead of constants.
 * battery_level() returns -1 when the platform cannot report it, and
 * screen_size() returns zeros when the display metrics are unknown.
 * ------------------------------------------------------------------------- */
#if defined(_WIN32)
#include <windows.h>
#endif

Value mobileGetBatteryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(_WIN32)
    SYSTEM_POWER_STATUS status;
    if (GetSystemPowerStatus(&status) && status.BatteryLifePercent != 255) {
        return FLOAT_VAL((double)status.BatteryLifePercent);
    }
    return FLOAT_VAL(-1.0);
#elif defined(__linux__)
    FILE* f = fopen("/sys/class/power_supply/BAT0/capacity", "r");
    if (f) {
        int pct = -1;
        if (fscanf(f, "%d", &pct) == 1) {
            fclose(f);
            return FLOAT_VAL((double)pct);
        }
        fclose(f);
    }
    return FLOAT_VAL(-1.0);
#else
    return FLOAT_VAL(-1.0);
#endif
}

Value mobileScreenSizeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    int width = 0, height = 0;
    double density = 0.0;
#if defined(_WIN32)
    width = GetSystemMetrics(SM_CXSCREEN);
    height = GetSystemMetrics(SM_CYSCREEN);
    typedef UINT (WINAPI *GetDpiForSystemFn)(void);
    HMODULE user32 = GetModuleHandleA("user32.dll");
    if (user32) {
        void* proc = (void*)GetProcAddress(user32, "GetDpiForSystem");
        GetDpiForSystemFn getDpi = NULL;
        if (proc) memcpy(&getDpi, &proc, sizeof(getDpi));
        if (getDpi) {
            UINT dpi = getDpi();
            if (dpi > 0) density = (double)dpi / 96.0;
        }
    }
#elif defined(__linux__)
    width = 0; height = 0; density = 0.0;
#endif
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("width", 5)), INT_VAL(width));
    dictSet(d, OBJ_VAL(copyString("height", 6)), INT_VAL(height));
    dictSet(d, OBJ_VAL(copyString("density", 7)), FLOAT_VAL(density));
    return pop();
}
