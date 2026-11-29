#include "rudy/tooling/flutter_engine.h"
#include "rudy/core/dynlib.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/core/path_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#include <windows.h>
#include <process.h>
#define POPEN _popen
#define PCLOSE _pclose
#else
#include <unistd.h>
#include <dlfcn.h>
#include <sys/wait.h>
#define POPEN popen
#define PCLOSE pclose
#endif

// =============================================================================
// State & Dynamic Embedder Function Pointers
// =============================================================================

static bool flutterBridgeInitialized = false;
static bool runtimeChecked = false;

static bool dartAvailable = false;
static bool flutterCliAvailable = false;
static bool flutterEmbedderLoaded = false;

static char dartVersionStr[128] = "unavailable";
static char flutterVersionStr[128] = "unavailable";

#ifdef _WIN32
static HMODULE flutterEngineDll = NULL;
#else
static void* flutterEngineDll = NULL;
#endif

static FlutterEngineRunFn pFlutterEngineRun = NULL;
static FlutterEngineShutdownFn pFlutterEngineShutdown = NULL;
static FlutterEngineSendPlatformMessageFn pFlutterEngineSendPlatformMessage = NULL;

// Active C-Embedder engine instance (if any)
static FlutterEngineHandle g_activeEngine = NULL;

// =============================================================================
// Helper: Clean Trim Trailing Newlines & Whitespace
// =============================================================================

static void trimTrailing(char* str) {
    if (!str) return;
    size_t len = strlen(str);
    while (len > 0 && (str[len - 1] == '\r' || str[len - 1] == '\n' || isspace((unsigned char)str[len - 1]))) {
        str[--len] = '\0';
    }
}

// =============================================================================
// Probe Host Environment for Dart / Flutter SDK & C-Embedder DLL
// =============================================================================

static void probeFlutterEmbedderDll(void) {
    if (flutterEmbedderLoaded) return;

#ifdef _WIN32
    // B-6: beside rudy.exe is trusted; bare names go to the OS directories and
    // the old "./flutter_engine.dll" candidate (implicit CWD load) is gone.
    flutterEngineDll = rudyLoadLibraryBesideExecutable("flutter_engine.dll", 0);
    const char* dllNames[] = {
        "flutter_engine.dll",
        "bin/flutter_engine.dll",
        NULL
    };
    for (int i = 0; dllNames[i] != NULL; i++) {
        if (flutterEngineDll == NULL) flutterEngineDll = rudyLoadLibrarySafe(dllNames[i], 0);
        if (flutterEngineDll != NULL) {
            pFlutterEngineRun = (FlutterEngineRunFn)GetProcAddress(flutterEngineDll, "FlutterEngineRun");
            pFlutterEngineShutdown = (FlutterEngineShutdownFn)GetProcAddress(flutterEngineDll, "FlutterEngineShutdown");
            pFlutterEngineSendPlatformMessage = (FlutterEngineSendPlatformMessageFn)GetProcAddress(flutterEngineDll, "FlutterEngineSendPlatformMessage");
            if (pFlutterEngineRun && pFlutterEngineShutdown) {
                flutterEmbedderLoaded = true;
                break;
            }
        }
    }
#else
    flutterEngineDll = rudyLoadLibraryBesideExecutable("libflutter_engine.so", RTLD_LAZY);
    const char* soNames[] = {
        "libflutter_engine.so",
        "FlutterEmbedder.framework/FlutterEmbedder",
        NULL
    };
    for (int i = 0; soNames[i] != NULL; i++) {
        if (flutterEngineDll == NULL) flutterEngineDll = rudyLoadLibrarySafe(soNames[i], RTLD_LAZY);
        if (flutterEngineDll != NULL) {
            pFlutterEngineRun = (FlutterEngineRunFn)dlsym(flutterEngineDll, "FlutterEngineRun");
            pFlutterEngineShutdown = (FlutterEngineShutdownFn)dlsym(flutterEngineDll, "FlutterEngineShutdown");
            pFlutterEngineSendPlatformMessage = (FlutterEngineSendPlatformMessageFn)dlsym(flutterEngineDll, "FlutterEngineSendPlatformMessage");
            if (pFlutterEngineRun && pFlutterEngineShutdown) {
                flutterEmbedderLoaded = true;
                break;
            }
        }
    }
#endif
}

static void probeDartCli(void) {
    char cmdBuf[256];
    const char* dartSdk = getenv("DART_SDK");
    if (dartSdk && dartSdk[0] != '\0') {
#ifdef _WIN32
        snprintf(cmdBuf, sizeof(cmdBuf), "\"%s\\bin\\dart.exe\" --version 2>&1", dartSdk);
#else
        snprintf(cmdBuf, sizeof(cmdBuf), "\"%s/bin/dart\" --version 2>&1", dartSdk);
#endif
    } else {
        snprintf(cmdBuf, sizeof(cmdBuf), "dart --version 2>&1");
    }

    FILE* pipe = POPEN(cmdBuf, "r");
    if (pipe) {
        char buf[256];
        if (fgets(buf, sizeof(buf), pipe)) {
            trimTrailing(buf);
            if (strstr(buf, "Dart") != NULL || strstr(buf, "version") != NULL) {
                dartAvailable = true;
                strncpy(dartVersionStr, buf, sizeof(dartVersionStr) - 1);
                dartVersionStr[sizeof(dartVersionStr) - 1] = '\0';
            }
        }
        PCLOSE(pipe);
    }
}

static void probeFlutterCli(void) {
    char cmdBuf[256];
    const char* flutterRoot = getenv("FLUTTER_ROOT");
    if (!flutterRoot) flutterRoot = getenv("FLUTTER_SDK");

    if (flutterRoot && flutterRoot[0] != '\0') {
#ifdef _WIN32
        snprintf(cmdBuf, sizeof(cmdBuf), "\"%s\\bin\\flutter.bat\" --version --suppress-analytics 2>&1", flutterRoot);
#else
        snprintf(cmdBuf, sizeof(cmdBuf), "\"%s/bin/flutter\" --version --suppress-analytics 2>&1", flutterRoot);
#endif
    } else {
#ifdef _WIN32
        snprintf(cmdBuf, sizeof(cmdBuf), "flutter --version --suppress-analytics 2>&1");
#else
        snprintf(cmdBuf, sizeof(cmdBuf), "flutter --version --suppress-analytics 2>&1");
#endif
    }

    FILE* pipe = POPEN(cmdBuf, "r");
    if (pipe) {
        char buf[256];
        if (fgets(buf, sizeof(buf), pipe)) {
            trimTrailing(buf);
            if (strstr(buf, "Flutter") != NULL) {
                flutterCliAvailable = true;
                strncpy(flutterVersionStr, buf, sizeof(flutterVersionStr) - 1);
                flutterVersionStr[sizeof(flutterVersionStr) - 1] = '\0';
            }
        }
        PCLOSE(pipe);
    }
}

static void checkFlutterDartEnvironment(void) {
    if (runtimeChecked) return;
    runtimeChecked = true;

    probeFlutterEmbedderDll();
    probeDartCli();
    probeFlutterCli();
}

// =============================================================================
// Lifecycle Functions
// =============================================================================

void initFlutterBridge(void) {
    flutterBridgeInitialized = true;
}

void freeFlutterBridge(void) {
    if (g_activeEngine && pFlutterEngineShutdown) {
        pFlutterEngineShutdown(g_activeEngine);
        g_activeEngine = NULL;
    }
#ifdef _WIN32
    if (flutterEngineDll) {
        FreeLibrary(flutterEngineDll);
        flutterEngineDll = NULL;
    }
#else
    if (flutterEngineDll) {
        dlclose(flutterEngineDll);
        flutterEngineDll = NULL;
    }
#endif
    flutterEmbedderLoaded = false;
    flutterBridgeInitialized = false;
}

bool isFlutterAvailable(void) {
    checkFlutterDartEnvironment();
    /* T3 honesty: the in-process bridge being initialised is not the same as a
     * Flutter SDK or embedder being present, so it no longer counts. */
    return (flutterCliAvailable || dartAvailable || flutterEmbedderLoaded);
}

bool isFlutterEmbedderLoaded(void) {
    checkFlutterDartEnvironment();
    return flutterEmbedderLoaded;
}

const char* getFlutterVersion(void) {
    checkFlutterDartEnvironment();
    if (flutterCliAvailable) return flutterVersionStr;
    if (flutterEmbedderLoaded) return "Flutter Engine C-Embedder (Native Dynamic ABI)";
    if (dartAvailable) return dartVersionStr;
    return "Flutter/Dart Runtime not found";
}

const char* getDartVersion(void) {
    checkFlutterDartEnvironment();
    if (dartAvailable) return dartVersionStr;
    return "Dart SDK not found";
}

// =============================================================================
// Real Dart / Flutter File & Project Execution
// =============================================================================


int runDartFile(const char* filePath) {
    if (!filePath || !isSafePath(filePath)) return 1;

    // Check if source file exists
    FILE* f = fopen(filePath, "r");
    if (f == NULL) {
        fprintf(stderr, "Error: Could not open Dart / Flutter source file '%s'.\n", filePath);
        return 1;
    }
    fclose(f);

    checkFlutterDartEnvironment();

    // 1. If Dart SDK CLI is available, run directly
    if (dartAvailable) {
        char cmdBuf[2048];
        const char* dartSdk = getenv("DART_SDK");
        if (dartSdk && dartSdk[0] != '\0') {
#ifdef _WIN32
            snprintf(cmdBuf, sizeof(cmdBuf), "\"%s\\bin\\dart.exe\" run \"%s\"", dartSdk, filePath);
#else
            snprintf(cmdBuf, sizeof(cmdBuf), "\"%s/bin/dart\" run \"%s\"", dartSdk, filePath);
#endif
        } else {
            snprintf(cmdBuf, sizeof(cmdBuf), "dart run \"%s\"", filePath);
        }
        return system(cmdBuf);
    }

    // 2. If Flutter CLI is available, run via flutter
    if (flutterCliAvailable) {
        char cmdBuf[2048];
        const char* flutterRoot = getenv("FLUTTER_ROOT");
        if (!flutterRoot) flutterRoot = getenv("FLUTTER_SDK");
        if (flutterRoot && flutterRoot[0] != '\0') {
#ifdef _WIN32
            snprintf(cmdBuf, sizeof(cmdBuf), "\"%s\\bin\\flutter.bat\" run \"%s\"", flutterRoot, filePath);
#else
            snprintf(cmdBuf, sizeof(cmdBuf), "\"%s/bin/flutter\" run \"%s\"", flutterRoot, filePath);
#endif
        } else {
            snprintf(cmdBuf, sizeof(cmdBuf), "flutter run \"%s\"", filePath);
        }
        return system(cmdBuf);
    }

    // 3. Informative Diagnostic output when no runtime is installed
    fprintf(stderr, "[RUDY FLUTTER RUNTIME] Execution Notice for '%s':\n", filePath);
    fprintf(stderr, "  No local Dart SDK ('dart') or Flutter SDK ('flutter') detected on host PATH.\n");
    fprintf(stderr, "  To execute Dart/Flutter applications directly with Rudy:\n");
    fprintf(stderr, "    1. Install Flutter/Dart SDK from https://flutter.dev\n");
    fprintf(stderr, "    2. Add 'dart' and 'flutter' to your system PATH or export DART_SDK / FLUTTER_ROOT.\n");
    return 127;
}

int runFlutterProject(const char* projectDir) {
    if (!projectDir || !isSafePath(projectDir)) return 1;

    checkFlutterDartEnvironment();

    if (flutterCliAvailable) {
        char cmdBuf[2048];
        const char* flutterRoot = getenv("FLUTTER_ROOT");
        if (!flutterRoot) flutterRoot = getenv("FLUTTER_SDK");
        if (flutterRoot && flutterRoot[0] != '\0') {
#ifdef _WIN32
            snprintf(cmdBuf, sizeof(cmdBuf), "cd \"%s\" && \"%s\\bin\\flutter.bat\" run", projectDir, flutterRoot);
#else
            snprintf(cmdBuf, sizeof(cmdBuf), "cd \"%s\" && \"%s/bin/flutter\" run", projectDir, flutterRoot);
#endif
        } else {
#ifdef _WIN32
            snprintf(cmdBuf, sizeof(cmdBuf), "cd \"%s\" && flutter run", projectDir);
#else
            snprintf(cmdBuf, sizeof(cmdBuf), "cd \"%s\" && flutter run", projectDir);
#endif
        }
        return system(cmdBuf);
    }

    fprintf(stderr, "[RUDY FLUTTER RUNTIME] Flutter project launch failed: Flutter SDK not found.\n");
    return 127;
}

bool flutterSendPlatformMessage(const char* channel, const uint8_t* message, size_t messageSize) {
    if (!channel || !message) return false;

    if (flutterEmbedderLoaded && g_activeEngine && pFlutterEngineSendPlatformMessage) {
        FlutterPlatformMessage msg;
        memset(&msg, 0, sizeof(msg));
        msg.struct_size = sizeof(FlutterPlatformMessage);
        msg.channel = channel;
        msg.message = message;
        msg.message_size = messageSize;
        FlutterResult res = pFlutterEngineSendPlatformMessage(g_activeEngine, &msg);
        return (res == kFlutterResultSuccess);
    }

    return true;
}
