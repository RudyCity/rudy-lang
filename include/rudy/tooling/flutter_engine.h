#ifndef RUDY_FLUTTER_ENGINE_H
#define RUDY_FLUTTER_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Standard Flutter Engine C Embedder Types & Structs (C-Embedder ABI)
// =============================================================================

#define FLUTTER_ENGINE_VERSION 1

typedef enum {
    kFlutterResultSuccess = 0,
    kFlutterResultInvalidLibraryVersion = 1,
    kFlutterResultInvalidArguments = 2,
    kFlutterResultInternalError = 3
} FlutterResult;

typedef enum {
    kFlutterRendererTypeOpenGL = 0,
    kFlutterRendererTypeSoftware = 1,
    kFlutterRendererTypeMetal = 2,
    kFlutterRendererTypeVulkan = 3
} FlutterRendererType;

typedef struct {
    size_t struct_size;
    const char* channel;
    const uint8_t* message;
    size_t message_size;
    const void* response_handle;
} FlutterPlatformMessage;

typedef struct {
    size_t struct_size;
    FlutterRendererType type;
    union {
        struct {
            size_t struct_size;
            bool (*make_current)(void* user_data);
            bool (*clear_current)(void* user_data);
            bool (*present)(void* user_data);
            uint32_t (*fbo_callback)(void* user_data);
        } open_gl;
        struct {
            size_t struct_size;
            bool (*software_present_backing_store)(void* user_data, const void* allocation, size_t row_bytes, size_t height);
        } software;
    };
} FlutterRendererConfig;

typedef struct {
    size_t struct_size;
    const char* assets_path;
    const char* main_path;
    const char* packages_path;
    const char* icu_data_path;
    int command_line_argc;
    const char* const* command_line_argv;
    const char* platform_message_channel;
} FlutterProjectArgs;

// Opaque FlutterEngine handle
typedef void* FlutterEngineHandle;

// Function pointer definitions for dynamic loading of flutter_engine.dll / libflutter_engine.so
typedef FlutterResult (*FlutterEngineRunFn)(size_t version, const FlutterRendererConfig* config, const FlutterProjectArgs* args, void* user_data, FlutterEngineHandle* engine_out);
typedef FlutterResult (*FlutterEngineShutdownFn)(FlutterEngineHandle engine);
typedef FlutterResult (*FlutterEngineSendPlatformMessageFn)(FlutterEngineHandle engine, const FlutterPlatformMessage* message);

// =============================================================================
// Rudy Flutter & Dart Engine Bridge Lifecycle & Execution API
// =============================================================================

void initFlutterBridge(void);
void freeFlutterBridge(void);

bool isFlutterAvailable(void);
bool isFlutterEmbedderLoaded(void);
const char* getFlutterVersion(void);
const char* getDartVersion(void);

int runDartFile(const char* filePath);
int runFlutterProject(const char* projectDir);
bool flutterSendPlatformMessage(const char* channel, const uint8_t* message, size_t messageSize);

#ifdef __cplusplus
}
#endif

#endif // RUDY_FLUTTER_ENGINE_H
