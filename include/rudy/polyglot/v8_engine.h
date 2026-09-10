#ifndef RUDY_V8_ENGINE_H
#define RUDY_V8_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct V8Engine V8Engine;

// Lifecycle management
V8Engine* v8EngineNew(void);
void v8EngineFree(V8Engine* engine);
V8Engine* v8GetDefaultEngine(void);
void v8EngineReset(void);

// Direct JavaScript evaluation & syntax checking
Value v8Eval(V8Engine* engine, const char* source, const char* filename);
bool v8ValidateSyntax(V8Engine* engine, const char* source);
const char* v8GetLastError(V8Engine* engine);
const char* v8GetVersion(void);

// File-based execution (CLI subcommands)
int v8RunFile(V8Engine* engine, const char* filePath);
int v8RunSource(V8Engine* engine, const char* source);
int v8RunFileAndExit(V8Engine* engine, const char* filePath);
int v8RunInspect(V8Engine* engine, const char* filePath);
int v8RunEval(V8Engine* engine, const char* code);

// Function invocation & value conversions
Value v8CallFunction(V8Engine* engine, const char* name, int argc, Value* args);
Value v8CallValue(V8Engine* engine, Value func, int argc, Value* args);
void v8RegisterGlobal(V8Engine* engine, const char* name, Value value);
Value v8RequireModule(V8Engine* engine, const char* module_path);

// Snapshot serialization (not yet implemented)
int v8SaveSnapshot(V8Engine* engine, const char* path);
V8Engine* v8EngineNewWithSnapshot(V8Engine* engine, const char* snapshot_path);

#ifdef __cplusplus
}
#endif

#endif // RUDY_V8_ENGINE_H
