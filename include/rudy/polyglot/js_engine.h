#ifndef RUDY_JS_ENGINE_H
#define RUDY_JS_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Initialize and tear down the embedded JS/JSX engine
void initJsEngine(void);
void freeJsEngine(void);

// JS and React JSX Evaluation APIs
bool isJsEngineAvailable(void);
Value jsEvalCode(const char* jsSource);
Value jsEvalJsx(const char* jsxSource);
Value jsRenderToString(Value vnodeVal);
Value jsSsr(const char* jsxSource);
Value jsCallFunction(const char* funcName, int argc, Value* args);
Value jsRequireModule(const char* moduleName);

// CLI file runner for .js, .jsx, .ts files
int runJsFile(const char* filePath);

#endif // RUDY_JS_ENGINE_H
