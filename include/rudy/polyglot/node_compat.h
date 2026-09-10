#ifndef RUDY_NODE_COMPAT_H
#define RUDY_NODE_COMPAT_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// Node.js compatibility layer lifecycle
void initNodeCompat(void);
void freeNodeCompat(void);

// CommonJS module resolution & require() implementation
Value nodeRequire(const char* moduleName);
bool nodeIsBuiltinModule(const char* moduleName);
Value nodeGetGlobal(const char* name);
void nodeRegisterBuiltin(const char* name, Value (*factory)(void));

// Built-in module factory functions
Value nodeCreateProcessModule(void);
Value nodeCreateConsoleModule(void);
Value nodeCreateBufferModule(void);
Value nodeCreateFsModule(void);
Value nodeCreatePathModule(void);
Value nodeCreateOsModule(void);
Value nodeCreateUtilModule(void);
Value nodeCreateEventsModule(void);
Value nodeCreateHttpModule(void);
Value nodeCreateStreamModule(void);
Value nodeCreateNetModule(void);
Value nodeCreateDnsModule(void);
Value nodeCreateCryptoModule(void);
Value nodeCreateUrlModule(void);
Value nodeCreateQueryStringModule(void);
Value nodeCreateAssertModule(void);

// CLI Script & Module execution
int nodeRunScript(const char* filePath, int argc, const char* argv[]);
int nodeEvalCode(const char* code);

#ifdef __cplusplus
}
#endif

#endif // RUDY_NODE_COMPAT_H