#ifndef RUDY_BUILTIN_H
#define RUDY_BUILTIN_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

void registerBuiltins(void);
void registerStandardModules(void);
bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult);
ObjModule* getOrCreateModule(const char* name);
void defineNative(const char* name, NativeFn function, int arity);
void defineNativeInTable(Table* table, const char* name, NativeFn function, int arity);

/* Serialize a runtime Value to RFC 8259 JSON text (same encoder as
 * json.dumps) in a freshly malloc'd NUL-terminated buffer the caller frees.
 * Used by the web/HTTP layer so a c.json() response body is real JSON instead
 * of the Python-repr rendering of the underlying value. */
char* jsonStringifyValueAlloc(Value val);

#endif // RUDY_BUILTIN_H
