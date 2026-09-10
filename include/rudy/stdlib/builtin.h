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

#endif // RUDY_BUILTIN_H
