#ifndef RUDY_BUILTIN_H
#define RUDY_BUILTIN_H

#include "rudy/common.h"
#include "rudy/value.h"
#include "rudy/object.h"

void registerBuiltins(void);
bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult);

#endif // RUDY_BUILTIN_H
