#ifndef RUDY_CSHARP_BRIDGE_H
#define RUDY_CSHARP_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// C# / .NET CoreCLR Runtime Bridge for RudyLang
Value csharpIsAvailableNative(int argCount, Value* args);
Value csharpVersionNative(int argCount, Value* args);
Value csharpCompileNative(int argCount, Value* args);
Value csharpEvalNative(int argCount, Value* args);
Value csharpLoadAssemblyNative(int argCount, Value* args);
Value csharpCallNative(int argCount, Value* args);

#endif // RUDY_CSHARP_BRIDGE_H
