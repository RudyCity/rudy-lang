#ifndef RUDY_REACT_HYDRATION_H
#define RUDY_REACT_HYDRATION_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

#ifdef __cplusplus
extern "C" {
#endif

// Register client hydration and React 19 hook functions into the 'react' module
void registerReactHydration(ObjModule* reactMod);

Value reactHydratePageNative(int argCount, Value* args);
Value reactLoadBundleNative(int argCount, Value* args);
Value reactUseStateNative(int argCount, Value* args);
Value reactUseReducerNative(int argCount, Value* args);
Value reactUseEffectNative(int argCount, Value* args);
Value reactUseContextNative(int argCount, Value* args);
Value reactUseRefNative(int argCount, Value* args);
Value reactUseMemoNative(int argCount, Value* args);
Value reactUseCallbackNative(int argCount, Value* args);
Value reactCreateContextNative(int argCount, Value* args);
Value reactMemoNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_REACT_HYDRATION_H
