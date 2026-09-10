#ifndef RUDY_HASKELL_BRIDGE_H
#define RUDY_HASKELL_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Haskell Pure Functional & Lazy Evaluation Engine for RudyLang
Value haskellIsAvailableNative(int argCount, Value* args);
Value haskellVersionNative(int argCount, Value* args);
Value haskellEvalNative(int argCount, Value* args);
Value haskellLazyNative(int argCount, Value* args);
Value haskellCurryNative(int argCount, Value* args);

#endif // RUDY_HASKELL_BRIDGE_H
