#ifndef RUDY_LISP_BRIDGE_H
#define RUDY_LISP_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Lisp / Scheme Symbolic S-Expression Engine for RudyLang
Value lispIsAvailableNative(int argCount, Value* args);
Value lispVersionNative(int argCount, Value* args);
Value lispEvalNative(int argCount, Value* args);
Value lispParseNative(int argCount, Value* args);
Value lispToSExprNative(int argCount, Value* args);
Value lispDefineNative(int argCount, Value* args);

#endif // RUDY_LISP_BRIDGE_H
