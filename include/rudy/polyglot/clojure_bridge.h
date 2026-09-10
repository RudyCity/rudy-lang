#ifndef RUDY_CLOJURE_BRIDGE_H
#define RUDY_CLOJURE_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// Clojure Lisp & Persistent Immutable Data Engine for RudyLang
Value clojureIsAvailableNative(int argCount, Value* args);
Value clojureVersionNative(int argCount, Value* args);
Value clojureEvalNative(int argCount, Value* args);
Value clojureAtomNative(int argCount, Value* args);
Value clojureDerefNative(int argCount, Value* args);
Value clojureResetNative(int argCount, Value* args);
Value clojureAssocNative(int argCount, Value* args);

#endif // RUDY_CLOJURE_BRIDGE_H
