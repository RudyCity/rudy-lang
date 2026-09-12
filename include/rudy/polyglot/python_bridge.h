#ifndef RUDY_PYTHON_BRIDGE_H
#define RUDY_PYTHON_BRIDGE_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Python / CPython Bridge for RudyLang
Value pythonIsAvailableNative(int argCount, Value* args);
Value pythonVersionNative(int argCount, Value* args);
Value pythonEvalNative(int argCount, Value* args);
Value pythonExecNative(int argCount, Value* args);
Value pythonImportModuleNative(int argCount, Value* args);
Value pythonCallNative(int argCount, Value* args);
Value pythonCallMethodNative(int argCount, Value* args);
Value pythonGetAttrNative(int argCount, Value* args);
Value pythonSetAttrNative(int argCount, Value* args);
Value pythonRuntimeNative(int argCount, Value* args);
Value pythonToTensorNative(int argCount, Value* args);
Value pythonFromTensorNative(int argCount, Value* args);
Value pythonReleaseHandleNative(int argCount, Value* args);
Value pythonGcCollectNative(int argCount, Value* args);
Value pythonCallKwNative(int argCount, Value* args);
Value pythonDirNative(int argCount, Value* args);
Value pythonSetGlobalNative(int argCount, Value* args);
Value pythonGetGlobalNative(int argCount, Value* args);
Value pythonHasAttrNative(int argCount, Value* args);
Value pythonDelAttrNative(int argCount, Value* args);
Value pythonStrNative(int argCount, Value* args);
Value pythonReprNative(int argCount, Value* args);
Value pythonLenNative(int argCount, Value* args);
Value pythonIsInstanceNative(int argCount, Value* args);
Value pythonToRudyNative(int argCount, Value* args);
Value pythonTupleNative(int argCount, Value* args);
Value pythonGetItemNative(Value receiver, Value indexVal);
bool pythonSetItemNative(Value receiver, Value indexVal, Value value);
int64_t pythonSizeNative(Value receiver);

// Dynamic module attribute resolution & kwargs call helpers
Value pyModuleResolveAttr(ObjModule* module, ObjString* name);
bool pyHandleModuleInvoke(ObjModule* module, ObjString* name, int argCount);
bool pyHandleCallKw(Value callee, ObjDict* kwDict, int posArgCount);
bool pyHandleInvokeKw(Value receiver, ObjString* method, int posArgCount);
bool pyTryDelegateNativeKw(ObjNative* nat, ObjDict* kwDict, int posArgCount);
void pyResetBridge(void);
void pyMarkRoots(void);

#endif // RUDY_PYTHON_BRIDGE_H
