#ifndef RUDY_REACT_SERVER_ACTIONS_H
#define RUDY_REACT_SERVER_ACTIONS_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers Server Actions, Suspense Streaming SSR, and Head Hoisting into the 'react' module
void registerReactServerActions(ObjModule* reactMod);

/* Task 51: drop all registry entries at VM teardown (see react_server_actions.c). */
void reactResetServerActionRegistry(void);

Value reactServerActionNative(int argCount, Value* args);
Value reactDispatchActionNative(int argCount, Value* args);
Value reactRenderToStreamNative(int argCount, Value* args);
Value reactCreateHeadNative(int argCount, Value* args);
Value reactGetHeadTagsNative(int argCount, Value* args);
Value reactSuspenseNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_REACT_SERVER_ACTIONS_H
