#ifndef RUDY_AI_FULLSTACK_TRAINER_H
#define RUDY_AI_FULLSTACK_TRAINER_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

#ifdef __cplusplus
extern "C" {
#endif

// Register AI training bridge for unified fullstack codebase into the 'react' module
void registerFullstackAiTrainer(ObjModule* reactMod);

Value reactTrainModelNative(int argCount, Value* args);
Value reactPredictEndpointNative(int argCount, Value* args);
Value reactGenerateBackendStubNative(int argCount, Value* args);
Value reactSemanticRouteSearchNative(int argCount, Value* args);
Value reactExportFullstackGraphNative(int argCount, Value* args);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AI_FULLSTACK_TRAINER_H
