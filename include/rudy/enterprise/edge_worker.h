#ifndef RUDY_EDGE_WORKER_H
#define RUDY_EDGE_WORKER_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Edge / Cloudflare Workers CLI Commands
int edgeInitProject(const char* projectName);
int edgeBuildProject(const char* sourceFile, const char* outputFile);
int handleEdgeCommand(int argc, const char** argv);

// C-WASM Bridge for V8 Isolate / Fetch Execution
const char* rudy_edge_handle_request(const char* jsonRequest);

// Runtime module creation: import edge
Value createEdgeModule(void);

// Dict method dispatchers for EdgeKV, EdgeD1, and EdgeQueue
bool edgeKvDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool edgeD1DispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool edgeQueueDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Edge Context CDN Cache helper
Value webContextSetCache(ObjDict* c, int argc, Value* args);

// Edge Scheduled & Queue Event Runners
Value edgeTriggerScheduled(Value appVal, Value eventVal);
Value edgeTriggerQueue(Value appVal, Value batchVal);

#endif // RUDY_EDGE_WORKER_H
