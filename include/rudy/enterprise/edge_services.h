#ifndef RUDY_EDGE_SERVICES_H
#define RUDY_EDGE_SERVICES_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Cloudflare R2 Object Storage
Value edgeR2Native(int argc, Value* args);
bool edgeR2DispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Vectorize Vector Database
Value edgeVectorizeNative(int argc, Value* args);
bool edgeVectorizeDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Workers AI Inference
Value edgeAiNative(int argc, Value* args);
bool edgeAiDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Edge Rate Limiting and ETag Middlewares
Value edgeRateLimitNative(int argc, Value* args);
Value edgeEtagNative(int argc, Value* args);

// Edge Context Dispatch (Geo, Bot, Colo, Stream, SSE, WaitUntil, WebSocket)
bool edgeContextDispatchMethod(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Durable Objects
Value edgeDurableObjectNative(int argc, Value* args);
bool edgeDurableObjectDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Cloudflare Hyperdrive
Value edgeHyperdriveNative(int argc, Value* args);
bool edgeHyperdriveDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Workers Analytics Engine
Value edgeAnalyticsNative(int argc, Value* args);
bool edgeAnalyticsDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Worker Service Bindings & RPC
Value edgeServiceNative(int argc, Value* args);
bool edgeServiceDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Workers Browser Rendering
Value edgeBrowserNative(int argc, Value* args);
bool edgeBrowserDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

#endif // RUDY_EDGE_SERVICES_H
