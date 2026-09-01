#ifndef RUDY_LLM_PIPELINE_H
#define RUDY_LLM_PIPELINE_H

#include "rudy/common.h"
#include "rudy/value.h"
#include "rudy/http_server.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Initialize and register native LLM, RAG, and AI pipeline modules
void initLlmPipelineModules(void);

// HTTP REST API Gateway for AI Assistant & RAG (/api/ai/chat, /api/ai/embed, /api/ai/rag)
bool handleAiHttpApi(SocketHandle clientSock, const HttpRequest* req);

// Module factory functions for Rudy VM
Value createLlmModule(void);
Value createRagModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_LLM_PIPELINE_H
