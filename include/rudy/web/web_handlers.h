#ifndef RUDY_WEB_HANDLERS_H
#define RUDY_WEB_HANDLERS_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Middleware native factories
Value webBasicAuthNative(int argc, Value* args);
Value webBodyLimitNative(int argc, Value* args);
Value webTimeoutNative(int argc, Value* args);
Value webCompressNative(int argc, Value* args);
Value webSecureHeadersNative(int argc, Value* args);
Value webTimingNative(int argc, Value* args);
Value webBearerAuthNative(int argc, Value* args);
Value webJwtAuthNative(int argc, Value* args);
Value webRequestIdNative(int argc, Value* args);
Value webIpFilterNative(int argc, Value* args);

// Built-in Middleware Evaluator (Centralized & Fast)
bool webEvaluateBuiltinMiddleware(ObjDict* mw, const char* method, const char* path,
                                  ObjDict* reqHeaders, ObjDict* resHeaders,
                                  ObjDict* cDict, bool corsEnabled, Value* outEarlyResponse);

// Form & File Helpers
void parseFormUrlencoded(const char* bodyStr, ObjDict* targetDict);
void parseQueryString(const char* queryStr, ObjDict* queryDict);
bool webContextFormDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult);
bool webRequestDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Response Helpers (download, clear_cookie, static file, sse, openapi, match)
bool webContextDownloadDispatch(ObjDict* c, int argCount, Value* args, Value* outResult);
bool webContextClearCookieDispatch(ObjDict* c, int argCount, Value* args, Value* outResult);
Value webStaticFileNative(int argc, Value* args);
Value webOpenApiSpecNative(int argc, Value* args);
Value webMatchRouteNative(int argc, Value* args);
Value webSseEventNative(int argc, Value* args);

// Base64 helper for HTTP Basic Auth
char* base64EncodeString(const char* input, int len);
bool verifyBasicAuthHeader(const char* authHdr, const char* expectedUser, const char* expectedPass);

#endif // RUDY_WEB_HANDLERS_H
