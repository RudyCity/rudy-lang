#ifndef RUDY_WEB_FEATURES_H
#define RUDY_WEB_FEATURES_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Group router dispatch
bool webGroupDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Test client dispatch
bool webTestClientDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool webTestResponseDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);

// Context feature extensions (Cookies, Validation, Static)
bool webContextCookieDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult);
bool webContextFeatureDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult);

// Native function helpers exposed in module 'web'
Value webJsonNative(int argc, Value* args);
Value webHtmlNative(int argc, Value* args);
Value webTextNative(int argc, Value* args);
Value webRedirectNative(int argc, Value* args);
Value webCorsNative(int argc, Value* args);
Value webLoggerNative(int argc, Value* args);
Value webHelmetNative(int argc, Value* args);
Value webCsrfNative(int argc, Value* args);
Value webCsrfTokenNative(int argc, Value* args);
Value webValidateNative(int argc, Value* args);
Value webRenderNative(int argc, Value* args);
Value webSwaggerUiNative(int argc, Value* args);
Value webTestClientNative(int argc, Value* args);
Value webMimeTypeNative(int argc, Value* args);
Value webStaticFileNative(int argc, Value* args);
Value webOpenApiSpecNative(int argc, Value* args);
Value webMatchRouteNative(int argc, Value* args);
Value webSseEventNative(int argc, Value* args);
Value webSecureHeadersNative(int argc, Value* args);
Value webTimingNative(int argc, Value* args);
Value webBearerAuthNative(int argc, Value* args);

// Utilities
const char* getMimeTypeForPath(const char* path);
void parseCookiesHeader(const char* cookieHeader, ObjDict* targetDict);
ObjDict* createWebGroup(ObjDict* app, const char* prefix);

#endif // RUDY_WEB_FEATURES_H
