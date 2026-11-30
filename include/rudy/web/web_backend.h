#ifndef RUDY_WEB_BACKEND_H
#define RUDY_WEB_BACKEND_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

/* Backend building blocks that are not transport concerns:
 *   web.session(...)     - server-side session store with signed cookie
 *   web.rate_limit(...)  - per-client fixed-window limiter
 *   c.session()          - lazily materialised session dict
 *   c.csrf_token()       - CSRF token bound to the session when one exists
 *   c.multipart()        - multipart/form-data fields + uploaded files
 *   c.file(name)         - uploaded file record
 *   c.save_file()        - persist an uploaded file to disk
 */

Value webSessionNative(int argc, Value* args);
Value webRateLimitNative(int argc, Value* args);

/* CSRF token minting (implemented in web_features.c): 32 hex characters from the
 * OS CSPRNG. Returns false when no secure random source is available. */
bool webCsrfMintHex(char out[33]);

/* Context methods owned by this module. Returns false for unknown names so the
 * caller can keep falling through to the other dispatchers. */
bool webBackendContextDispatch(ObjDict* c, const char* methodName, int argCount, Value* args, Value* outResult);

/* Evaluate the session / rate_limit middleware. Returns false when `mw` is not
 * one of ours. */
bool webBackendMiddleware(ObjDict* mw, ObjDict* reqHeaders, ObjDict* resHeaders,
                          ObjDict* cDict, bool corsEnabled, Value* outEarlyResponse);

/* Parse the request body into req.form / req.files exactly once. */
void webBackendParseBody(ObjDict* c);

#endif /* RUDY_WEB_BACKEND_H */
