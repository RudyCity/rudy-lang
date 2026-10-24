#!/usr/bin/env python3
"""P2-4 hotfix 2: checkRequestModel misused jbAppendJsonString.

The helper emits a COMPLETE JSON string literal (quotes included), meant
for value positions. Splicing it into the middle of the message text
produced: The model '"x"' does not exist  -> the raw quotes broke the
envelope JSON ("Expecting ',' delimiter" in clients).

Correct shape: build the message TEXT first, then let sendAiHttpError
JSON-escape the whole message once.
Idempotent. Run from repo root: python tools/dev/patch_p2_4_hotfix2.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

OLD = r'''    /* P2-4: structured envelope via the shared builder - reqModel is
       request-derived text and must be JSON-escaped, never interpolated
       raw into the response (the old snprintf could emit invalid JSON). */
    JsonBuf eb; jbInit(&eb);
    jbAppendStr(&eb, "{\"error\":{\"message\":\"The model '");
    jbAppendJsonString(&eb, reqModel);
    jbAppendStr(&eb, "' does not exist\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"model_not_found\"}}");
    char* ebody = jbFinish(&eb);
    if (ebody) {
        sendAiHttpResponse(clientSock, 404, "Not Found", "application/json", ebody);
        free(ebody);
    } else {
        sendAiHttpResponse(clientSock, 404, "Not Found", "application/json",
            "{\"error\":{\"message\":\"model not found\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"model_not_found\"}}");
    }
    return false;
}'''

NEW = r'''    /* P2-4: structured envelope via the shared builder. reqModel is
       request-derived TEXT: build the human-readable message first, then
       let sendAiHttpError JSON-escape the whole message exactly once
       (the old snprintf interpolated it raw and could emit invalid JSON;
       splicing a pre-quoted JSON literal here would double-wrap it). */
    JsonBuf msg; jbInit(&msg);
    jbAppendStr(&msg, "The model '");
    jbAppendStr(&msg, reqModel);
    jbAppendStr(&msg, "' does not exist");
    char* msgText = jbFinish(&msg);
    sendAiHttpError(clientSock, 404, "Not Found", "invalid_request_error",
                    msgText ? msgText : "model not found", "model_not_found");
    free(msgText);
    return false;
}'''

src = open(PATH, "r", encoding="utf-8", newline="").read()
work = src.replace("\r\n", "\n")

if NEW in work:
    print("ALREADY FIXED - nothing to do")
    sys.exit(0)

n = work.count(OLD)
assert n == 1, "expected exactly 1 occurrence of old block, got %d" % n
work = work.replace(OLD, NEW)

out = work.replace("\n", "\r\n") if "\r\n" in src else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("HOTFIX2 APPLIED")
