#!/usr/bin/env python3
"""P2-4 hotfix 4: embeddings inputs beyond llama's single-batch decode
capacity abort the whole server (GGML_ASSERT(n_tokens_all <= n_batch) ->
SIGABRT, observed with a 600 KB input). The HTTP layer now delivers large
bodies faithfully, so the serving layer must refuse what the engine
cannot batch: cap each embedding input at a conservative batch-safe
length (8192 chars ~ 2048 tokens, the llama.cpp default batch size) and
answer with a structured 413 envelope instead of dying.
Idempotent. Run from repo root: python tools/dev/patch_p2_4_hotfix4.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(ROOT, "src", "ai", "ai_serving.c")

OLD_DEF = "#define SERVE_MAX_BODY_BYTES (16 * 1024 * 1024)"
NEW_DEF = r'''#define SERVE_MAX_BODY_BYTES (16 * 1024 * 1024)

/* P2-4: llamaContextEmbeddings decodes the whole input in ONE batch, so
   inputs beyond the batch capacity abort the process (GGML_ASSERT
   n_tokens_all <= cparams.n_batch -> SIGABRT). Cap each input at a
   conservative batch-safe length (~2048 tokens, the llama.cpp default
   batch size) and refuse larger ones with a structured 413 instead of
   crashing the server. */
#define SERVE_MAX_INPUT_CHARS 8192'''

OLD_LOOP = r'''    JsonBuf rb; jbInit(&rb);
    jbAppendStr(&rb, "{\"object\":\"list\",\"data\":[");
    bool oom = rb.oom;'''
NEW_LOOP = r'''    for (int i = 0; i < inputCount; i++) {
        if (strlen(inputs[i]) > SERVE_MAX_INPUT_CHARS) {
            for (int j = 0; j < inputCount; j++) free(inputs[j]);
            sendAiHttpError(clientSock, 413, "Payload Too Large", "invalid_request_error",
                            "embedding input exceeds the per-input limit", "input_too_long");
            return;
        }
    }

    JsonBuf rb; jbInit(&rb);
    jbAppendStr(&rb, "{\"object\":\"list\",\"data\":[");
    bool oom = rb.oom;'''

src = open(PATH, "r", encoding="utf-8", newline="").read()
work = src.replace("\r\n", "\n")

if NEW_LOOP in work:
    print("ALREADY FIXED - nothing to do")
    sys.exit(0)

assert work.count(OLD_DEF) == 1, "SERVE_MAX_BODY_BYTES define not found exactly once"
work = work.replace(OLD_DEF, NEW_DEF)

assert work.count(OLD_LOOP) == 1, "embeddings render-loop anchor not found exactly once"
work = work.replace(OLD_LOOP, NEW_LOOP)

out = work.replace("\n", "\r\n") if "\r\n" in src else work
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(out)
print("HOTFIX4 APPLIED")
