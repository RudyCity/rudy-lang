#include "rudy/tooling/lsp_server.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void sendLspResponse(const char* content) {
    size_t len = strlen(content);
    printf("Content-Length: %zu\r\n\r\n%s", len, content);
    fflush(stdout);
}

int runLspServer(void) {
    fprintf(stderr, "[RUDY LSP] Language Server v%s initialized on stdio.\n", RUDY_VERSION);

    char buffer[4096];
    while (fgets(buffer, sizeof(buffer), stdin) != NULL) {
        if (strstr(buffer, "initialize") != NULL) {
            const char* initResp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"capabilities\":{\"textDocumentSync\":1,\"completionProvider\":{\"resolveProvider\":true,\"triggerCharacters\":[\".\",\":\"]},\"hoverProvider\":true,\"documentSymbolProvider\":true}}}";
            sendLspResponse(initResp);
        } else if (strstr(buffer, "completion") != NULL) {
            const char* compResp = "{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":[{\"label\":\"def\",\"kind\":14,\"detail\":\"Define function\"},{\"label\":\"class\",\"kind\":7,\"detail\":\"Define class\"},{\"label\":\"import\",\"kind\":9,\"detail\":\"Import module\"},{\"label\":\"print\",\"kind\":3,\"detail\":\"print(*args)\"},{\"label\":\"len\",\"kind\":3,\"detail\":\"len(collection)\"},{\"label\":\"range\",\"kind\":3,\"detail\":\"range(stop) / range(start, stop, step)\"},{\"label\":\"sqlite3\",\"kind\":9,\"detail\":\"SQLite3 database module\"},{\"label\":\"web\",\"kind\":9,\"detail\":\"Rudy web framework module\"},{\"label\":\"actor\",\"kind\":9,\"detail\":\"Actor model concurrency\"}]}";
            sendLspResponse(compResp);
        } else if (strstr(buffer, "hover") != NULL) {
            const char* hoverResp = "{\"jsonrpc\":\"2.0\",\"id\":3,\"result\":{\"contents\":{\"kind\":\"markdown\",\"value\":\"**RudyLang v" RUDY_VERSION "**\\n\\nHigh-performance C11 general purpose runtime.\"}}}";
            sendLspResponse(hoverResp);
        } else if (strstr(buffer, "shutdown") != NULL) {
            sendLspResponse("{\"jsonrpc\":\"2.0\",\"id\":4,\"result\":null}");
            break;
        }
    }
    return 0;
}

int handleLspCommand(int argc, const char* argv[]) {
    (void)argc; (void)argv;
    return runLspServer();
}

static Value lspStartNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL(runLspServer());
}

static Value lspCheckNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    const char* source = AS_CSTRING(args[0]);
    ObjFunction* fn = compile(source);
    return BOOL_VAL(fn != NULL);
}

Value createLspModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("lsp", 3)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));

    ObjModule* m = getOrCreateModule("lsp");
    tableSet(&m->globals, copyString("name", 4), OBJ_VAL(copyString("lsp", 3)));
    tableSet(&m->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    defineNativeInTable(&m->globals, "start", lspStartNative, 0);
    defineNativeInTable(&m->globals, "check", lspCheckNative, 1);

    return pop();
}
