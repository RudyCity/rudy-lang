#include "rudy/tooling/repl.h"
#include "rudy/core/tempfile.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/diagnostic.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/polyglot/quickjs_bridge.h"
#include "rudy/polyglot/wasm_engine.h"
#include "rudy/tooling/flutter_engine.h"

static char* readFileToString(const char* path) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Could not open file \"%s\".\n", path);
        exit(74);
    }

    fseek(file, 0L, SEEK_END);
    size_t fileSize = ftell(file);
    rewind(file);

    char* buffer = (char*)malloc(fileSize + 1);
    if (buffer == NULL) {
        fprintf(stderr, "Not enough memory to read \"%s\".\n", path);
        exit(74);
    }

    size_t bytesRead = fread(buffer, sizeof(char), fileSize, file);
    if (bytesRead < fileSize && !feof(file)) {
        fprintf(stderr, "Could not read file \"%s\".\n", path);
        exit(74);
    }

    buffer[bytesRead] = '\0';
    fclose(file);

    /* Strip UTF-8 BOM if present */
    if (bytesRead >= 3 && (unsigned char)buffer[0] == 0xEF && (unsigned char)buffer[1] == 0xBB && (unsigned char)buffer[2] == 0xBF) {
        memmove(buffer, buffer + 3, bytesRead - 3 + 1);
    }

    return buffer;
}

void runFileWithOptions(const char* path, bool skipFirstLine) {
    char dirBuf[1024];
    strncpy(dirBuf, path, sizeof(dirBuf) - 1);
    dirBuf[sizeof(dirBuf) - 1] = '\0';
    char* s1 = strrchr(dirBuf, '/');
    char* s2 = strrchr(dirBuf, '\\');
    char* s = (s1 > s2) ? s1 : s2;
    if (s != NULL) {
        *s = '\0';
        setVmScriptDir(dirBuf);
    } else {
        setVmScriptDir(".");
    }

    size_t len = strlen(path);

    // 1. JavaScript / React JSX / TypeScript Execution (.js, .jsx, .ts, .tsx, .cjs, .mjs)
    if ((len >= 3 && strcmp(path + len - 3, ".js") == 0) ||
        (len >= 4 && strcmp(path + len - 4, ".jsx") == 0) ||
        (len >= 3 && strcmp(path + len - 3, ".ts") == 0) ||
        (len >= 4 && strcmp(path + len - 4, ".tsx") == 0) ||
        (len >= 4 && strcmp(path + len - 4, ".cjs") == 0) ||
        (len >= 4 && strcmp(path + len - 4, ".mjs") == 0)) {
        int r = runJsFile(path);
        if (r != 0) exit(70);
        return;
    }

    // 2. Flutter / Dart Execution (.dart)
    if (len >= 5 && strcmp(path + len - 5, ".dart") == 0) {
        int r = runDartFile(path);
        if (r != 0) exit(70);
        return;
    }

    // 2b. WebAssembly module (.wasm): report the decoded module instead of
    //     falling through to the Rudy lexer, which used to walk the binary
    //     and exit 0 without running anything.
    if (len >= 5 && strcmp(path + len - 5, ".wasm") == 0) {
        Value instance = wasmInstantiateFile(path);
        if (!IS_DICT(instance)) {
            fprintf(stderr, "Not a valid WebAssembly module: %s\n", path);
            exit(65);
        }
        printf("[RUDY WASM RUNTIME] Module: %s\n", path);
        Value exportsVal;
        if (dictGetByCString(AS_DICT(instance), "exports", &exportsVal) && IS_DICT(exportsVal)) {
            ObjDict* exports = AS_DICT(exportsVal);
            printf("Exported symbols: %d\n", exports->count);
            for (int i = 0; i < exports->capacity; i++) {
                if (exports->entries[i].isOccupied && !exports->entries[i].isTombstone &&
                    IS_STRING(exports->entries[i].key)) {
                    printf("  - %s\n", objStringChars(AS_STRING(exports->entries[i].key)));
                }
            }
        }
        printf("Note: running a module from the CLI only reports it. To invoke "
               "exports use `wasm.instantiate()` + `wasm.call()` in a .rdy script.\n");
        return;
    }

    // 3. Serialized Rudy Bytecode (.rdyc)
    if (len >= 5 && strcmp(path + len - 5, ".rdyc") == 0) {
        ObjFunction* func = newFunction();
        if (deserializeChunk(&func->chunk, path)) {
            push(OBJ_VAL(func));
            ObjClosure* closure = newClosure(func);
            pop();
            push(OBJ_VAL(closure));
            vmCall(closure, 0);
            InterpretResult result = run();
            if (result == INTERPRET_RUNTIME_ERROR) exit(70);
            return;
        }
    }

    // 4. Rudy / Python Source (.rdy, .py)
    char* source = readFileToString(path);
    char* srcToRun = source;
    if (skipFirstLine) {
        while (*srcToRun != '\0' && *srcToRun != '\n') srcToRun++;
        if (*srcToRun == '\n') srcToRun++;
    }
    diagnosticSetCurrentFile(path);
    diagnosticSetCurrentSource(srcToRun);
    InterpretResult result = interpret(srcToRun);
    diagnosticSetCurrentSource(NULL);
    free(source);

    if (result == INTERPRET_COMPILE_ERROR) exit(65);
    if (result == INTERPRET_RUNTIME_ERROR) exit(70);
}

void runFile(const char* path) {
    runFileWithOptions(path, false);
}

void runStdin(bool skipFirstLine) {
    size_t cap = 4096, len = 0;
    char* buffer = (char*)malloc(cap);
    if (buffer == NULL) {
        fprintf(stderr, "Out of memory reading stdin.\n");
        exit(74);
    }
    int c;
    while ((c = getchar()) != EOF) {
        if (len + 1 >= cap) {
            cap *= 2;
            char* p = (char*)realloc(buffer, cap);
            if (p == NULL) {
                free(buffer);
                fprintf(stderr, "Out of memory reading stdin.\n");
                exit(74);
            }
            buffer = p;
        }
        buffer[len++] = (char)c;
    }
    buffer[len] = '\0';

    char* srcToRun = buffer;
    if (skipFirstLine) {
        while (*srcToRun != '\0' && *srcToRun != '\n') srcToRun++;
        if (*srcToRun == '\n') srcToRun++;
    }
    diagnosticSetCurrentFile("<stdin>");
    diagnosticSetCurrentSource(srcToRun);
    InterpretResult result = interpret(srcToRun);
    diagnosticSetCurrentSource(NULL);
    free(buffer);

    if (result == INTERPRET_COMPILE_ERROR) exit(65);
    if (result == INTERPRET_RUNTIME_ERROR) exit(70);
}

bool checkAndRunEmbeddedPayload(const char* exePath) {
    FILE* file = fopen(exePath, "rb");
    if (file == NULL) return false;

    if (fseek(file, -16, SEEK_END) != 0) {
        fclose(file);
        return false;
    }

    uint64_t payloadSize = 0;
    char magic[8];
    if (fread(&payloadSize, sizeof(uint64_t), 1, file) != 1 ||
        fread(magic, 1, 8, file) != 8) {
        fclose(file);
        return false;
    }

    if (memcmp(magic, "RDYCTAIL", 8) != 0 || payloadSize == 0) {
        fclose(file);
        return false;
    }

    long offset = -(16 + (long)payloadSize);
    if (fseek(file, offset, SEEK_END) != 0) {
        fclose(file);
        return false;
    }

    char* buffer = (char*)malloc((size_t)payloadSize);
    if (buffer == NULL || fread(buffer, 1, (size_t)payloadSize, file) != payloadSize) {
        if (buffer) free(buffer);
        fclose(file);
        return false;
    }
    fclose(file);

    char tempPath[512];
    /* B-4: reserve a fresh name with O_EXCL instead of the predictable
     * "_app_payload.tmp", which a writable working directory could pre-plant as
     * a symlink for us to write through. The payload is written and read
     * through this one handle, so the name is never reopened by path. */
    FILE* tempFile = rudyReserveTempFile(".", "_app_payload", ".tmp", tempPath, sizeof(tempPath));
    if (tempFile == NULL) {
        free(buffer);
        return false;
    }
    /* B-4: a short write (disk full/quota) or a failed flush leaves a truncated
     * .rdyc behind; never hand that to the deserializer. */
    size_t wrote = fwrite(buffer, 1, (size_t)payloadSize, tempFile);
    int flushRc = fflush(tempFile);
    if (wrote != (size_t)payloadSize || flushRc != 0) {
        fclose(tempFile);
        remove(tempPath);
        free(buffer);
        return false;
    }
    free(buffer);
    rewind(tempFile);

    ObjFunction* func = newFunction();
    if (deserializeChunkFromFile(&func->chunk, tempFile)) {
        fclose(tempFile);
        remove(tempPath);
        push(OBJ_VAL(func));
        ObjClosure* closure = newClosure(func);
        pop();
        push(OBJ_VAL(closure));
        vmCall(closure, 0);
        InterpretResult result = run();
        if (result == INTERPRET_RUNTIME_ERROR) exit(70);
        return true;
    }
    fclose(tempFile);
    remove(tempPath);
    return false;
}

void runString(const char* source) {
    InterpretResult result = interpret(source);
    if (result == INTERPRET_COMPILE_ERROR) exit(65);
    if (result == INTERPRET_RUNTIME_ERROR) exit(70);
}

static void appendHistory(const char* cmd) {
    if (cmd == NULL || cmd[0] == '\0') return;
    FILE* hf = fopen(".rudy_history", "a");
    if (hf != NULL) {
        fprintf(hf, "%s\n", cmd);
        fclose(hf);
    }
}

void repl(void) {
    replWithOptions(false);
}

void replWithOptions(bool quiet) {
    if (!quiet) {
        printf("Rudy %s (%s) by %s <%s>\n", RUDY_VERSION, "Windows x64", RUDY_AUTHOR, RUDY_EMAIL);
        printf("Type expressions or statements. Press Ctrl+C or enter 'exit()' to quit.\n\n");
    }

    vm.isRepl = true;

    char line[2048];
    char buffer[16384];
    buffer[0] = '\0';
    bool inBlock = false;

    for (;;) {
        if (buffer[0] == '\0') {
            printf(">>> ");
        } else {
            printf("... ");
        }
        fflush(stdout);

        if (!fgets(line, sizeof(line), stdin)) {
            printf("\n");
            break;
        }

        // Check for empty line in multiline block to trigger execution
        if (buffer[0] != '\0' && (line[0] == '\n' || line[0] == '\r')) {
            appendHistory(buffer);
            diagnosticSetCurrentFile("<repl>");
            diagnosticSetCurrentSource(buffer);
            interpret(buffer);
            diagnosticSetCurrentSource(NULL);
            buffer[0] = '\0';
            inBlock = false;
            continue;
        }

        // Trim leading/trailing whitespace to check for 'exit()'
        char trimmed[256];
        int tlen = 0;
        for (int i = 0; line[i] != '\0' && line[i] != '\n' && line[i] != '\r'; i++) {
            if (line[i] != ' ' && line[i] != '\t') {
                trimmed[tlen++] = line[i];
            }
        }
        trimmed[tlen] = '\0';

        if (buffer[0] == '\0' && (strcmp(trimmed, "exit()") == 0 || strcmp(trimmed, "quit()") == 0)) {
            break;
        }

        // B4 fix: bounds-checked append to prevent stack buffer overflow
        size_t bufUsed = strlen(buffer);
        size_t lineLen = strlen(line);
        if (bufUsed + lineLen >= sizeof(buffer) - 1) {
            fprintf(stderr, "Error: input too long (max %zu bytes per block).\n",
                    sizeof(buffer) - 1);
            buffer[0] = '\0';
            inBlock = false;
            continue;
        }
        strncat(buffer, line, sizeof(buffer) - bufUsed - 1);

        // Check if current line ends with colon ':' to enter block mode
        bool lineEndsWithColon = false;
        for (int i = (int)lineLen - 1; i >= 0; i--) {
            if (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n') continue;
            if (line[i] == ':') lineEndsWithColon = true;
            break;
        }
        if (lineEndsWithColon) {
            inBlock = true;
        }

        if (!inBlock) {
            appendHistory(buffer);
            diagnosticSetCurrentFile("<repl>");
            diagnosticSetCurrentSource(buffer);
            interpret(buffer);
            diagnosticSetCurrentSource(NULL);
            buffer[0] = '\0';
        }
    }
}

void jsRepl(void) {
    printf("Rudy JavaScript REPL (QuickJS-NG ES2023+) [Rudy v%s]\n", RUDY_VERSION);
    printf("Type expressions or statements. Press Ctrl+C or enter '.exit' to quit.\n\n");

    QuickJSRuntime* qrt = qjsGetDefaultRuntime();
    qjsBootstrapNodeEnv(qrt);

    char line[4096];
    for (;;) {
        printf("js> ");
        fflush(stdout);

        if (!fgets(line, sizeof(line), stdin)) {
            printf("\n");
            break;
        }

        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }

        if (len == 0) continue;
        if (strcmp(line, ".exit") == 0 || strcmp(line, "exit()") == 0 || strcmp(line, "quit()") == 0) {
            break;
        }

        appendHistory(line);
        Value result = qjsEval(qrt, line, "<repl>");
        if (!IS_NONE(result)) {
            printValue(result);
            printf("\n");
        }
    }
}
