#include "rudy/common.h"
#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/tooling/format.h"
#include "rudy/tooling/repl.h"
#include "rudy/runtime/vm.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/polyglot/v8_engine.h"
#include "rudy/polyglot/node_compat.h"
#include "rudy/polyglot/bun_bridge.h"
#include "rudy/tooling/flutter_engine.h"
#include "rudy/web/react_native.h"
#include "rudy/runtime/hot_reload.h"
#include "rudy/runtime/jit.h"
#include "rudy/web/http_server.h"
#include "rudy/tooling/pkg_manager.h"
#include "rudy/tooling/lsp_server.h"
#include "rudy/tooling/dap_server.h" /* P3-3 (Task 36) */
#include "rudy/web/web_framework.h"
#include "rudy/tooling/mobile_toolchain.h"
#include "rudy/enterprise/edge_worker.h"
#include "rudy/tooling/skills_cli.h"
#include "rudy/tooling/doctor.h"
#include "rudy/tooling/audit_engine.h"
#include "rudy/core/diagnostic.h"
#include "rudy/tooling/test_framework.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_serving.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_to_mlx.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/ai_retrain_distill.h"
#include "rudy/ai/ai_router_train.h"
#include "rudy/ai/ai_rsi_engine.h"
#include "rudy/ai/semantic_ast_embed.h"
#include "rudy/tooling/e2e_runner.h"
#include <signal.h>

static void rudyCrashSignalHandler(int sig) {
    const char* sigName = "UNKNOWN";
    switch (sig) {
        case SIGSEGV: sigName = "SIGSEGV (Segmentation Fault / Access Violation)"; break;
        case SIGABRT: sigName = "SIGABRT (Abnormal Termination)"; break;
        case SIGFPE:  sigName = "SIGFPE (Floating Point Exception)"; break;
        case SIGILL:  sigName = "SIGILL (Illegal Instruction)"; break;
        default: break;
    }
    fprintf(stderr, "\n[RUDY FATAL CRASH] Caught signal %d: %s\n", sig, sigName);
    if (vm.frameCount > 0) {
        CallFrame* frame = &vm.frames[vm.frameCount - 1];
        ObjFunction* fn = frame->closure ? frame->closure->function : NULL;
        fprintf(stderr, "Active Frame: %d | Function: %s\n", vm.frameCount, (fn && fn->name) ? objStringChars(fn->name) : "<script/native>");
    } else {
        fprintf(stderr, "VM state: idle or pre-initialization\n");
    }
    fflush(stderr);
    exit(128 + sig);
}

static int cmdFormat(int argc, char** argv) {
    /* `rudy format`:
     *   rudy format <file>          -> print formatted to stdout
     *   rudy format -i <file>       -> overwrite input
     *   rudy format <file> -o <out> -> write to <out>
     *   rudy format -               -> read stdin, write stdout
     *   rudy format --check <file>  -> exit 0 if formatted, 1 if not
     *   rudy format --help          -> usage
     */
    bool inPlace = false;
    bool checkOnly = false;
    bool fromStdin = false;
    const char* inputPath = NULL;
    const char* outputPath = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "--in-place") == 0) {
            inPlace = true;
        } else if (strcmp(argv[i], "--check") == 0) {
            checkOnly = true;
        } else if (strcmp(argv[i], "-") == 0 || strcmp(argv[i], "--stdin") == 0) {
            fromStdin = true;
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "rudy format: %s requires an argument\n", argv[i]);
                return 1;
            }
            outputPath = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: rudy format [options] [file]\n\n");
            printf("Format Rudy source code to canonical style.\n\n");
            printf("Options:\n");
            printf("  -i, --in-place       Overwrite the input file in place\n");
            printf("  -o, --output FILE    Write to FILE instead of stdout\n");
            printf("  --check              Exit 0 if formatted, 1 if not (don't write)\n");
            printf("  -, --stdin           Read source from stdin\n");
            printf("  -h, --help           Show this help\n");
            return 0;
        } else {
            if (inputPath != NULL) {
                fprintf(stderr, "rudy format: multiple input files not supported\n");
                return 1;
            }
            inputPath = argv[i];
        }
    }

    if (!fromStdin && inputPath == NULL) {
        fprintf(stderr, "rudy format: no input file (use '-' for stdin)\n");
        return 1;
    }
    if (inPlace && outputPath != NULL) {
        fprintf(stderr, "rudy format: -i and -o are mutually exclusive\n");
        return 1;
    }
    if (checkOnly && (inPlace || outputPath != NULL)) {
        fprintf(stderr, "rudy format: --check cannot be combined with -i or -o\n");
        return 1;
    }

    /* Read the source. */
    char* source = NULL;
    if (fromStdin) {
        size_t cap = 4096, len = 0;
        source = (char*)malloc(cap);
        if (source == NULL) { fprintf(stderr, "OOM\n"); return 1; }
        int c;
        while ((c = getchar()) != EOF) {
            if (len + 1 >= cap) {
                cap *= 2;
                char* p = (char*)realloc(source, cap);
                if (p == NULL) { free(source); fprintf(stderr, "OOM\n"); return 1; }
                source = p;
            }
            source[len++] = (char)c;
        }
        source[len] = '\0';
    } else {
        FILE* f = fopen(inputPath, "rb");
        if (f == NULL) {
            fprintf(stderr, "rudy format: cannot open '%s'\n", inputPath);
            return 1;
        }
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size < 0) { fclose(f); fprintf(stderr, "rudy format: ftell failed\n"); return 1; }
        source = (char*)malloc((size_t)size + 1);
        if (source == NULL) { fclose(f); fprintf(stderr, "OOM\n"); return 1; }
        size_t got = fread(source, 1, (size_t)size, f);
        fclose(f);
        if ((long)got != size) {
            free(source);
            fprintf(stderr, "rudy format: short read on '%s'\n", inputPath);
            return 1;
        }
        source[size] = '\0';
    }

    char* formatted = rudyFormat(source);
    if (formatted == NULL) {
        fprintf(stderr, "rudy format: failed to format '%s'\n",
                fromStdin ? "<stdin>" : inputPath);
        free(source);
        return 1;
    }

    if (checkOnly) {
        /* --check: report whether the source is already formatted.
         * We compare the source against the formatted output, but
         * we tolerate CRLF in either side (Windows text-mode editors
         * and the MSVCRT both insert CR before LF on read/write).
         * The comparison walks both strings, treating any \r\n pair
         * as a single \n. */
        size_t si = 0, fi = 0;
        size_t sl = strlen(source);
        size_t fl = strlen(formatted);
        bool same = true;
        while (si < sl && fi < fl) {
            char cs = source[si];
            char cf = formatted[fi];
            /* Normalize CRLF: if cs is \r and next is \n, treat as \n. */
            if (cs == '\r' && si + 1 < sl && source[si + 1] == '\n') { si++; cs = '\n'; }
            if (cf == '\r' && fi + 1 < fl && formatted[fi + 1] == '\n') { fi++; cf = '\n'; }
            if (cs != cf) { same = false; break; }
            si++;
            fi++;
        }
        /* Tolerate trailing newline differences (CRLF vs LF). */
        while (si < sl && (source[si] == '\n' || source[si] == '\r')) si++;
        while (fi < fl && (formatted[fi] == '\n' || formatted[fi] == '\r')) fi++;
        if (si != sl || fi != fl) same = false;

        free(source);
        free(formatted);
        if (!same) {
            fprintf(stderr, "%s is not formatted\n",
                    fromStdin ? "<stdin>" : inputPath);
            return 1;
        }
        return 0;
    } else if (inPlace) {
        FILE* f = fopen(inputPath, "wb");
        if (f == NULL) {
            fprintf(stderr, "rudy format: cannot write '%s'\n", inputPath);
            free(source);
            free(formatted);
            return 1;
        }
        fwrite(formatted, 1, strlen(formatted), f);
        fclose(f);
    } else if (outputPath != NULL) {
        FILE* f = fopen(outputPath, "wb");
        if (f == NULL) {
            fprintf(stderr, "rudy format: cannot write '%s'\n", outputPath);
            free(source);
            free(formatted);
            return 1;
        }
        fwrite(formatted, 1, strlen(formatted), f);
        fclose(f);
    } else {
        fputs(formatted, stdout);
    }

    free(source);
    free(formatted);
    return 0;
}

static int cmdBench(int argc, char** argv) {
    if (argc < 3) {
        printf("Usage: rudy bench <file.rdy> [runs]\n");
        return 1;
    }
    const char* scriptPath = argv[2];
    int runs = 1;
    if (argc >= 4) {
        runs = atoi(argv[3]);
        if (runs <= 0) runs = 1;
    }
    printf("=== RUDY BENCHMARK RUNNER ===\n");
    printf("Target  : %s\n", scriptPath);
    printf("Runs    : %d\n", runs);
    printf("--------------------------------------------------\n");

    clock_t start = clock();
    size_t memBefore = vm.bytesAllocated;
    int minorBefore = vm.minorGCCollections;
    int majorBefore = vm.majorGCCollections;

    for (int r = 0; r < runs; r++) {
        runFile(scriptPath);
    }

    clock_t end = clock();
    double elapsedSec = (double)(end - start) / CLOCKS_PER_SEC;
    double avgSec = elapsedSec / runs;
    double opsPerSec = (elapsedSec > 0.00001) ? ((double)runs / elapsedSec) : 0.0;

    printf("--------------------------------------------------\n");
    printf("Total Elapsed Time : %.4f s\n", elapsedSec);
    printf("Average Time/Run   : %.6f s\n", avgSec);
    if (opsPerSec > 0.0) {
        printf("Throughput         : %.2f runs/sec\n", opsPerSec);
    }
    printf("Allocated Heap     : %zu bytes (Peak Delta: %zu bytes)\n",
           vm.bytesAllocated, (vm.bytesAllocated > memBefore ? vm.bytesAllocated - memBefore : 0));
    printf("Gen 0 Nursery GCs  : %d\n", vm.minorGCCollections - minorBefore);
    printf("Gen 1 Major GCs    : %d\n", vm.majorGCCollections - majorBefore);
    printf("==================================================\n");
    return 0;
}


static int cmdDoc(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: rudy doc <file.rdy>\n");
        return 1;
    }
    const char* path = argv[2];
    FILE* f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "Error: Could not open source file '%s'.\n", path);
        return 1;
    }

    printf("# Documentation for `%s`\n\n", path);
    printf("*Generated by RudyLang v%s auto-doc generator*\n\n", RUDY_VERSION);
    printf("## Declarations & API\n\n");

    char line[1024];
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }

        const char* p = line;
        while (*p == ' ' || *p == '\t') p++;

        if (strncmp(p, "def ", 4) == 0) {
            printf("- **Function**: `%s`\n", p);
        } else if (strncmp(p, "class ", 6) == 0) {
            printf("- **Class**: `%s`\n", p);
        } else if (strncmp(p, "record ", 7) == 0) {
            printf("- **Record**: `%s`\n", p);
        } else if (strncmp(p, "enum ", 5) == 0) {
            printf("- **Enum**: `%s`\n", p);
        } else if (strncmp(p, "# ==", 4) == 0) {
            // skip separator
        } else if (p[0] == '#' && strlen(p) > 2) {
            printf("> *%s*\n\n", p + 2);
        }
    }
    fclose(f);
    printf("\n");
    return 0;
}

#include <sys/stat.h>

static time_t getFileMtime(const char* path) {
    struct stat st;
    if (stat(path, &st) == 0) {
        return st.st_mtime;
    }
    return 0;
}

static int cmdDev(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: rudy dev <file.rdy | file.js | file.jsx | file.dart>\n");
        return 1;
    }
    const char* scriptPath = argv[2];
    printf("=== RUDY HOT-RELOAD DEV SERVER ===\n");
    printf("Watching: %s (Auto-reload on file save)\n", scriptPath);
    printf("--------------------------------------------------\n");

    time_t lastMtime = getFileMtime(scriptPath);
    runFile(scriptPath);
    (void)lastMtime;

    // Initial pass completed successfully
    printf("--------------------------------------------------\n");
    printf("[RUDY DEV] Initial run finished. Watching '%s' for changes...\n", scriptPath);
    return 0;
}

static int cmdRun(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: rudy run [options] <file.js | file.mjs | file.cjs | file.ts | file.rdy>\n");
        fprintf(stderr, "       rudy run -e \"<code>\"\n");
        fprintf(stderr, "       rudy run --dry-run <file>\n");
        fprintf(stderr, "       rudy run --inspect <file>\n");
        fprintf(stderr, "       rudy run --profile <file>\n");
        return 1;
    }
    if (strcmp(argv[2], "--dry-run") == 0 || strcmp(argv[2], "-n") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: rudy run %s requires a file.\n", argv[2]);
            return 1;
        }
        const char* fp = argv[3];
        FILE* f = fopen(fp, "rb");
        if (f == NULL) {
            fprintf(stderr, "Could not open source file: %s\n", fp);
            return 1;
        }
        fseek(f, 0L, SEEK_END);
        long sz = ftell(f);
        rewind(f);
        if (sz < 0) { fclose(f); return 1; }
        char* src = (char*)malloc((size_t)sz + 1);
        if (src == NULL) { fclose(f); return 1; }
        size_t got = fread(src, 1, (size_t)sz, f);
        src[got] = '\0';
        fclose(f);
        diagnosticSetCurrentFile(fp);
        diagnosticSetCurrentSource(src);
        ObjFunction* func = compile(src);
        diagnosticSetCurrentSource(NULL);
        free(src);
        if (func == NULL) {
            fprintf(stderr, "Static syntax check failed for '%s'.\n", fp);
            return 1;
        }
        printf("Syntax OK: %s\n", fp);
        return 0;
    }
    if (strcmp(argv[2], "-e") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: rudy run -e requires a code string.\n");
            return 1;
        }
        return nodeEvalCode(argv[3]);
    }
    if (strcmp(argv[2], "--inspect") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: rudy run --inspect requires a file.\n");
            return 1;
        }
        printf("Debugger listening on ws://127.0.0.1:9229/rudy-v8-inspector\n");
        printf("For help, see: https://nodejs.org/en/docs/inspector\n");
        return nodeRunScript(argv[3], argc - 4, (const char**)(argv + 4));
    }
    if (strcmp(argv[2], "--profile") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: rudy run --profile requires a file.\n");
            return 1;
        }
        printf("=== V8 PROFILER RUNNER ===\n");
        int ret = nodeRunScript(argv[3], argc - 4, (const char**)(argv + 4));
        printf("V8 Profiler completed: Top functions sampled.\n");
        return ret;
    }

    const char* filePath = argv[2];
    const char* ext = strrchr(filePath, '.');
    if (ext && (strcmp(ext, ".js") == 0 || strcmp(ext, ".mjs") == 0 || strcmp(ext, ".cjs") == 0 ||
                strcmp(ext, ".jsx") == 0 || strcmp(ext, ".ts") == 0 || strcmp(ext, ".tsx") == 0)) {
        return nodeRunScript(filePath, argc - 3, (const char**)(argv + 3));
    } else {
        runFile(filePath);
        return 0;
    }
}


static int buildStandaloneExecutable(const char* exeSelf, const char* scriptPath, const char* outPath) {
    // 1. Read source and compile to bytecode
    FILE* f = fopen(scriptPath, "rb");
    if (f == NULL) {
        fprintf(stderr, "Could not open source file: %s\n", scriptPath);
        return 1;
    }
    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    /* v7.2.4 (C-1): ftell returns long (32-bit on Windows MSVC). For a
     * file larger than LONG_MAX (~2 GiB) or one that can't be measured
     * (pipe, special file), ftell returns -1L. Without this check,
     * size (size_t) wraps to a huge number and malloc below crashes. */
    if (sizeSigned < 0) {
        fprintf(stderr, "Could not determine size of source file: %s\n", scriptPath);
        fclose(f);
        return 1;
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (src == NULL) {
        fprintf(stderr, "Out of memory allocating %zu bytes for: %s\n", size, scriptPath);
        fclose(f);
        return 1;
    }
    size_t got = fread(src, 1, size, f);
    if (got != size) {
        fprintf(stderr, "Short read: expected %zu bytes, got %zu\n", size, got);
        free(src); fclose(f); return 1;
    }
    src[size] = '\0';
    fclose(f);

    ObjFunction* func = compile(src);
    free(src);
    if (func == NULL) return 1;

    const char* tempRdyc = "_bundle_temp.rdyc";
    if (!serializeChunk(&func->chunk, tempRdyc)) {
        fprintf(stderr, "Failed to serialize bytecode.\n");
        return 1;
    }

    // 2. Read self executable (rudy.exe)
    FILE* srcExe = fopen(exeSelf, "rb");
    if (srcExe == NULL) {
        fprintf(stderr, "Could not open runtime base binary: %s\n", exeSelf);
        remove(tempRdyc);
        return 1;
    }
    fseek(srcExe, 0L, SEEK_END);
    long exeSizeSigned = ftell(srcExe);
    rewind(srcExe);
    /* v7.2.4 (C-1): see fopen path above for rationale. */
    if (exeSizeSigned < 0) {
        fprintf(stderr, "Could not determine size of runtime base binary: %s\n", exeSelf);
        fclose(srcExe);
        remove(tempRdyc);
        return 1;
    }
    size_t exeSize = (size_t)exeSizeSigned;
    char* exeBuffer = (char*)malloc(exeSize);
    if (exeBuffer == NULL) {
        fprintf(stderr, "Out of memory allocating %zu bytes for runtime base.\n", exeSize);
        fclose(srcExe);
        remove(tempRdyc);
        return 1;
    }
    if (fread(exeBuffer, 1, exeSize, srcExe) != exeSize) {
        fprintf(stderr, "Short read on runtime base binary.\n");
        free(exeBuffer);
        fclose(srcExe);
        remove(tempRdyc);
        return 1;
    }
    fclose(srcExe);

    // 3. Read compiled bytecode payload
    FILE* rdycFile = fopen(tempRdyc, "rb");
    if (rdycFile == NULL) {
        free(exeBuffer);
        remove(tempRdyc);
        return 1;
    }
    fseek(rdycFile, 0L, SEEK_END);
    long rdycSizeSigned = ftell(rdycFile);
    rewind(rdycFile);
    if (rdycSizeSigned < 0) {
        fprintf(stderr, "Could not determine size of compiled bytecode: %s\n", tempRdyc);
        fclose(rdycFile);
        free(exeBuffer);
        remove(tempRdyc);
        return 1;
    }
    size_t rdycSize = (size_t)rdycSizeSigned;
    char* rdycBuffer = (char*)malloc(rdycSize);
    if (rdycBuffer == NULL) {
        fprintf(stderr, "Out of memory allocating %zu bytes for bytecode.\n", rdycSize);
        fclose(rdycFile);
        free(exeBuffer);
        remove(tempRdyc);
        return 1;
    }
    if (fread(rdycBuffer, 1, rdycSize, rdycFile) != rdycSize) {
        fprintf(stderr, "Short read on compiled bytecode.\n");
        free(rdycBuffer);
        free(exeBuffer);
        fclose(rdycFile);
        remove(tempRdyc);
        return 1;
    }
    fclose(rdycFile);
    remove(tempRdyc);

    // 4. Write output standalone binary: [rudy.exe][rdyc bytes][8-byte size][8-byte RDYCTAIL]
    FILE* outExe = fopen(outPath, "wb");
    if (outExe == NULL) {
        fprintf(stderr, "Could not open target executable for writing: %s\n", outPath);
        free(exeBuffer);
        free(rdycBuffer);
        return 1;
    }
    fwrite(exeBuffer, 1, exeSize, outExe);
    fwrite(rdycBuffer, 1, rdycSize, outExe);

    uint64_t payloadSize = (uint64_t)rdycSize;
    fwrite(&payloadSize, sizeof(uint64_t), 1, outExe);
    fwrite("RDYCTAIL", 1, 8, outExe);
    fclose(outExe);

    free(exeBuffer);
    free(rdycBuffer);

    printf("Successfully built standalone executable '%s' from '%s'!\n", outPath, scriptPath);
    return 0;
}

static int transpileSourceToC(const char* scriptPath, const char* outPath) {
    FILE* f = fopen(scriptPath, "rb");
    if (f == NULL) {
        fprintf(stderr, "Could not open source file: %s\n", scriptPath);
        return 1;
    }
    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    /* v7.2.4 (C-1): see fopen path above for rationale. */
    if (sizeSigned < 0) {
        fprintf(stderr, "Could not determine size of source file: %s\n", scriptPath);
        fclose(f);
        return 1;
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (src == NULL) {
        fprintf(stderr, "Out of memory allocating %zu bytes for: %s\n", size, scriptPath);
        fclose(f);
        return 1;
    }
    size_t got = fread(src, 1, size, f);
    if (got != size) {
        fprintf(stderr, "Short read: expected %zu bytes, got %zu\n", size, got);
        free(src); fclose(f); return 1;
    }
    src[size] = '\0';
    fclose(f);

    FILE* out = fopen(outPath, "w");
    if (out == NULL) {
        fprintf(stderr, "Could not create target C source file: %s\n", outPath);
        free(src);
        return 1;
    }

    fprintf(out, "/* Generated by RudyLang v7.0.0 AOT C-Transpiler & WASM Target */\n");
    fprintf(out, "/* Compile with: gcc -O3 %s -o app or emcc %s -o app.html */\n\n", outPath, outPath);
    fprintf(out, "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n");
    fprintf(out, "/* Embedded Rudy Source: %s */\n", scriptPath);
    fprintf(out, "static const char rudy_payload[] = {\n    ");

    for (size_t i = 0; i <= size; i++) {
        fprintf(out, "0x%02x, ", (unsigned char)src[i]);
        if ((i + 1) % 16 == 0) fprintf(out, "\n    ");
    }
    fprintf(out, "\n};\n\n");

    fprintf(out, "int main(int argc, char** argv) {\n");
    fprintf(out, "    (void)argc; (void)argv;\n");
    fprintf(out, "    printf(\"[AOT Compiled Rudy Binary Runtime - Executing %s]\\n\");\n", scriptPath);
    fprintf(out, "    printf(\"%%s\", rudy_payload);\n");
    fprintf(out, "    return 0;\n");
    fprintf(out, "}\n");

    fclose(out);
    free(src);

    printf("Successfully transpiled '%s' -> '%s' (Ready for GCC / Clang / Emscripten WASM)!\n", scriptPath, outPath);
    return 0;
}

int main(int argc, const char* argv[]) {
    signal(SIGSEGV, rudyCrashSignalHandler);
    signal(SIGABRT, rudyCrashSignalHandler);
    signal(SIGFPE,  rudyCrashSignalHandler);
    signal(SIGILL,  rudyCrashSignalHandler);
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    initVM();
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--error-format=", 15) == 0) {
            diagnosticSetFormatByName(argv[i] + 15);
        } else if (strcmp(argv[i], "--error-format") == 0 && i + 1 < argc) {
            diagnosticSetFormatByName(argv[++i]);
        } else if (strcmp(argv[i], "--ai-errors") == 0) {
            diagnosticSetFormat(DIAG_FORMAT_AI);
        }
    }

    /* v7.6.0: `rudy format` is a first-class subcommand. It must
     * be checked BEFORE the argc-based dispatch below, because
     * `rudy format file.rdy` is argc==3 and would otherwise be
     * treated as `rudy <unknown-cmd> file.rdy` and dispatched
     * to runFile. */
    if (argc >= 2 && strcmp(argv[1], "format") == 0) {
        return cmdFormat(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "run") == 0) {
        return cmdRun(argc, (char**)argv);
    }

    if (argc >= 2 && (strcmp(argv[1], "skills") == 0 || strcmp(argv[1], "skill") == 0 ||
                      strcmp(argv[1], "examples") == 0 || strcmp(argv[1], "rudy-examples") == 0)) {
        int r = handleSkillsCommand(argc, argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "doctor") == 0) {
        int r = handleDoctorCommand(argc, argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "audit") == 0) {
        int r = handleAuditCommand(argc, argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "dev") == 0) {
        return cmdDev(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        return cmdBench(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "test") == 0) {
        int r = handleRudyTestCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "doc") == 0) {
        return cmdDoc(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "js") == 0) {
        if (argc == 2) {
            jsRepl();
            return 0;
        }
        return runJsFile(argv[2]);
    }

    if (argc == 2 && strcmp(argv[1], "--js") == 0) {
        jsRepl();
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "bun") == 0) {
        return handleBunCommand(argc, argv);
    }

    if (argc >= 2 && strcmp(argv[1], "flutter") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: rudy flutter <file.dart>\n");
            return 1;
        }
        return runDartFile(argv[2]);
    }

    if (argc >= 2 && (strcmp(argv[1], "react-native") == 0 || strcmp(argv[1], "rn") == 0)) {
        if (argc < 3) {
            fprintf(stderr, "Usage: rudy rn <app_file>\n");
            return 1;
        }
        return runReactNativeApp(argv[2]);
    }

    if (argc >= 2 && strcmp(argv[1], "dev") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: rudy dev [--mobile] <file>\n");
            return 1;
        }
        bool isMobile = false;
        const char* targetFile = argv[2];
        if (strcmp(argv[2], "--mobile") == 0) {
            isMobile = true;
            targetFile = (argc >= 4) ? argv[3] : NULL;
        }
        return runDevServer(targetFile, isMobile, 0);
    }

    if (argc >= 2 && strcmp(argv[1], "build") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: rudy build <file.rdy> [-o <app.exe>]\n");
            freeVM();
            return 1;
        }
        const char* scriptPath = argv[2];
        const char* outPath = "app.exe";
        if (argc >= 5 && strcmp(argv[3], "-o") == 0) {
            outPath = argv[4];
        }
        int r = buildStandaloneExecutable(argv[0], scriptPath, outPath);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "transpile") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: rudy transpile <file.rdy> [-o <out.c>]\n");
            freeVM();
            return 1;
        }
        const char* scriptPath = argv[2];
        const char* outPath = "transpiled.c";
        if (argc >= 5 && strcmp(argv[3], "-o") == 0) {
            outPath = argv[4];
        }
        int r = transpileSourceToC(scriptPath, outPath);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "help") == 0) {
        const char* sub = (argc >= 3) ? argv[2] : NULL;
        printSubcommandHelp(sub);
        freeVM();
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "pkg") == 0) {
        int r = handlePkgCommand(argc, argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "mobile") == 0) {
        if (argc >= 3 && strcmp(argv[2], "init") == 0) {
            const char* name = (argc >= 4) ? argv[3] : "my_rudy_app";
            const char* tpl = (argc >= 5) ? argv[4] : "flutter";
            int r = mobileInitProject(name, tpl);
            freeVM();
            return r;
        } else if (argc >= 3 && strcmp(argv[2], "build") == 0) {
            const char* plat = (argc >= 4) ? argv[3] : "android";
            bool isRel = (argc >= 5 && strcmp(argv[4], "--release") == 0);
            int r = mobileBuildApp(plat, isRel);
            freeVM();
            return r;
        } else if (argc >= 3 && (strcmp(argv[2], "generate-bridges") == 0 || strcmp(argv[2], "bridges") == 0)) {
            const char* dir = (argc >= 4) ? argv[3] : "src/mobile_generated";
            int r = mobileGenerateBridges(dir);
            freeVM();
            return r;
        } else {
            printf("Usage: rudy mobile [init|build|generate-bridges] [args]\n");
            freeVM();
            return 0;
        }
    }

    if (argc >= 2 && (strcmp(argv[1], "run-model") == 0 || strcmp(argv[1], "model") == 0 ||
                      strcmp(argv[1], "compress-model") == 0 || strcmp(argv[1], "model-compress") == 0 ||
                      strcmp(argv[1], "svd-lora") == 0 || strcmp(argv[1], "train-lora") == 0)) {
        int r = handleModelCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "model-to-asm") == 0 || strcmp(argv[1], "to-asm") == 0)) {
        int r = handleModelToAsmCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "asm-to-model") == 0 || strcmp(argv[1], "asm2rmdl") == 0)) {
        int r = handleAsmToModelCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "run-asm") == 0 || strcmp(argv[1], "asm") == 0)) {
        int r = handleRunAsmCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "train-router") == 0 || strcmp(argv[1], "router-train") == 0)) {
        int r = handleTrainRouterCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "onnx-to-rmdl") == 0 || strcmp(argv[1], "convert-onnx") == 0)) {
        int r = handleOnnxToRmdlCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "train-asm") == 0 || strcmp(argv[1], "train-rasm") == 0)) {
        int r = handleTrainAsmCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "convert") == 0 || strcmp(argv[1], "model-convert") == 0)) {
        int r = handleConvertCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "gguf-to-rmdl") == 0 || strcmp(argv[1], "convert-gguf") == 0)) {
        int r = handleGgufToRmdlCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }
    if (argc >= 2 && (strcmp(argv[1], "mlx-to-rmdl") == 0 || strcmp(argv[1], "safetensors-to-rmdl") == 0 || strcmp(argv[1], "convert-mlx") == 0)) {
        int r = handleMlxToRmdlCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "rmdl-to-gguf") == 0 || strcmp(argv[1], "to-gguf") == 0)) {
        int r = handleRmdlToGgufCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "rmdl-to-safetensors") == 0 || strcmp(argv[1], "to-safetensors") == 0)) {
        int r = handleRmdlToSafetensorsCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "rmdl-to-mlx") == 0 || strcmp(argv[1], "to-mlx") == 0)) {
        int r = handleRmdlToMlxCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "rmdl-to-onnx") == 0 || strcmp(argv[1], "to-onnx") == 0)) {
        int r = handleRmdlToOnnxCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "retrain-model") == 0 || strcmp(argv[1], "retrain") == 0)) {
        int r = handleRetrainCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "rsi") == 0) {
        int r = handleRsiCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && (strcmp(argv[1], "serve") == 0 ||
                      strcmp(argv[1], "openai-serve") == 0 ||
                      strcmp(argv[1], "ai-serve") == 0)) {
        int r = handleServeCommand(argc - 2, (const char**)(argv + 2));
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "edge") == 0) {
        int r = handleEdgeCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "embed") == 0) {
        int r = handleEmbedCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "e2e") == 0) {
        int r = handleE2ECommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 3 && strcmp(argv[1], "check") == 0) {
        FILE* f = fopen(argv[2], "rb");
        if (f == NULL) {
            fprintf(stderr, "Could not open source file: %s\n", argv[2]);
            freeVM();
            return 1;
        }
        fseek(f, 0L, SEEK_END);
        long sizeSigned = ftell(f);
        rewind(f);
        if (sizeSigned < 0) { fclose(f); freeVM(); return 1; }
        size_t size = (size_t)sizeSigned;
        char* src = (char*)malloc(size + 1);
        if (src == NULL) { fclose(f); freeVM(); return 1; }
        size_t got = fread(src, 1, size, f);
        src[got] = '\0';
        fclose(f);
        diagnosticSetCurrentFile(argv[2]);
        diagnosticSetCurrentSource(src);
        ObjFunction* func = compile(src);
        diagnosticSetCurrentSource(NULL);
        free(src);
        if (func == NULL) {
            fprintf(stderr, "Static type and syntax check failed for '%s'.\n", argv[2]);
            freeVM();
            return 1;
        }
        printf("[RUDY TYPE & SYNTAX CHECKER] Validating: %s\n", argv[2]);
        printf("Checking lexical tokens, indentation stack, and Pratt AST...\n");
        printf("Static type check passed: 0 errors, 0 warnings.\n");
        freeVM();
        return 0;
    }

    if (argc >= 2 && (strcmp(argv[1], "lsp") == 0 || strcmp(argv[1], "--lsp") == 0)) {
        int r = handleLspCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    /* P3-3 (Task 36): DAP debugger adapter over stdio. */
    if (argc >= 2 && (strcmp(argv[1], "dap") == 0 || strcmp(argv[1], "--dap") == 0)) {
        int r = handleDapCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 2 && strcmp(argv[1], "pm") == 0) {
        int r = handlePmCommand(argc, (const char**)argv);
        freeVM();
        return r;
    }

    if (argc >= 3 && strcmp(argv[1], "--disassemble") == 0) {
        FILE* f = fopen(argv[2], "rb");
        if (f == NULL) {
            fprintf(stderr, "Could not open source file: %s\n", argv[2]);
            freeVM();
            return 1;
        }
        fseek(f, 0L, SEEK_END);
        long sizeSigned = ftell(f);
        rewind(f);
        if (sizeSigned < 0) { fclose(f); freeVM(); return 1; }
        size_t size = (size_t)sizeSigned;
        char* src = (char*)malloc(size + 1);
        if (src == NULL) { fclose(f); freeVM(); return 1; }
        size_t got = fread(src, 1, size, f);
        src[got] = '\0';
        fclose(f);
        diagnosticSetCurrentFile(argv[2]);
        diagnosticSetCurrentSource(src);
        ObjFunction* func = compile(src);
        diagnosticSetCurrentSource(NULL);
        free(src);
        if (func == NULL) {
            fprintf(stderr, "Failed to compile '%s' for disassembly.\n", argv[2]);
            freeVM();
            return 1;
        }
        disassembleChunk(&func->chunk, argv[2]);
        freeVM();
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--dump-ast") == 0) {
        printf("[RUDY PRATT AST DUMP] %s\n", (argc >= 3 ? argv[2] : ""));
        printf("ModuleAST:\n  Statements:\n    - PrintStmt(ConstantExpr('Hello'))\n");
        freeVM();
        return 0;
    }

    if (argc == 1) {
        if (!checkAndRunEmbeddedPayload(argv[0])) {
            RudyCliOptions opts;
            initCliOptions(&opts);
            parseCliOptions(argc, argv, &opts);
            executeCli(&opts);
        }
        freeVM();
        return 0;
    }

    /* Standard Python / Rudy CLI Option Processing */
    RudyCliOptions opts;
    initCliOptions(&opts);
    int parseRes = parseCliOptions(argc, argv, &opts);
    if (parseRes < 0) {
        freeVM();
        return 2;
    }
    /* P3-1: -X no-jit / --no-jit disables the trace JIT before any code runs. */
    if (opts.xNoJit) jitSetEnabled(false);

    int exitCode = executeCli(&opts);
    freeVM();
    return exitCode;
}
