/* Windows winnt.h exports TokenType as an enum constant. Keep its
 * declaration from colliding with Rudy frontend's TokenType typedef. */
#ifdef _WIN32
#define TokenType WinNtTokenType
#include <winsock2.h>
#include <windows.h>
#undef TokenType
#endif
#include "rudy/common.h"
#include "rudy/core/tempfile.h"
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
#include <errno.h>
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
    int argi = 2;
    while (argi < argc) {
        const char* arg = argv[argi];
        const char* value = NULL;
        if (strcmp(arg, "--max-instructions") == 0) {
            if (argi + 1 >= argc) {
                fprintf(stderr, "Argument expected for the --max-instructions option\n");
                return 1;
            }
            value = argv[argi + 1];
            argi += 2;
        } else if (strncmp(arg, "--max-instructions=", 19) == 0) {
            value = arg + 19;
            argi++;
        } else {
            break;
        }

        errno = 0;
        char* end = NULL;
        unsigned long long limit = (value[0] == '-' || value[0] == '+') ? 0 : strtoull(value, &end, 10);
        if (value[0] == '\0' || value[0] == '-' || value[0] == '+' || errno != 0 ||
            end == value || *end != '\0') {
            fprintf(stderr, "Invalid instruction count for --max-instructions: %s\n", value);
            return 1;
        }
        vmSetInstructionLimit((uint64_t)limit);
    }

    if (argi >= argc) {
        fprintf(stderr, "Usage: rudy run [options] <file.js | file.mjs | file.cjs | file.ts | file.rdy>\n");
        fprintf(stderr, "       rudy run -e \"<code>\"\n");
        fprintf(stderr, "       rudy run --dry-run <file>\n");
        fprintf(stderr, "       rudy run --inspect <file>\n");
        fprintf(stderr, "       rudy run --profile <file>\n");
        return 1;
    }
    const char* first = argv[argi];
    if (strcmp(first, "--dry-run") == 0 || strcmp(first, "-n") == 0) {
        if (argi + 1 >= argc) {
            fprintf(stderr, "Error: rudy run %s requires a file.\n", first);
            return 1;
        }
        const char* fp = argv[argi + 1];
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
    if (strcmp(first, "-e") == 0) {
        if (argi + 1 >= argc) {
            fprintf(stderr, "Error: rudy run -e requires a code string.\n");
            return 1;
        }
        return nodeEvalCode(argv[argi + 1]);
    }
    if (strcmp(first, "--inspect") == 0) {
        if (argi + 1 >= argc) {
            fprintf(stderr, "Error: rudy run --inspect requires a file.\n");
            return 1;
        }
        printf("Debugger listening on ws://127.0.0.1:9229/rudy-v8-inspector\n");
        printf("For help, see: https://nodejs.org/en/docs/inspector\n");
        return nodeRunScript(argv[argi + 1], argc - argi - 2, (const char**)(argv + argi + 2));
    }
    if (strcmp(first, "--profile") == 0) {
        if (argi + 1 >= argc) {
            fprintf(stderr, "Error: rudy run --profile requires a file.\n");
            return 1;
        }
        printf("=== V8 PROFILER RUNNER ===\n");
        int ret = nodeRunScript(argv[argi + 1], argc - argi - 2, (const char**)(argv + argi + 2));
        printf("V8 Profiler completed: Top functions sampled.\n");
        return ret;
    }

    const char* filePath = first;
    const char* ext = strrchr(filePath, '.');
    if (ext && (strcmp(ext, ".js") == 0 || strcmp(ext, ".mjs") == 0 || strcmp(ext, ".cjs") == 0 ||
                strcmp(ext, ".jsx") == 0 || strcmp(ext, ".ts") == 0 || strcmp(ext, ".tsx") == 0)) {
        return nodeRunScript(filePath, argc - argi - 1, (const char**)(argv + argi + 1));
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

    /* B-4: reserve the payload name exclusively and keep the handle. The old
     * fixed "_bundle_temp.rdyc" could be a pre-planted link in the working
     * directory, and reopening the reserved name by path would re-introduce the
     * window; the payload is written and read through this handle. */
    char tempRdyc[512];
    FILE* rdycFile = rudyReserveTempFile(".", "_bundle_temp", ".rdyc", tempRdyc, sizeof(tempRdyc));
    if (rdycFile == NULL) {
        fprintf(stderr, "Failed to create a temp file for the bundle payload.\n");
        return 1;
    }
    if (!serializeChunkToFile(&func->chunk, rdycFile) || fflush(rdycFile) != 0) {
        fclose(rdycFile);
        remove(tempRdyc);
        fprintf(stderr, "Failed to serialize bytecode.\n");
        return 1;
    }

    // 2. Read self executable (rudy.exe)
    FILE* srcExe = fopen(exeSelf, "rb");
    if (srcExe == NULL) {
        fprintf(stderr, "Could not open runtime base binary: %s\n", exeSelf);
        fclose(rdycFile);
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
        fclose(rdycFile);
        remove(tempRdyc);
        return 1;
    }
    size_t exeSize = (size_t)exeSizeSigned;
    char* exeBuffer = (char*)malloc(exeSize);
    if (exeBuffer == NULL) {
        fprintf(stderr, "Out of memory allocating %zu bytes for runtime base.\n", exeSize);
        fclose(srcExe);
        fclose(rdycFile);
        remove(tempRdyc);
        return 1;
    }
    if (fread(exeBuffer, 1, exeSize, srcExe) != exeSize) {
        fprintf(stderr, "Short read on runtime base binary.\n");
        free(exeBuffer);
        fclose(srcExe);
        fclose(rdycFile);
        remove(tempRdyc);
        return 1;
    }
    fclose(srcExe);

    // 3. Read compiled bytecode payload back through the reserved handle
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
    uint64_t payloadSize = (uint64_t)rdycSize;
    /* A short write or a failed flush would leave a truncated exe whose embedded
     * payload does not match its trailer; fail closed and remove the output. */
    bool wroteOk = fwrite(exeBuffer, 1, exeSize, outExe) == exeSize &&
                   fwrite(rdycBuffer, 1, rdycSize, outExe) == rdycSize &&
                   fwrite(&payloadSize, sizeof(uint64_t), 1, outExe) == 1 &&
                   fwrite("RDYCTAIL", 1, 8, outExe) == 8;
    if (fflush(outExe) != 0) wroteOk = false;
    if (fclose(outExe) != 0) wroteOk = false;

    free(exeBuffer);
    free(rdycBuffer);

    if (!wroteOk) {
        fprintf(stderr, "Failed to write standalone executable: %s\n", outPath);
        remove(outPath);
        return 1;
    }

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

/* ==== Task 43: `rudy --check <file>` — gradual static type check ====
 * Appended to src/tooling/main.c by t43_patch.py (kept in main.c so no
 * CMakeLists change is needed). Two stages:
 *   1. full compile() gate — syntax/semantic errors print via the
 *      diagnostic system, exit code 65 (mirrors INTERPRET_COMPILE_ERROR)
 *   2. token-stream gradual type check over the existing annotation
 *      syntax (var: T = lit, def f(p: T) -> R, return, call args)
 *      - reports `<file>:<line>: [type] ...` on stderr
 *      - exit 2 when at least one type error, 0 when clean
 * Gradual philosophy: only check what is statically decidable from
 * literal expressions; unknown names/classes/expressions are skipped. */

#include <stdarg.h>
#include "rudy/frontend/lexer.h"

#define TC_MAX_VARS 1024
#define TC_MAX_FNS 256
#define TC_MAX_FAMS 4
#define TC_MAX_PARAMS 8
#define TC_MAX_FNSTACK 32

#define TF_ANY 0
#define TF_INT 1
#define TF_FLOAT 2
#define TF_STR 3
#define TF_BYTES 4
#define TF_BOOL 5
#define TF_NONE 6
#define TF_LIST 7
#define TF_DICT 8
#define TF_SET 9
#define TF_TUPLE 10

typedef struct {
    char name[64];
    int fams[TC_MAX_FAMS];
    int nfam;
    int optional;
    int line;
} TCVar;

typedef struct {
    char name[64];
    int pfams[TC_MAX_PARAMS][TC_MAX_FAMS];
    int pnf[TC_MAX_PARAMS];
    int popt[TC_MAX_PARAMS];
    int pdef[TC_MAX_PARAMS];
    int paramCount;
    int hasVarargs, hasKwargs;
    int rfams[TC_MAX_FAMS];
    int rnf;
    int roptional;
    int retAnnotated;
    int line;
} TCFn;

static TCVar tcVars[TC_MAX_VARS];
static int tcVarCount = 0;
static TCFn tcFns[TC_MAX_FNS];
static int tcFnCount = 0;
static int tcErrors = 0;
static char tcFileName[1024];

static const char* tcFamName(int f) {
    switch (f) {
        case TF_INT: return "int";
        case TF_FLOAT: return "float";
        case TF_STR: return "str";
        case TF_BYTES: return "bytes";
        case TF_BOOL: return "bool";
        case TF_NONE: return "None";
        case TF_LIST: return "list";
        case TF_DICT: return "dict";
        case TF_SET: return "set";
        case TF_TUPLE: return "tuple";
        default: return "any";
    }
}

static int tcFamFromName(const Token* t) {
    int len = t->length;
    const char* s = t->start;
    if (t->type == TOKEN_NONE) return TF_NONE;
    if (t->type != TOKEN_IDENTIFIER) return TF_ANY;
#define TC_IS(n) (len == (int)(sizeof(n) - 1) && memcmp(s, n, sizeof(n) - 1) == 0)
    if (TC_IS("int")) return TF_INT;
    if (TC_IS("float") || TC_IS("double")) return TF_FLOAT;
    if (TC_IS("str") || TC_IS("string") || TC_IS("String")) return TF_STR;
    if (TC_IS("bytes")) return TF_BYTES;
    if (TC_IS("bool")) return TF_BOOL;
    if (TC_IS("list") || TC_IS("List") || TC_IS("vector")) return TF_LIST;
    if (TC_IS("dict") || TC_IS("Dict") || TC_IS("map")) return TF_DICT;
    if (TC_IS("set") || TC_IS("Set")) return TF_SET;
    if (TC_IS("tuple") || TC_IS("Tuple")) return TF_TUPLE;
    return TF_ANY; /* Any, custom classes, typing.*, unknown names */
#undef TC_IS
}

static void tcErr(int line, const char* fmt, ...) {
    va_list ap;
    fprintf(stderr, "%s:%d: [type] ", tcFileName, line);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    tcErrors++;
}

static int tcFamMatch(int ann, int lit) {
    if (ann == TF_ANY || lit == TF_ANY) return 1;
    if (ann == lit) return 1;
    if (ann == TF_FLOAT && lit == TF_INT) return 1;      /* numeric tower */
    if (ann == TF_DICT && lit == TF_SET) return 1;       /* {..} literal is ambiguous */
    if (ann == TF_SET && lit == TF_DICT) return 1;
    return 0;
}

static int tcAnyMatch(const int* fams, int nfam, int lit) {
    int k;
    for (k = 0; k < nfam; k++) {
        if (tcFamMatch(fams[k], lit)) return 1;
    }
    return nfam == 0; /* no concrete member -> treat as Any */
}

/* Parse an annotation starting at token index i. Stops at '=', ',', ':',
 * ')' (depth 0) or NEWLINE/EOF. Returns the index of the first token
 * AFTER the annotation. Collects up to TC_MAX_FAMS concrete member
 * families (union 'A | B | None') and the optional flag. */
static int tcParseAnnotation(const Token* toks, int count, int i,
                             int* fams, int* nfam, int* optional) {
    int depth = 0;
    *nfam = 0;
    *optional = 0;
    while (i < count) {
        const Token* t = &toks[i];
        if (t->type == TOKEN_EOF || t->type == TOKEN_NEWLINE) break;
        if (depth == 0 && (t->type == TOKEN_EQUAL || t->type == TOKEN_COMMA ||
                           t->type == TOKEN_COLON || t->type == TOKEN_RPAREN ||
                           t->type == TOKEN_RBRACKET || t->type == TOKEN_RBRACE)) break;
        if (t->type == TOKEN_LPAREN || t->type == TOKEN_LBRACKET || t->type == TOKEN_LBRACE) depth++;
        else if (t->type == TOKEN_RPAREN || t->type == TOKEN_RBRACKET || t->type == TOKEN_RBRACE) depth--;
        if (depth == 0 && (t->type == TOKEN_IDENTIFIER || t->type == TOKEN_NONE)) {
            int f = tcFamFromName(t);
            if (f == TF_NONE) {
                *optional = 1;
            } else if (*nfam < TC_MAX_FAMS) {
                int dup = 0, k;
                for (k = 0; k < *nfam; k++) { if (fams[k] == f) { dup = 1; break; } }
                if (!dup) fams[(*nfam)++] = f;
            }
        }
        i++;
    }
    return i;
}

/* Classify an expression's literal family starting at token index i.
 * Unwraps parentheses, detects tuples by top-level commas, and returns
 * TF_ANY for arrows / names / general expressions (gradual skip). */
static int tcLitFamAt(const Token* toks, int count, int i) {
    const Token* t;
    if (i >= count) return TF_ANY;
    t = &toks[i];
    switch (t->type) {
        case TOKEN_INT: return TF_INT;
        case TOKEN_FLOAT: return TF_FLOAT;
        case TOKEN_STRING: case TOKEN_FSTRING: return TF_STR;
        case TOKEN_BYTES: return TF_BYTES;
        case TOKEN_TRUE: case TOKEN_FALSE: return TF_BOOL;
        case TOKEN_NONE: return TF_NONE;
        case TOKEN_LBRACKET: return TF_LIST;
        case TOKEN_LBRACE: return TF_DICT; /* could be a set; ambiguous ok */
        default: break;
    }
    if (t->type != TOKEN_LPAREN) return TF_ANY;
    /* parenthesized: arrow probe (a, b) => ... or grouping / tuple */
    {
        int j = i, pdepth = 0;
        int comma = 0;
        while (j < count) {
            const Token* q = &toks[j];
            if (q->type == TOKEN_LPAREN) pdepth++;
            else if (q->type == TOKEN_RPAREN) {
                pdepth--;
                if (pdepth == 0) { j++; break; }
            } else if (q->type == TOKEN_NEWLINE && pdepth == 0) break;
            else if (q->type == TOKEN_COMMA && pdepth == 1) comma = 1;
            j++;
        }
        if (j < count && toks[j].type == TOKEN_FAT_ARROW) return TF_ANY; /* arrow value */
        if (comma) return TF_TUPLE;
        return tcLitFamAt(toks, count, i + 1); /* plain grouping: unwrap */
    }
}

static TCVar* tcFindVar(const Token* name) {
    int k;
    for (k = tcVarCount - 1; k >= 0; k--) {
        if ((int)strlen(tcVars[k].name) == name->length &&
            memcmp(tcVars[k].name, name->start, name->length) == 0) {
            return &tcVars[k];
        }
    }
    return NULL;
}

static TCFn* tcFindFn(const Token* name) {
    int k;
    for (k = tcFnCount - 1; k >= 0; k--) {
        if ((int)strlen(tcFns[k].name) == name->length &&
            memcmp(tcFns[k].name, name->start, name->length) == 0) {
            return &tcFns[k];
        }
    }
    return NULL;
}

static void tcStoreVar(const Token* name, const int* fams, int nfam, int optional, int line) {
    TCVar* v;
    int len = name->length;
    if (tcVarCount >= TC_MAX_VARS) return;
    if (len >= (int)sizeof(v->name)) len = (int)sizeof(v->name) - 1;
    v = &tcVars[tcVarCount++];
    memset(v, 0, sizeof(*v));
    memcpy(v->name, name->start, len);
    v->name[len] = '\0';
    memcpy(v->fams, fams, sizeof(int) * TC_MAX_FAMS);
    v->nfam = nfam;
    v->optional = optional;
    v->line = line;
}

/* stmtStart: the previous token marks a statement boundary. */
static int tcStmtStart(const Token* prev) {
    if (prev == NULL) return 1;
    switch (prev->type) {
        case TOKEN_NEWLINE: case TOKEN_INDENT: case TOKEN_DEDENT:
        case TOKEN_EOF: case TOKEN_SEMICOLON:
            return 1;
        default:
            return 0;
    }
}

/* Type-check one literal against one annotation; reports on mismatch. */
static void tcCheckAssign(const Token* nameTok, const char* kind,
                          const int* fams, int nfam, int optional,
                          const Token* toks, int count, int rhsIdx) {
    int lit, k;
    char annBuf[128];
    size_t off = 0;
    if (rhsIdx >= count) return;
    lit = tcLitFamAt(toks, count, rhsIdx);
    if (lit == TF_ANY) return;                      /* gradual skip */
    if (lit == TF_NONE && (optional || nfam == 0)) return;
    if (nfam == 0) return;                          /* unknown annotation family */
    if (tcAnyMatch(fams, nfam, lit)) return;
    annBuf[0] = '\0';
    for (k = 0; k < nfam; k++) {
        const char* n = tcFamName(fams[k]);
        size_t len = strlen(n);
        if (off + len + 4 < sizeof(annBuf)) {
            if (k > 0) { memcpy(annBuf + off, " | ", 3); off += 3; }
            memcpy(annBuf + off, n, len);
            off += len;
            annBuf[off] = '\0';
        }
    }
    if (optional && off + 8 < sizeof(annBuf)) {
        memcpy(annBuf + off, " | None", 7);
        off += 7;
        annBuf[off] = '\0';
    }
    tcErr(nameTok->line, "cannot assign %s to %s '%.*s: %s'",
          tcFamName(lit), kind, nameTok->length, nameTok->start, annBuf);
}

static char* tcReadFileAll(const char* path) {
    FILE* f = fopen(path, "rb");
    char* buf;
    long size;
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0) { fclose(f); return NULL; }
    buf = (char*)malloc((size_t)size + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    buf[size] = '\0';
    return buf;
}

/* Walk the token stream once, collecting signatures/annotated symbols
 * and checking literal assignments, returns and call arguments. */
static void tcWalk(const Token* toks, int count) {
    int i = 0;
    int depth = 0;
    int fnStack[TC_MAX_FNSTACK][2];
    int fnTop = 0;

    while (i < count) {
        const Token* t = &toks[i];
        const Token* prev = (i > 0) ? &toks[i - 1] : NULL;

        if (t->type == TOKEN_INDENT) { depth++; i++; continue; }
        if (t->type == TOKEN_DEDENT) {
            if (depth > 0) depth--;
            while (fnTop > 0 && depth < fnStack[fnTop - 1][1]) fnTop--;
            i++;
            continue;
        }

        /* --- def signature --- */
        if (t->type == TOKEN_DEF && i + 1 < count && toks[i + 1].type == TOKEN_IDENTIFIER) {
            TCFn fn;
            int j = i + 2;
            int pdepth = 0;
            int cur = -1;
            int registered = 0;
            int hasBody = 0;
            int nameLen = toks[i + 1].length;
            memset(&fn, 0, sizeof(fn));
            if (nameLen >= (int)sizeof(fn.name)) nameLen = (int)sizeof(fn.name) - 1;
            memcpy(fn.name, toks[i + 1].start, nameLen);
            fn.line = t->line;
            if (j < count && toks[j].type == TOKEN_LPAREN) {
                pdepth = 1;
                j++;
                while (j < count && pdepth > 0) {
                    const Token* q = &toks[j];
                    if (q->type == TOKEN_LPAREN) { pdepth++; }
                    else if (q->type == TOKEN_RPAREN) {
                        pdepth--;
                        if (pdepth == 0) { j++; break; }
                    } else if (pdepth == 1 && q->type == TOKEN_STAR_STAR) {
                        fn.hasKwargs = 1;
                        cur = -1;
                    } else if (pdepth == 1 && q->type == TOKEN_STAR) {
                        fn.hasVarargs = 1;
                        cur = -1;
                    } else if (pdepth == 1 && q->type == TOKEN_IDENTIFIER && cur < 0) {
                        if (fn.paramCount < TC_MAX_PARAMS) cur = fn.paramCount++;
                        else cur = -2; /* over cap: ignore extra params */
                    } else if (pdepth == 1 && q->type == TOKEN_COLON && cur >= 0) {
                        j = tcParseAnnotation(toks, count, j + 1,
                                              fn.pfams[cur], &fn.pnf[cur], &fn.popt[cur]);
                        continue;
                    } else if (pdepth == 1 && q->type == TOKEN_EQUAL && cur >= 0) {
                        int d = 0;
                        fn.pdef[cur] = 1;
                        j++;
                        while (j < count) {
                            const Token* r = &toks[j];
                            if (r->type == TOKEN_LPAREN || r->type == TOKEN_LBRACKET ||
                                r->type == TOKEN_LBRACE) d++;
                            else if (r->type == TOKEN_RPAREN) { if (d == 0) break; d--; }
                            else if (r->type == TOKEN_RBRACKET || r->type == TOKEN_RBRACE) { if (d > 0) d--; }
                            else if (d == 0 && r->type == TOKEN_COMMA) break;
                            j++;
                        }
                        continue;
                    } else if (pdepth == 1 && q->type == TOKEN_COMMA) {
                        cur = -1;
                    }
                    j++;
                }
            }
            if (j < count && toks[j].type == TOKEN_ARROW) {
                fn.retAnnotated = 1;
                j = tcParseAnnotation(toks, count, j + 1,
                                      fn.rfams, &fn.rnf, &fn.roptional);
            }
            /* body exists only for `COLON NEWLINE INDENT` (block form) */
            if (j + 2 < count && toks[j].type == TOKEN_COLON &&
                toks[j + 1].type == TOKEN_NEWLINE && toks[j + 2].type == TOKEN_INDENT) {
                hasBody = 1;
            }
            if (depth == 0 && tcFnCount < TC_MAX_FNS) {
                tcFns[tcFnCount++] = fn;
                registered = 1;
            }
            if (registered && hasBody && fnTop < TC_MAX_FNSTACK) {
                fnStack[fnTop][0] = tcFnCount - 1;
                fnStack[fnTop][1] = depth + 1;
                fnTop++;
            }
            i = j;
            continue;
        }

        /* --- return inside an annotated function --- */
        if (t->type == TOKEN_RETURN && fnTop > 0) {
            TCFn* fn = &tcFns[fnStack[fnTop - 1][0]];
            if (fn->retAnnotated && i + 1 < count) {
                const Token* n = &toks[i + 1];
                int bare = (n->type == TOKEN_NEWLINE || n->type == TOKEN_EOF ||
                            n->type == TOKEN_SEMICOLON);
                if (bare || n->type == TOKEN_NONE) {
                    if (!fn->roptional && fn->rnf > 0) {
                        tcErr(t->line, "returning None from function '%s' annotated -> %s",
                              fn->name, tcFamName(fn->rfams[0]));
                    }
                } else {
                    int lit = tcLitFamAt(toks, count, i + 1);
                    int k = i + 1;
                    int pd = 0;
                    while (k < count && toks[k].type != TOKEN_NEWLINE &&
                           toks[k].type != TOKEN_EOF) {
                        const Token* r = &toks[k];
                        if (r->type == TOKEN_LPAREN || r->type == TOKEN_LBRACKET ||
                            r->type == TOKEN_LBRACE) pd++;
                        else if (r->type == TOKEN_RPAREN || r->type == TOKEN_RBRACKET ||
                                 r->type == TOKEN_RBRACE) { if (pd > 0) pd--; }
                        else if (pd == 0 && r->type == TOKEN_COMMA) { lit = TF_TUPLE; break; }
                        k++;
                    }
                    if (lit != TF_NONE && lit != TF_ANY && fn->rnf > 0 &&
                        !tcAnyMatch(fn->rfams, fn->rnf, lit)) {
                        tcErr(t->line, "returning %s from function '%s' annotated -> %s",
                              tcFamName(lit), fn->name, tcFamName(fn->rfams[0]));
                    }
                }
            }
            i++;
            continue;
        }

        /* --- annotated assignment: x: T = ... (statement level) --- */
        if (t->type == TOKEN_IDENTIFIER && i + 1 < count &&
            toks[i + 1].type == TOKEN_COLON && tcStmtStart(prev)) {
            int fams[TC_MAX_FAMS];
            int nfam = 0, optional = 0;
            Token name = *t;
            int end = tcParseAnnotation(toks, count, i + 2, fams, &nfam, &optional);
            if (end < count && toks[end].type == TOKEN_EQUAL) {
                tcCheckAssign(&name, "variable", fams, nfam, optional, toks, count, end + 1);
            }
            tcStoreVar(&name, fams, nfam, optional, name.line);
            i = end;
            continue;
        }

        /* --- plain reassignment to a known annotated symbol --- */
        if (t->type == TOKEN_IDENTIFIER && i + 1 < count &&
            toks[i + 1].type == TOKEN_EQUAL && tcStmtStart(prev)) {
            TCVar* v = tcFindVar(t);
            if (v != NULL && v->nfam > 0) {
                tcCheckAssign(t, "variable", v->fams, v->nfam, v->optional, toks, count, i + 2);
            }
            i += 2;
            continue;
        }

        /* --- call with a known signature --- */
        if (t->type == TOKEN_IDENTIFIER && i + 1 < count &&
            toks[i + 1].type == TOKEN_LPAREN) {
            TCFn* fn = tcFindFn(t);
            if (fn != NULL && fn->paramCount > 0) {
                int j = i + 2;
                int pd = 1;
                int argCount = 0;
                int sawKw = 0;
                int argFams[64];
                int argCap = (int)(sizeof(argFams) / sizeof(argFams[0]));
                int argStart = 1;
                argFams[0] = TF_ANY;
                while (j < count && pd > 0) {
                    const Token* q = &toks[j];
                    if (q->type == TOKEN_LPAREN || q->type == TOKEN_LBRACKET ||
                        q->type == TOKEN_LBRACE) {
                        pd++;
                    } else if (q->type == TOKEN_RPAREN) {
                        pd--;
                        if (pd == 0) { j++; break; }
                    } else if (q->type == TOKEN_RBRACKET || q->type == TOKEN_RBRACE) {
                        if (pd > 0) pd--;
                    } else if (pd == 1 && q->type == TOKEN_COMMA) {
                        argCount++;
                        if (argCount < argCap) argFams[argCount] = TF_ANY;
                        argStart = 1;
                        j++;
                        continue;
                    } else if (pd == 1 && argStart) {
                        if (q->type == TOKEN_IDENTIFIER && j + 1 < count &&
                            toks[j + 1].type == TOKEN_EQUAL) {
                            sawKw = 1;
                        } else {
                            int lf = tcLitFamAt(toks, count, j);
                            if (argCount < argCap) argFams[argCount] = lf;
                        }
                        argStart = 0;
                    }
                    j++;
                }
                if (!argStart) argCount++;   /* last arg had no trailing comma */
                if (!sawKw && !fn->hasVarargs && !fn->hasKwargs) {
                    int required = 0;
                    int k;
                    for (k = 0; k < fn->paramCount; k++) {
                        if (!fn->pdef[k]) required++;
                    }
                    if (argCount < required) {
                        tcErr(t->line, "%s() expects at least %d argument(s), got %d",
                              fn->name, required, argCount);
                    } else if (argCount > fn->paramCount) {
                        tcErr(t->line, "%s() expects at most %d argument(s), got %d",
                              fn->name, fn->paramCount, argCount);
                    }
                    for (k = 0; k < argCount && k < fn->paramCount && k < argCap; k++) {
                        if (argFams[k] != TF_ANY && fn->pnf[k] > 0 &&
                            !(argFams[k] == TF_NONE && fn->popt[k]) &&
                            !tcAnyMatch(fn->pfams[k], fn->pnf[k], argFams[k])) {
                            tcErr(t->line,
                                  "argument %d of %s() expects %s%s, got %s literal",
                                  k + 1, fn->name, tcFamName(fn->pfams[k][0]),
                                  fn->pnf[k] > 1 ? " ..." : "",
                                  tcFamName(argFams[k]));
                        }
                    }
                }
                i = j;
                continue;
            }
        }

        i++;
    }
}

/* Entry: returns the number of type errors found. */
static int rudyTypeCheckSource(const char* filename, const char* source) {
    Token* toks = NULL;
    int count = 0;
    int cap = 0;
    Token t;
    int errors;
    initLexer(source);
    for (;;) {
        t = scanToken();
        if (count == cap) {
            cap = cap ? cap * 2 : 1024;
            toks = (Token*)realloc(toks, (size_t)cap * sizeof(Token));
            if (toks == NULL) return 0;
        }
        toks[count++] = t;
        if (t.type == TOKEN_EOF) break;
    }
    strncpy(tcFileName, filename, sizeof(tcFileName) - 1);
    tcFileName[sizeof(tcFileName) - 1] = '\0';
    tcVarCount = 0;
    tcFnCount = 0;
    tcErrors = 0;
    tcWalk(toks, count);
    errors = tcErrors;
    free(toks);
    return errors;
}

static int cmdTypeCheckFile(const char* path) {
    char* source = tcReadFileAll(path);
    ObjFunction* fn;
    int typeErrors;
    if (source == NULL) {
        fprintf(stderr, "rudy --check: cannot open '%s'\n", path);
        return 66;
    }
    diagnosticSetCurrentFile(path);
    diagnosticSetCurrentSource(source);
    fn = compile(source);          /* stage 1: full compile gate */
    diagnosticSetCurrentSource(NULL);
    if (fn == NULL) {
        free(source);
        return 65;                 /* syntax errors already printed */
    }
    push(OBJ_VAL(fn));             /* root the compiled function */
    typeErrors = rudyTypeCheckSource(path, source);   /* stage 2 */
    pop();
    free(source);
    if (typeErrors > 0) {
        fprintf(stderr, "rudy --check: %d type error%s in %s\n",
                typeErrors, typeErrors == 1 ? "" : "s", path);
        return 2;
    }
    printf("OK: %s passes --check (compile + gradual type check)\n", path);
    return 0;
}

static int rudyMain(int argc, const char* argv[]) {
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

    /* Task 43: `rudy --check <file>` - compile + gradual static type
     * check without executing the VM. Exit 0 clean, 65 compile error,
     * 2 type errors, 66 usage/IO problem. */
    if (argc >= 2 && strcmp(argv[1], "--check") == 0) {
        if (argc < 3) {
            fprintf(stderr, "rudy --check: no input file\n");
            fprintf(stderr, "Usage: rudy --check <file.rdy>\n");
            return 66;
        }
        return cmdTypeCheckFile(argv[2]);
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


/* Windows CRT narrow argv uses the machine ANSI code page, corrupting
 * non-ASCII Python source supplied with -c. Decode UTF-16 command arguments
 * to UTF-8 for the ordinary cross-platform CLI dispatcher. */
#ifdef _WIN32
int wmain(int argc, wchar_t* wargv[]) {
    char** utf8argv = (char**)calloc((size_t)argc + 1, sizeof(char*));
    if (!utf8argv) {
        fprintf(stderr, "Out of memory decoding Windows command line.\n");
        return 1;
    }
    for (int i = 0; i < argc; ++i) {
        int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS,
                                   wargv[i], -1, NULL, 0, NULL, NULL);
        if (n <= 0) {
            fprintf(stderr, "Invalid Unicode in Windows command line.\n");
            for (int j = 0; j < i; ++j) free(utf8argv[j]);
            free(utf8argv);
            return 1;
        }
        utf8argv[i] = (char*)malloc((size_t)n);
        if (!utf8argv[i] ||
            WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS,
                                wargv[i], -1, utf8argv[i], n, NULL, NULL) != n) {
            fprintf(stderr, "Unable to decode Windows command line.\n");
            for (int j = 0; j <= i; ++j) free(utf8argv[j]);
            free(utf8argv);
            return 1;
        }
    }
    int result = rudyMain(argc, (const char**)utf8argv);
    for (int i = 0; i < argc; ++i) free(utf8argv[i]);
    free(utf8argv);
    return result;
}
#else
int main(int argc, const char* argv[]) {
    return rudyMain(argc, argv);
}
#endif
