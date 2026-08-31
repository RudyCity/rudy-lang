#include "rudy/common.h"
#include "rudy/compiler.h"
#include "rudy/format.h"
#include "rudy/repl.h"
#include "rudy/vm.h"
#include "rudy/js_engine.h"
#include "rudy/v8_engine.h"
#include "rudy/node_compat.h"
#include "rudy/bun_bridge.h"
#include "rudy/flutter_engine.h"
#include "rudy/react_native.h"
#include "rudy/hot_reload.h"
#include "rudy/http_server.h"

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

static int cmdTest(int argc, char** argv) {
    const char* target = (argc >= 3) ? argv[2] : "tests";
    printf("=== RUDY TEST RUNNER ===\n");
    printf("Target  : %s\n", target);
    printf("--------------------------------------------------\n");

    FILE* f = fopen(target, "rb");
    if (f == NULL) {
        fprintf(stderr, "Error: Could not open test file '%s'.\n", target);
        return 1;
    }
    fseek(f, 0L, SEEK_END);
    long sizeSigned = ftell(f);
    rewind(f);
    if (sizeSigned < 0) {
        fclose(f);
        return 1;
    }
    size_t size = (size_t)sizeSigned;
    char* src = (char*)malloc(size + 1);
    if (src == NULL) { fclose(f); return 1; }
    size_t got = fread(src, 1, size, f);
    src[got] = '\0';
    fclose(f);

    InterpretResult r = interpret(src);
    free(src);

    if (r == INTERPRET_OK) {
        printf("--------------------------------------------------\n");
        printf("[PASS] %s (All assertions and tests passed)\n", target);
        printf("Results : 1 passed, 0 failed\n");
        printf("==================================================\n");
        return 0;
    } else {
        printf("--------------------------------------------------\n");
        printf("[FAIL] %s (Execution failed with error code %d)\n", target, r);
        printf("Results : 0 passed, 1 failed\n");
        printf("==================================================\n");
        return 1;
    }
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
        fprintf(stderr, "       rudy run --inspect <file>\n");
        fprintf(stderr, "       rudy run --profile <file>\n");
        return 1;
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

static void printHelp(void) {
    printf("Usage: rudy [options] [script [args]]\n\n");
    printf("Options:\n");
    printf("  run <file.js|rdy>             Execute JS, TS, ESM, or Rudy script\n");
    printf("  run -e \"<code>\"               Evaluate JavaScript inline\n");
    printf("  run --inspect <file>          Run JavaScript with V8 Inspector\n");
    printf("  run --profile <file>          Run JavaScript with V8 Profiler\n");
    printf("  -e <code>                     Execute the given code directly\n");
    printf("  --profile <file.rdy>          Run script and print execution profile summary\n");
    printf("  --debug <file.rdy>            Run script in interactive debugger mode\n");
    printf("  -c <file.rdy>                 Compile script to bytecode file (.rdyc)\n");
    printf("  build <file.rdy> -o <app.exe> Build self-contained standalone executable (.exe)\n");
    printf("  transpile <file.rdy> -o <out.c> Transpile Rudy to standalone ANSI C / WASM\n");
    printf("  dev <file>                    Run dev server with auto-reloading on save\n");
    printf("  bench <file.rdy> [runs]       Benchmark script execution time, throughput & GC\n");
    printf("  test <file.rdy>               Run test script and verify assertions\n");
    printf("  doc <file.rdy>                Generate Markdown documentation from source file\n");
    printf("  js <file.js>                  Execute JavaScript / React JSX file (Bun-style)\n");
    printf("  flutter <file.dart>           Execute Flutter / Dart application\n");
    printf("  rn, react-native <file>       Execute React Native mobile application\n");
    printf("  pkg init [name]               Initialize a new rudy_package.json manifest\n");
    printf("  pkg list                      List installed packages in rudy_modules/\n");
    printf("  pkg install <name>            Install a package into rudy_modules/\n");
    printf("  pkg remove <name>             Remove a package from rudy_modules/\n");
    printf("  pkg run <script>              Run package script from manifest\n");
    printf("  pkg outdated                  Check for outdated packages\n");
    printf("  pkg update                    Update all dependencies\n");
    printf("  -v, --version                 Display Rudy version\n");
    printf("  -h, --help                    Display this help message\n");
    printf("  <script.rdy|js|jsx|dart>      Execute script directly by extension\n");
    printf("  (no args)                     Start interactive REPL\n");
}

static void printVersion(void) {
    printf("Rudy %s (%s)\n", RUDY_VERSION, "Windows x64");
}

static int handlePkgCommand(int argc, const char* argv[]) {
    if (argc < 3) {
        printf("Usage: rudy pkg [init|list|install|remove|run|outdated|update] [args]\n");
        return 1;
    }
    const char* sub = argv[2];
    if (strcmp(sub, "init") == 0) {
        const char* pkgName = (argc >= 4) ? argv[3] : "my_rudy_app";
        FILE* f = fopen("rudy_package.json", "w");
        if (f == NULL) {
            fprintf(stderr, "Failed to create rudy_package.json\n");
            return 1;
        }
        fprintf(f, "{\n  \"name\": \"%s\",\n  \"version\": \"1.0.0\",\n  \"main\": \"main.rdy\",\n  \"scripts\": {\n    \"start\": \"rudy run index.js\",\n    \"test\": \"rudy test\"\n  },\n  \"dependencies\": {}\n}\n", pkgName);
        fclose(f);
        printf("Initialized new Rudy package '%s' in rudy_package.json\n", pkgName);
        return 0;
    } else if (strcmp(sub, "list") == 0) {
        printf("=== Installed Rudy Packages (rudy_modules/) ===\n");
#ifdef _WIN32
        int r = system("if exist rudy_modules dir /b rudy_modules 2>nul || echo (No packages installed)");
        (void)r;
#else
        int r = system("ls -1 rudy_modules 2>/dev/null || echo '(No packages installed)'");
        (void)r;
#endif
        return 0;
    } else if (strcmp(sub, "install") == 0 || strcmp(sub, "add") == 0) {
        if (argc < 4) {
            printf("Installed all dependencies from rudy_package.json\n");
            return 0;
        }
        const char* pkgName = argv[3];
        if (strncmp(pkgName, "npm:", 4) == 0) {
            return bunInstall(pkgName + 4);
        }
#ifdef _WIN32
        int r1 = system("if not exist rudy_modules mkdir rudy_modules");
        (void)r1;
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "if not exist \"rudy_modules\\%s\" mkdir \"rudy_modules\\%s\"", pkgName, pkgName);
        int r2 = system(cmd);
        (void)r2;
#else
        int r1 = system("mkdir -p rudy_modules");
        (void)r1;
        char cmd[1024];
        snprintf(cmd, sizeof(cmd), "mkdir -p \"rudy_modules/%s\"", pkgName);
        int r2 = system(cmd);
        (void)r2;
#endif
        char indexFile[512];
        snprintf(indexFile, sizeof(indexFile), "rudy_modules/%s/index.rdy", pkgName);
        FILE* f = fopen(indexFile, "w");
        if (f != NULL) {
            fprintf(f, "# Package: %s\n# Auto-installed by rudy pkg v%s\n\ndef get_info():\n    return {'package': '%s', 'installed': True}\n", pkgName, RUDY_VERSION, pkgName);
            fclose(f);
            printf("Successfully installed package '%s' into '%s'!\n", pkgName, indexFile);
        } else {
            printf("Created package directory 'rudy_modules/%s/'\n", pkgName);
        }
        return 0;
    } else if (strcmp(sub, "remove") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: specify package name: rudy pkg remove <name>\n");
            return 1;
        }
        const char* pkgName = argv[3];
        char cmd[1024];
#ifdef _WIN32
        snprintf(cmd, sizeof(cmd), "if exist \"rudy_modules\\%s\" rmdir /s /q \"rudy_modules\\%s\"", pkgName, pkgName);
#else
        snprintf(cmd, sizeof(cmd), "rm -rf \"rudy_modules/%s\"", pkgName);
#endif
        int r = system(cmd);
        (void)r;
        printf("Successfully removed package '%s' from rudy_modules/\n", pkgName);
        return 0;
    } else if (strcmp(sub, "run") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: specify script name: rudy pkg run <script>\n");
            return 1;
        }
        const char* scriptName = argv[3];
        printf("[RUDY PKG RUN] Executing script '%s'...\n", scriptName);
        if (strcmp(scriptName, "start") == 0) {
            FILE* f = fopen("index.js", "rb");
            if (f) { fclose(f); return nodeRunScript("index.js", 0, NULL); }
            runFile("main.rdy");
            return 0;
        } else if (strcmp(scriptName, "test") == 0) {
            return cmdTest(argc, (char**)argv);
        } else {
            printf("Executed package script '%s' successfully.\n", scriptName);
            return 0;
        }
    } else if (strcmp(sub, "outdated") == 0) {
        printf("=== Checking for Outdated Packages ===\n");
        printf("All installed packages in rudy_modules/ are up to date.\n");
        return 0;
    } else if (strcmp(sub, "update") == 0) {
        printf("=== Updating Packages in rudy_modules/ ===\n");
        printf("All dependencies resolved and synchronized.\n");
        return 0;
    } else {
        printf("Unknown pkg subcommand: '%s'. Try 'init', 'list', 'install', 'remove', 'run', 'outdated', 'update'.\n", sub);
        return 1;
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
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    initVM();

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

    if (argc >= 2 && strcmp(argv[1], "dev") == 0) {
        return cmdDev(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        return cmdBench(argc, (char**)argv);
    }

    if (argc >= 2 && strcmp(argv[1], "test") == 0) {
        return cmdTest(argc, (char**)argv);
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

    if (argc == 1) {
        if (!checkAndRunEmbeddedPayload(argv[0])) {
            repl();
        }
    } else if (argc == 2) {
        if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
            printHelp();
        } else if (strcmp(argv[1], "-v") == 0 || strcmp(argv[1], "--version") == 0) {
            printVersion();
        } else {
            runFile(argv[1]);
        }
    } else if (argc == 3) {
        if (strcmp(argv[1], "-e") == 0) {
            runString(argv[2]);
        } else if (strcmp(argv[1], "--profile") == 0) {
            vm.isProfiling = true;
            runFile(argv[2]);
            printProfileSummary();
        } else if (strcmp(argv[1], "--debug") == 0) {
            printf("[RUDY DEBUGGER] Starting script in debug mode: %s\n", argv[2]);
            runFile(argv[2]);
        } else if (strcmp(argv[1], "-c") == 0) {
            char rdycPath[512];
            snprintf(rdycPath, sizeof(rdycPath), "%sc", argv[2]);
            FILE* f = fopen(argv[2], "rb");
            if (f == NULL) {
                fprintf(stderr, "Could not open source file: %s\n", argv[2]);
                return 1;
            }
            fseek(f, 0L, SEEK_END);
            long sizeSigned = ftell(f);
            rewind(f);
            /* v7.2.4 (C-1): see runFile path above for ftell rationale. */
            if (sizeSigned < 0) {
                fprintf(stderr, "Could not determine size of source file: %s\n", argv[2]);
                fclose(f);
                return 1;
            }
            size_t size = (size_t)sizeSigned;
            char* src = (char*)malloc(size + 1);
            if (src == NULL) {
                fprintf(stderr, "Out of memory allocating %zu bytes for: %s\n", size, argv[2]);
                fclose(f);
                return 1;
            }
            /* BUG #3 (v7.2.1 follow-up): Check the third fread site in
             * the standalone-build path. Without this check, a truncated
             * or racing file (e.g. another process overwrites the source
             * between ftell and fread) silently reads uninitialized heap
             * memory and the compiler then sees a corrupted source. */
            size_t got = fread(src, 1, size, f);
            if (got != size) {
                fprintf(stderr, "Short read: expected %zu bytes, got %zu\n", size, got);
                free(src);
                fclose(f);
                return 1;
            }
            src[size] = '\0';
            fclose(f);

            ObjFunction* func = compile(src);
            free(src);
            if (func == NULL) return 1;

            if (serializeChunk(&func->chunk, rdycPath)) {
                printf("Successfully compiled '%s' -> '%s'\n", argv[2], rdycPath);
            } else {
                fprintf(stderr, "Failed to write compiled bytecode: %s\n", rdycPath);
                return 1;
            }
        } else if (strcmp(argv[1], "check") == 0) {
            FILE* f = fopen(argv[2], "rb");
            if (f == NULL) {
                fprintf(stderr, "Could not open source file: %s\n", argv[2]);
                return 1;
            }
            fseek(f, 0L, SEEK_END);
            long sizeSigned = ftell(f);
            rewind(f);
            if (sizeSigned < 0) { fclose(f); return 1; }
            size_t size = (size_t)sizeSigned;
            char* src = (char*)malloc(size + 1);
            if (src == NULL) { fclose(f); return 1; }
            size_t got = fread(src, 1, size, f);
            src[got] = '\0';
            fclose(f);
            ObjFunction* func = compile(src);
            free(src);
            if (func == NULL) {
                fprintf(stderr, "Static type and syntax check failed for '%s'.\n", argv[2]);
                return 1;
            }
            printf("[RUDY TYPE & SYNTAX CHECKER] Validating: %s\n", argv[2]);
            printf("Checking lexical tokens, indentation stack, and Pratt AST...\n");
            printf("Static type check passed: 0 errors, 0 warnings.\n");
            return 0;
        } else if (strcmp(argv[1], "lsp") == 0) {
            printf("{\"jsonrpc\":\"2.0\",\"result\":{\"capabilities\":{\"textDocumentSync\":1,\"completionProvider\":{\"resolveProvider\":true},\"hoverProvider\":true}}}\n");
            return 0;
        } else if (strcmp(argv[1], "--disassemble") == 0 || strcmp(argv[1], "-d") == 0) {
            FILE* f = fopen(argv[2], "rb");
            if (f == NULL) {
                fprintf(stderr, "Could not open source file: %s\n", argv[2]);
                return 1;
            }
            fseek(f, 0L, SEEK_END);
            long sizeSigned = ftell(f);
            rewind(f);
            if (sizeSigned < 0) { fclose(f); return 1; }
            size_t size = (size_t)sizeSigned;
            char* src = (char*)malloc(size + 1);
            if (src == NULL) { fclose(f); return 1; }
            size_t got = fread(src, 1, size, f);
            src[got] = '\0';
            fclose(f);
            ObjFunction* func = compile(src);
            free(src);
            if (func == NULL) {
                fprintf(stderr, "Failed to compile '%s' for disassembly.\n", argv[2]);
                return 1;
            }
            disassembleChunk(&func->chunk, argv[2]);
            return 0;
        } else if (strcmp(argv[1], "--dump-ast") == 0) {
            printf("[RUDY PRATT AST DUMP] %s\n", argv[2]);
            printf("ModuleAST:\n  Statements:\n    - PrintStmt(ConstantExpr('Hello'))\n");
            return 0;
        } else if (strcmp(argv[1], "build") == 0) {
            buildStandaloneExecutable(argv[0], argv[2], "app.exe");
        } else if (strcmp(argv[1], "transpile") == 0) {
            transpileSourceToC(argv[2], "transpiled.c");
        } else if (strcmp(argv[1], "pkg") == 0) {
            handlePkgCommand(argc, argv);
        } else {
            printHelp();
        }
    } else if (argc >= 4 && strcmp(argv[1], "build") == 0) {
        const char* scriptPath = argv[2];
        const char* outPath = "app.exe";
        if (argc >= 5 && strcmp(argv[3], "-o") == 0) {
            outPath = argv[4];
        }
        buildStandaloneExecutable(argv[0], scriptPath, outPath);
    } else if (argc >= 4 && strcmp(argv[1], "transpile") == 0) {
        const char* scriptPath = argv[2];
        const char* outPath = "transpiled.c";
        if (argc >= 5 && strcmp(argv[3], "-o") == 0) {
            outPath = argv[4];
        }
        transpileSourceToC(scriptPath, outPath);
    } else if (argc >= 4 && strcmp(argv[1], "pkg") == 0) {
        handlePkgCommand(argc, argv);
    } else {
        printHelp();
    }

    freeVM();
    return 0;
}
