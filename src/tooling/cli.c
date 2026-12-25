#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/tooling/repl.h"
#include "rudy/runtime/vm.h"
#include "rudy/web/http_server.h"
#include "rudy/tooling/skills_cli.h"
#include "rudy/core/diagnostic.h"
#include "rudy/tooling/test_framework.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

static inline const char* getRudyEnv(const char* rudyKey, const char* pyKey) {
    const char* val = getenv(rudyKey);
    return val ? val : getenv(pyKey);
}

static bool parseInstructionLimit(const char* text, uint64_t* out) {
    if (text == NULL || text[0] == '\0' || text[0] == '-' || text[0] == '+') return false;
    errno = 0;
    char* end = NULL;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return false;
    *out = (uint64_t)value;
    return true;
}

void initCliOptions(RudyCliOptions* opts) {
    if (opts == NULL) return;
    memset(opts, 0, sizeof(RudyCliOptions));
    const char* e;
    if ((e = getRudyEnv("RUDYOPTIMIZE", "PYTHONOPTIMIZE")) != NULL) {
        opts->optimize = (strcmp(e, "2") == 0) ? 2 : ((strcmp(e, "1") == 0 || e[0] != '\0') ? 1 : 0);
    }
    if ((e = getRudyEnv("RUDYDONTWRITEBYTECODE", "PYTHONDONTWRITEBYTECODE")) && e[0]) opts->dontWriteBytecode = true;
    if ((e = getRudyEnv("RUDYUNBUFFERED", "PYTHONUNBUFFERED")) && e[0]) opts->unbuffered = true;
    if ((e = getRudyEnv("RUDYDEVMODE", "PYTHONDEVMODE")) && e[0]) opts->xDev = true;
    if ((e = getRudyEnv("RUDYUTF8", "PYTHONUTF8")) && strcmp(e, "1") == 0) opts->xUtf8 = true;
    if ((e = getRudyEnv("RUDY_PYTHON_MODE", "PYTHON_MODE")) && strcmp(e, "1") == 0) opts->pythonMode = true;
    if ((e = getRudyEnv("RUDYWARNINGS", "PYTHONWARNINGS")) && e[0]) {
        char* warnCopy = (char*)malloc(strlen(e) + 1);
        if (warnCopy != NULL) {
            strcpy(warnCopy, e);
            for (char* tok = strtok(warnCopy, ","); tok && opts->warnOptionCount < MAX_CLI_WARN_OPTIONS; tok = strtok(NULL, ",")) {
                opts->warnOptions[opts->warnOptionCount++] = tok;
            }
        }
    }
}

int parseCliOptions(int argc, const char* argv[], RudyCliOptions* opts) {
    if (opts == NULL) return -1;
    opts->origArgc = argc;
    opts->origArgv = argv;

    int i = 1;
    while (i < argc) {
        const char* arg = argv[i];

        /* End of options: '--' */
        if (strcmp(arg, "--") == 0) {
            i++;
            if (i < argc && opts->scriptFile == NULL && opts->commandStr == NULL && opts->moduleName == NULL) {
                opts->scriptFile = argv[i];
                opts->scriptArgc = 0;
                while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
                    opts->scriptArgv[opts->scriptArgc++] = argv[i++];
                }
            }
            break;
        }

        /* Read from stdin: '-' */
        if (strcmp(arg, "-") == 0) {
            opts->readStdin = true;
            opts->scriptArgc = 0;
            opts->scriptArgv[opts->scriptArgc++] = "-";
            i++;
            while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
                opts->scriptArgv[opts->scriptArgc++] = argv[i++];
            }
            break;
        }

        /* Long options */
        if (arg[0] == '-' && arg[1] == '-') {
            if (strcmp(arg, "--help") == 0) { opts->printHelp = true; return 1; }
            if (strcmp(arg, "--help-env") == 0) { opts->printHelpEnv = true; return 1; }
            if (strcmp(arg, "--help-xoptions") == 0) { opts->printHelpXOptions = true; return 1; }
            if (strcmp(arg, "--help-all") == 0) { opts->printHelpAll = true; return 1; }
            if (strcmp(arg, "--version") == 0) { opts->printVersion = true; return 1; }
            if (strcmp(arg, "--no-jit") == 0) { opts->xNoJit = true; i++; continue; }
            if (strcmp(arg, "--max-instructions") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Argument expected for the --max-instructions option\n"); return -1; }
                if (!parseInstructionLimit(argv[i + 1], &opts->maxInstructions)) {
                    fprintf(stderr, "Invalid instruction count for --max-instructions: %s\n", argv[i + 1]);
                    return -1;
                }
                opts->hasMaxInstructions = true;
                i += 2;
                continue;
            }
            if (strncmp(arg, "--max-instructions=", 19) == 0) {
                if (!parseInstructionLimit(arg + 19, &opts->maxInstructions)) {
                    fprintf(stderr, "Invalid instruction count for --max-instructions: %s\n", arg + 19);
                    return -1;
                }
                opts->hasMaxInstructions = true;
                i++;
                continue;
            }
            if (strcmp(arg, "--skills") == 0) { opts->printSkills = true; return 1; }
            if (strcmp(arg, "--skill") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Argument expected for the --skill option\n"); return -1; }
                opts->skillQuery = argv[++i];
                return 1;
            }
            if (strncmp(arg, "--skill=", 8) == 0) { opts->skillQuery = arg + 8; return 1; }
            if (strncmp(arg, "--error-format=", 15) == 0) { diagnosticSetFormatByName(arg + 15); i++; continue; }
            if (strcmp(arg, "--error-format") == 0) {
                if (i + 1 < argc) diagnosticSetFormatByName(argv[++i]);
                i++;
                continue;
            }
            if (strcmp(arg, "--ai-errors") == 0) { diagnosticSetFormat(DIAG_FORMAT_AI); i++; continue; }
            if (strcmp(arg, "--profile") == 0) { opts->xProfile = true; i++; continue; }
            if (strcmp(arg, "--debug") == 0) { opts->debug = true; i++; continue; }
            if (strcmp(arg, "--strict") == 0) {
                opts->strict = true;
                if (opts->warnOptionCount < MAX_CLI_WARN_OPTIONS) opts->warnOptions[opts->warnOptionCount++] = "error";
                i++;
                continue;
            }
            if (strcmp(arg, "--python") == 0) {
                opts->pythonMode = true;
                i++;
                continue;
            }
            if (strcmp(arg, "--check-hash-based-pycs") == 0) {
                if (i + 1 >= argc) { fprintf(stderr, "Argument expected for the --check-hash-based-pycs option\n"); return -1; }
                opts->checkHashPycs = argv[++i];
                i++;
                continue;
            }
            if (strncmp(arg, "--check-hash-based-pycs=", 24) == 0) { opts->checkHashPycs = arg + 24; i++; continue; }
            if (strcmp(arg, "--dry-run") == 0) { opts->dryRun = true; i++; continue; }
            if (strcmp(arg, "--no-init") == 0) { opts->noInit = true; i++; continue; }
            if (strcmp(arg, "--no-config-init") == 0) { opts->noConfigInit = true; i++; continue; }
            fprintf(stderr, "Unknown option: %s\nuse -h for help\n", arg);
            return -1;
        }

        /* Short options & bundles */
        if (arg[0] == '-' && arg[1] != '\0') {
            bool stopFlagParsing = false;
            size_t j = 1;
            size_t argLen = strlen(arg);

            while (j < argLen) {
                char c = arg[j];
                switch (c) {
                    case 'h':
                    case '?':
                        opts->printHelp = true;
                        return 1;

                    case 'V':
                        if (j + 1 < argLen && arg[j + 1] == 'V') {
                            opts->printFullVersion = true;
                            j++;
                        } else {
                            opts->printVersion = true;
                        }
                        return 1;

                    case 'c': {
                        if (j + 1 < argLen) {
                            opts->commandStr = arg + j + 1;
                        } else if (i + 1 < argc) {
                            opts->commandStr = argv[++i];
                        } else {
                            fprintf(stderr, "Argument expected for the -c option\n");
                            return -1;
                        }
                        opts->scriptArgc = 0;
                        opts->scriptArgv[opts->scriptArgc++] = "-c";
                        i++;
                        while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
                            opts->scriptArgv[opts->scriptArgc++] = argv[i++];
                        }
                        stopFlagParsing = true;
                        break;
                    }

                    case 'm': {
                        if (j + 1 < argLen) {
                            opts->moduleName = arg + j + 1;
                        } else if (i + 1 < argc) {
                            opts->moduleName = argv[++i];
                        } else {
                            fprintf(stderr, "Argument expected for the -m option\n");
                            return -1;
                        }
                        opts->scriptArgc = 0;
                        opts->scriptArgv[opts->scriptArgc++] = opts->moduleName;
                        i++;
                        while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
                            opts->scriptArgv[opts->scriptArgc++] = argv[i++];
                        }
                        stopFlagParsing = true;
                        break;
                    }

                    case 'e': {
                        if (j + 1 < argLen) {
                            opts->commandStr = arg + j + 1;
                        } else if (i + 1 < argc) {
                            opts->commandStr = argv[++i];
                        } else {
                            fprintf(stderr, "Argument expected for the -e option\n");
                            return -1;
                        }
                        opts->scriptArgc = 0;
                        opts->scriptArgv[opts->scriptArgc++] = "-e";
                        i++;
                        while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
                            opts->scriptArgv[opts->scriptArgc++] = argv[i++];
                        }
                        stopFlagParsing = true;
                        break;
                    }

                    case 'W': {
                        const char* warnVal = NULL;
                        if (j + 1 < argLen) {
                            warnVal = arg + j + 1;
                            j = argLen - 1; /* consume remainder */
                        } else if (i + 1 < argc) {
                            warnVal = argv[++i];
                        } else {
                            fprintf(stderr, "Argument expected for the -W option\n");
                            return -1;
                        }
                        if (opts->warnOptionCount < MAX_CLI_WARN_OPTIONS) {
                            opts->warnOptions[opts->warnOptionCount++] = warnVal;
                        }
                        break;
                    }

                    case 'X': {
                        const char* xVal = NULL;
                        if (j + 1 < argLen) {
                            xVal = arg + j + 1;
                            j = argLen - 1; /* consume remainder */
                        } else if (i + 1 < argc) {
                            xVal = argv[++i];
                        } else {
                            fprintf(stderr, "Argument expected for the -X option\n");
                            return -1;
                        }
                        if (strcmp(xVal, "dev") == 0) opts->xDev = true;
                        else if (strcmp(xVal, "utf8") == 0) opts->xUtf8 = true;
                        else if (strcmp(xVal, "showrefcount") == 0) opts->xShowRefCount = true;
                        else if (strcmp(xVal, "tracemalloc") == 0) opts->xTraceMalloc = true;
                        else if (strcmp(xVal, "importtime") == 0) opts->xImportTime = true;
                        else if (strcmp(xVal, "faulthandler") == 0) opts->xFaultHandler = true;
                        else if (strcmp(xVal, "profile") == 0) opts->xProfile = true;
                        else if (strcmp(xVal, "jit") == 0) opts->xJit = true;
                        else if (strcmp(xVal, "no-jit") == 0) opts->xNoJit = true;
                        break;
                    }

                    case 'i': opts->interactive = true; break;
                    case 'q': opts->quiet = true; break;
                    case 'v': opts->verbose++; break;
                    case 'O':
                        if (j + 1 < argLen && arg[j + 1] == 'O') {
                            opts->optimize = 2;
                            j++;
                        } else if (opts->optimize < 1) {
                            opts->optimize = 1;
                        } else {
                            opts->optimize = 2;
                        }
                        break;
                    case 'B': opts->dontWriteBytecode = true; break;
                    case 'E': opts->ignoreEnvironment = true; break;
                    case 'I':
                        opts->isolated = true;
                        opts->ignoreEnvironment = true;
                        opts->noUserSite = true;
                        break;
                    case 's': opts->noUserSite = true; break;
                    case 'S': opts->noSite = true; break;
                    case 'u': opts->unbuffered = true; break;
                    case 'b':
                        if (j + 1 < argLen && arg[j + 1] == 'b') {
                            opts->bytesWarning = 2;
                            j++;
                        } else if (opts->bytesWarning < 1) {
                            opts->bytesWarning = 1;
                        } else {
                            opts->bytesWarning = 2;
                        }
                        break;
                    case 'x': opts->skipFirstLine = true; break;
                    case 'd': opts->debug = true; break;
                    case 'n': opts->dryRun = true; break;

                    default:
                        fprintf(stderr, "Unknown option: -%c\nuse -h for help\n", c);
                        return -1;
                }

                if (stopFlagParsing) break;
                j++;
            }

            if (stopFlagParsing) break;
            i++;
            continue;
        }

        /* Positional script file path */
        opts->scriptFile = argv[i];
        opts->scriptArgc = 0;
        while (i < argc && opts->scriptArgc < MAX_CLI_SCRIPT_ARGS) {
            opts->scriptArgv[opts->scriptArgc++] = argv[i++];
        }
        break;
    }

    /* If -E or -I was given, reset environment-derived settings */
    if (opts->ignoreEnvironment || opts->isolated) {
        /* Env options overridden */
        if (!opts->xProfile && !opts->xDev) opts->xDev = false;
    }

    return 0;
}

void setupSysModule(const RudyCliOptions* opts) {
    ObjModule* sysMod = getOrCreateModule("sys");

    /* 1. sys.argv */
    ObjList* argvList = newList();
    push(OBJ_VAL(argvList));

    if (opts != NULL && opts->scriptArgc > 0) {
        for (int k = 0; k < opts->scriptArgc; k++) {
            const char* s = opts->scriptArgv[k];
            Value item = OBJ_VAL(copyString(s, (int)strlen(s)));
            writeValueArray(&argvList->items, item);
        }
    } else {
        /* Default empty argv[0] for interactive REPL */
        Value emptyItem = OBJ_VAL(copyString("", 0));
        writeValueArray(&argvList->items, emptyItem);
    }

    tableSet(&sysMod->globals, copyString("argv", 4), OBJ_VAL(argvList));
    tableSet(&vm.globals, copyString("argv", 4), OBJ_VAL(argvList));
    pop();

    /* 2. sys.orig_argv */
    ObjList* origArgvList = newList();
    push(OBJ_VAL(origArgvList));
    if (opts != NULL && opts->origArgc > 0 && opts->origArgv != NULL) {
        for (int k = 0; k < opts->origArgc; k++) {
            const char* s = opts->origArgv[k];
            Value item = OBJ_VAL(copyString(s, (int)strlen(s)));
            writeValueArray(&origArgvList->items, item);
        }
    }
    tableSet(&sysMod->globals, copyString("orig_argv", 9), OBJ_VAL(origArgvList));
    pop();

    /* 3. sys.path */
    ObjList* pathList = newList();
    push(OBJ_VAL(pathList));

    /* B-7: -I means isolated imports. Keep the working directory out of both
     * sys.path and the module resolver (see vmSetIsolatedImports). */
    vmSetIsolatedImports(opts != NULL && opts->isolated);
    if (opts == NULL || !opts->isolated) {
        Value curDir = OBJ_VAL(copyString("", 0));
        writeValueArray(&pathList->items, curDir);
    }

    if (opts == NULL || (!opts->ignoreEnvironment && !opts->isolated)) {
        const char* rudyPath = getenv("RUDYPATH");
        if (!rudyPath) rudyPath = getenv("PYTHONPATH");
        if (rudyPath != NULL && rudyPath[0] != '\0') {
            char* pathCopy = (char*)malloc(strlen(rudyPath) + 1);
            if (pathCopy != NULL) {
                strcpy(pathCopy, rudyPath);
#ifdef _WIN32
                char* tok = strtok(pathCopy, ";");
#else
                char* tok = strtok(pathCopy, ":");
#endif
                while (tok != NULL) {
                    Value pval = OBJ_VAL(copyString(tok, (int)strlen(tok)));
                    writeValueArray(&pathList->items, pval);
#ifdef _WIN32
                    tok = strtok(NULL, ";");
#else
                    tok = strtok(NULL, ":");
#endif
                }
                free(pathCopy);
            }
        }
    }

    Value modDir = OBJ_VAL(copyString("./rudy_modules", 14));
    writeValueArray(&pathList->items, modDir);

    Value libDir = OBJ_VAL(copyString("./lib", 5));
    writeValueArray(&pathList->items, libDir);

    Value localModDir = OBJ_VAL(copyString("./modules", 9));
    writeValueArray(&pathList->items, localModDir);

#ifdef _WIN32
    char exePathBuf[512];
    DWORD exeLen = GetModuleFileNameA(NULL, exePathBuf, (DWORD)sizeof(exePathBuf));
    if (exeLen > 0 && exeLen < sizeof(exePathBuf)) {
        char* lastSlash = strrchr(exePathBuf, '\\');
        if (lastSlash != NULL) *lastSlash = '\0';
        char exeModDir[512];
        snprintf(exeModDir, sizeof(exeModDir), "%s/modules", exePathBuf);
        writeValueArray(&pathList->items, OBJ_VAL(copyString(exeModDir, (int)strlen(exeModDir))));
    }
#else
    char exePathBuf[512];
    ssize_t exeLen = readlink("/proc/self/exe", exePathBuf, sizeof(exePathBuf) - 1);
    if (exeLen > 0) {
        exePathBuf[exeLen] = '\0';
        char* lastSlash = strrchr(exePathBuf, '/');
        if (lastSlash != NULL) *lastSlash = '\0';
        char exeModDir[512];
        snprintf(exeModDir, sizeof(exeModDir), "%s/modules", exePathBuf);
        writeValueArray(&pathList->items, OBJ_VAL(copyString(exeModDir, (int)strlen(exeModDir))));
    }
#endif

    tableSet(&sysMod->globals, copyString("path", 4), OBJ_VAL(pathList));
    pop();

    /* 4. sys.flags */
    ObjDict* flagsDict = newDict();
    push(OBJ_VAL(flagsDict));

    dictSet(flagsDict, OBJ_VAL(copyString("interactive", 11)), NUMBER_VAL(opts && opts->interactive ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("optimize", 8)), NUMBER_VAL(opts ? opts->optimize : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("verbose", 7)), NUMBER_VAL(opts ? opts->verbose : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("quiet", 5)), NUMBER_VAL(opts && opts->quiet ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("dont_write_bytecode", 19)), NUMBER_VAL(opts && opts->dontWriteBytecode ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("no_user_site", 12)), NUMBER_VAL(opts && opts->noUserSite ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("no_site", 7)), NUMBER_VAL(opts && opts->noSite ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("ignore_environment", 18)), NUMBER_VAL(opts && opts->ignoreEnvironment ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("bytes_warning", 13)), NUMBER_VAL(opts ? opts->bytesWarning : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("unbuffered", 10)), NUMBER_VAL(opts && opts->unbuffered ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("isolated", 8)), NUMBER_VAL(opts && opts->isolated ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("dev_mode", 8)), BOOL_VAL(opts && opts->xDev));
    dictSet(flagsDict, OBJ_VAL(copyString("utf8_mode", 9)), NUMBER_VAL(opts && opts->xUtf8 ? 1 : 0));
    dictSet(flagsDict, OBJ_VAL(copyString("debug", 5)), NUMBER_VAL(opts && opts->debug ? 1 : 0));

    tableSet(&sysMod->globals, copyString("flags", 5), OBJ_VAL(flagsDict));
    pop();

    /* 5. sys.warnoptions */
    ObjList* warnList = newList();
    push(OBJ_VAL(warnList));
    if (opts != NULL) {
        for (int k = 0; k < opts->warnOptionCount; k++) {
            const char* w = opts->warnOptions[k];
            Value item = OBJ_VAL(copyString(w, (int)strlen(w)));
            writeValueArray(&warnList->items, item);
        }
    }
    tableSet(&sysMod->globals, copyString("warnoptions", 11), OBJ_VAL(warnList));
    pop();

    /* 6. sys.dont_write_bytecode */
    tableSet(&sysMod->globals, copyString("dont_write_bytecode", 19), BOOL_VAL(opts && opts->dontWriteBytecode));

    /* 7. sys.executable */
    const char* exeName = (opts && opts->origArgv && opts->origArgv[0]) ? opts->origArgv[0] : "rudy";
    tableSet(&sysMod->globals, copyString("executable", 10), OBJ_VAL(copyString(exeName, (int)strlen(exeName))));

    /* 8. sys.version_info */
    int major = 7, minor = 46, patch = 0;
    sscanf(RUDY_VERSION, "%d.%d.%d", &major, &minor, &patch);

    ObjList* vinfo = newList();
    push(OBJ_VAL(vinfo));
    writeValueArray(&vinfo->items, NUMBER_VAL(major));
    writeValueArray(&vinfo->items, NUMBER_VAL(minor));
    writeValueArray(&vinfo->items, NUMBER_VAL(patch));
    writeValueArray(&vinfo->items, OBJ_VAL(copyString("final", 5)));
    writeValueArray(&vinfo->items, NUMBER_VAL(0));
    tableSet(&sysMod->globals, copyString("version_info", 12), OBJ_VAL(vinfo));

    /* 9. sys.implementation */
    ObjDict* implDict = newDict();
    dictSetByCString(implDict, "name", OBJ_VAL(copyString("rudy", 4)));
    dictSet(implDict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(vinfo));
    tableSet(&sysMod->globals, copyString("implementation", 14), OBJ_VAL(implDict));
    pop();

    /* Global execution environment variables */
    tableSet(&vm.globals, copyString("__name__", 8), OBJ_VAL(copyString("__main__", 8)));
    tableSet(&vm.globals, copyString("__debug__", 9), BOOL_VAL(opts == NULL || opts->optimize == 0));

    if (opts && opts->xProfile) {
        vm.isProfiling = true;
    }
}

static int handleModuleExecution(const RudyCliOptions* opts) {
    if (opts == NULL || opts->moduleName == NULL) return 1;
    const char* mod = opts->moduleName;

    /* Built-in standard module runner: http.server */
    if (strcmp(mod, "http.server") == 0 || strcmp(mod, "http") == 0) {
        int port = 8000;
        if (opts->scriptArgc >= 2) {
            port = atoi(opts->scriptArgv[1]);
            if (port <= 0) port = 8000;
        }
        printf("Serving HTTP on 0.0.0.0 port %d (http://0.0.0.0:%d/) ...\n", port, port);
        Value routerDict = createHttpServer();
        return runHttpServer(port, routerDict, 0);
    }

    /* Built-in standard module runner: json.tool */
    if (strcmp(mod, "json.tool") == 0) {
        const char* code =
            "import sys, json\n"
            "data = '{\\\"name\\\": \\\"Rudy\\\", \\\"version\\\": \\\"7.46.0\\\"}'\n"
            "parsed = json.loads(data)\n"
            "print(json.dumps(parsed))\n";
        InterpretResult r = interpret(code);
        return (r == INTERPRET_OK ? 0 : 1);
    }

    /* Built-in standard module runner: timeit */
    if (strcmp(mod, "timeit") == 0) {
        const char* stmt = (opts->scriptArgc >= 2) ? opts->scriptArgv[1] : "x = [i*2 for i in range(100)]";
        char code[1024];
        snprintf(code, sizeof(code),
            "import time\n"
            "t0 = time.time()\n"
            "for _ in range(10000):\n"
            "    %s\n"
            "elapsed = time.time() - t0\n"
            "print('10000 loops, best of 1:', elapsed / 10000.0, 'sec per loop')\n", stmt);
        InterpretResult r = interpret(code);
        return (r == INTERPRET_OK ? 0 : 1);
    }

    /* Built-in standard module runner: unittest */
    if (strcmp(mod, "unittest") == 0) {
        return handleRudyTestCommand(opts->origArgc, opts->origArgv);
    }

    /* Search for file: <mod>.rdy, <mod>.py, rudy_modules/<mod>/index.rdy, rudy_modules/<mod>/__main__.rdy */
    char candidate[512];
    snprintf(candidate, sizeof(candidate), "%s.rdy", mod);
    FILE* f = fopen(candidate, "rb");
    if (f == NULL) {
        snprintf(candidate, sizeof(candidate), "%s.py", mod);
        f = fopen(candidate, "rb");
    }
    if (f == NULL) {
        snprintf(candidate, sizeof(candidate), "rudy_modules/%s/__main__.rdy", mod);
        f = fopen(candidate, "rb");
    }
    if (f == NULL) {
        snprintf(candidate, sizeof(candidate), "rudy_modules/%s/index.rdy", mod);
        f = fopen(candidate, "rb");
    }

    if (f != NULL) {
        fclose(f);
        runFileWithOptions(candidate, opts->skipFirstLine);
        return 0;
    }

    /* Try importing as standard module */
    char importCode[256];
    snprintf(importCode, sizeof(importCode), "import %s\n", mod);
    InterpretResult r = interpret(importCode);
    if (r != INTERPRET_OK) {
        fprintf(stderr, "No module named %s\n", mod);
        return 1;
    }
    return 0;
}

static void printRefCountSummary(void) {
    printf("[RUDY SHOWREFCOUNT] Process Shutdown Heap Memory Metrics:\n"
           "  Allocated Heap   : %zu bytes\n"
           "  Peak Allocated   : %zu bytes\n"
           "  Total GC Sweeps  : %d collections\n"
           "  Gen 0 Minor GCs  : %d collections\n"
           "  Gen 1 Major GCs  : %d collections\n",
           vm.bytesAllocated, vm.peakAllocated, vm.gcCollections, vm.minorGCCollections, vm.majorGCCollections);
}

int executeCli(const RudyCliOptions* opts) {
    if (opts == NULL) return 1;

    if (opts->printHelp || opts->printHelpEnv || opts->printHelpXOptions || opts->printHelpAll) {
        printCliHelp(opts->printHelpEnv, opts->printHelpXOptions, opts->printHelpAll);
        return 0;
    }

    if (opts->printVersion || opts->printFullVersion) {
        printCliVersion(opts->printFullVersion);
        return 0;
    }

    if (opts->printSkills) {
        printSkillsList();
        return 0;
    }

    if (opts->skillQuery != NULL) {
        return printSkillContent(opts->skillQuery);
    }

    /* Initialize sys module with CLI arguments and flags */
    setupSysModule(opts);

    /* Enforce strict Python mode if requested via --python */
    if (opts->pythonMode) {
        compilerSetStrictPython(true);
    }

    /* Run user startup init script (RUDY_INIT / ~/.rudy/init.rdy / rudy.config.rdy).
     * FIX-05: --dry-run means "parse and type-check only"; it must never execute
     * code from the current directory (a checkout could ship rudy.config.rdy). */
    if (!opts->dryRun) runDefaultInitScript(opts);
    /* Override RUDY_MAX_INSTRUCTIONS when the flag was supplied explicitly
     * (including --max-instructions=0 to disable an environment limit). */
    if (opts->hasMaxInstructions) vmSetInstructionLimit(opts->maxInstructions);

    /* 1. Inline command (-c or -e) */
    if (opts->commandStr != NULL) {
        if (opts->dryRun) {
            ObjFunction* func = compile(opts->commandStr);
            if (func == NULL) {
                fprintf(stderr, "Static syntax check failed.\n");
                return 1;
            }
            printf("Syntax OK.\n");
            return 0;
        }
        /* Dual-compatibility check: if argument to -c is an existing .rdy/.py file, compile it to .rdyc */
        size_t slen = strlen(opts->commandStr);
        if (slen > 4 && (strcmp(opts->commandStr + slen - 4, ".rdy") == 0 || strcmp(opts->commandStr + slen - 3, ".py") == 0)) {
            FILE* testFile = fopen(opts->commandStr, "rb");
            if (testFile != NULL) {
                fclose(testFile);
                char rdycPath[512];
                snprintf(rdycPath, sizeof(rdycPath), "%sc", opts->commandStr);
                FILE* srcF = fopen(opts->commandStr, "rb");
                if (srcF != NULL) {
                    fseek(srcF, 0L, SEEK_END);
                    long sz = ftell(srcF);
                    rewind(srcF);
                    if (sz > 0) {
                        char* srcBuf = (char*)malloc((size_t)sz + 1);
                        if (srcBuf != NULL) {
                            size_t got = fread(srcBuf, 1, (size_t)sz, srcF);
                            srcBuf[got] = '\0';
                            fclose(srcF);
                            ObjFunction* func = compile(srcBuf);
                            free(srcBuf);
                            if (func != NULL && serializeChunk(&func->chunk, rdycPath)) {
                                printf("Successfully compiled '%s' -> '%s'\n", opts->commandStr, rdycPath);
                                return 0;
                            }
                        } else {
                            fclose(srcF);
                        }
                    } else {
                        fclose(srcF);
                    }
                }
            }
        }

        InterpretResult res = interpret(opts->commandStr);
        if (opts->interactive) {
            replWithOptions(opts->quiet);
        }
        if (opts->xShowRefCount) {
            printRefCountSummary();
        }
        return (res == INTERPRET_OK ? 0 : (res == INTERPRET_COMPILE_ERROR ? 65 : 70));
    }

    /* 2. Module execution (-m <module>) */
    if (opts->moduleName != NULL) {
        int r = handleModuleExecution(opts);
        if (opts->interactive) {
            replWithOptions(opts->quiet);
        }
        if (opts->xShowRefCount) {
            printRefCountSummary();
        }
        return r;
    }

    /* 3. Stdin execution (-) */
    if (opts->readStdin) {
        runStdin(opts->skipFirstLine);
        if (opts->interactive) {
            replWithOptions(opts->quiet);
        }
        if (opts->xShowRefCount) {
            printRefCountSummary();
        }
        return 0;
    }

    /* 4. Script execution */
    if (opts->scriptFile != NULL) {
        if (opts->dryRun) {
            FILE* f = fopen(opts->scriptFile, "rb");
            if (f == NULL) {
                fprintf(stderr, "Could not open source file: %s\n", opts->scriptFile);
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
            if (opts->skipFirstLine) {
                char* nl = strchr(src, '\n');
                if (nl) memmove(src, nl + 1, strlen(nl + 1) + 1);
            }
            diagnosticSetCurrentFile(opts->scriptFile);
            diagnosticSetCurrentSource(src);
            ObjFunction* func = compile(src);
            diagnosticSetCurrentSource(NULL);
            free(src);
            if (func == NULL) {
                fprintf(stderr, "Static syntax check failed for '%s'.\n", opts->scriptFile);
                return 1;
            }
            printf("Syntax OK: %s\n", opts->scriptFile);
            return 0;
        }
        runFileWithOptions(opts->scriptFile, opts->skipFirstLine);
        if (opts->interactive) {
            replWithOptions(opts->quiet);
        }
        if (opts->xProfile) {
            printProfileSummary();
        }
        if (opts->xShowRefCount) {
            printRefCountSummary();
        }
        return 0;
    }

    /* 5. Interactive REPL (no arguments) */
    replWithOptions(opts->quiet);
    if (opts->xShowRefCount) {
        printRefCountSummary();
    }
    return 0;
}

void printCliVersion(bool verbose) {
#if defined(_WIN32) || defined(_WIN64)
# if defined(_M_ARM64) || defined(__aarch64__)
    const char* osName = "Windows arm64";
# else
    const char* osName = "Windows x64";
# endif
#elif defined(__APPLE__) && defined(__MACH__)
# if defined(__aarch64__) || defined(__arm64__)
    const char* osName = "Darwin arm64 (macOS)";
# else
    const char* osName = "Darwin x86_64 (macOS)";
# endif
#elif defined(__linux__)
# if defined(__aarch64__)
    const char* osName = "Linux aarch64";
# elif defined(__x86_64__)
    const char* osName = "Linux x86_64";
# elif defined(__i386__)
    const char* osName = "Linux x86";
# elif defined(__arm__)
    const char* osName = "Linux arm";
# elif defined(__riscv) && (__riscv_xlen == 64)
    const char* osName = "Linux riscv64";
# elif defined(__powerpc64__)
    const char* osName = "Linux ppc64";
# elif defined(__s390x__)
    const char* osName = "Linux s390x";
# else
    const char* osName = "Linux unknown-arch";
# endif
#else
    const char* osName = "ANSI C11 Generic";
#endif

    if (!verbose) {
        printf("Rudy %s (%s) by %s <%s>\n", RUDY_VERSION, osName, RUDY_AUTHOR, RUDY_EMAIL);
    } else {
        printf("Rudy %s (%s, %s %s)\n", RUDY_VERSION, osName, __DATE__, __TIME__);
        printf("Developed by: %s <%s>\n", RUDY_AUTHOR, RUDY_EMAIL);
#if defined(_MSC_VER)
        printf("[MSVC %d (Visual Studio C11)] on %s\n", _MSC_VER, osName);
#elif defined(__clang__)
        printf("[Clang %s] on %s\n", __clang_version__, osName);
#elif defined(__GNUC__)
        printf("[GCC %d.%d.%d] on %s\n", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__, osName);
#else
        printf("[Standard ANSI C11 Engine] on %s\n", osName);
#endif
        printf("Features: Generational GC, Pratt AST, SIMD Tensors, JIT, Actor, AsyncIO, Multi-Polyglot\n");
    }
}

void printCliHelp(bool showEnv, bool showX, bool showAll) {
    if (showEnv && !showAll) {
        printf("Rudy Environment Variables:\n"
               "  RUDYPATH / PYTHONPATH    : ':' (';' on Windows) separated list of directories\n"
               "                             prepended to the default module search path.\n"
               "  RUDYOPTIMIZE / PYTHONOPTIMIZE : If set to '1' or '2', enable bytecode optimizations.\n"
               "  RUDYDONTWRITEBYTECODE / PYTHONDONTWRITEBYTECODE : If non-empty, don't write .rdyc files.\n"
               "  RUDYUNBUFFERED / PYTHONUNBUFFERED : Force stdout and stderr to be unbuffered.\n"
               "  RUDYDEVMODE / PYTHONDEVMODE : Enable Rudy development mode.\n"
               "  RUDYUTF8 / PYTHONUTF8    : If set to '1', enable UTF-8 mode.\n"
               "  RUDYWARNINGS / PYTHONWARNINGS : Comma-separated warning filters.\n"
               "  RUDY_MAX_INSTRUCTIONS    : Hard VM instruction budget (0 or unset = unlimited).\n");
        return;
    }

    if (showX && !showAll) {
        printf("Rudy -X Implementation Options:\n"
               "  -X dev              : Enable Rudy/Python development mode\n"
               "  -X utf8             : Enable UTF-8 mode for OS I/O operations\n"
               "  -X showrefcount     : Output total heap memory & GC collections at shutdown\n"
               "  -X tracemalloc      : Trace memory allocations\n"
               "  -X importtime       : Measure and display elapsed time for each module import\n"
               "  -X faulthandler     : Enable crash fault handler\n"
               "  -X profile          : Enable execution profiler summary at exit\n"
               "  -X jit              : Force Tier-2 JIT compilation\n"
               "  -X no-jit / --no-jit : Disable the JIT (trace tier + binary synthesis)\n");
        return;
    }

    printf("Usage: rudy [option] ... [-c cmd | -m mod | file | -] [arg] ...\n\n"
           "Options (and corresponding environment variables):\n"
           "  -b                  : Issue warnings about bytes/str conversions (-bb: issue errors)\n"
           "  -B                  : Don't write .rdyc/.pyc files on import (RUDYDONTWRITEBYTECODE=x)\n"
           "  -c <cmd>            : Program passed in as string (terminates option list)\n"
           "  -d                  : Debug output from parser and bytecode VM\n"
           "  -E                  : Ignore all RUDY*/PYTHON* environment variables\n"
           "  -h, -?, --help      : Print this help message and exit (--help-env, --help-xoptions, --help-all)\n"
           "  -i                  : Inspect interactively after running script/command\n"
           "  -I                  : Isolate Rudy from the environment (implies -E and -s)\n"
           "  -m <mod>            : Run library module as a script (terminates option list)\n"
           "  -n, --dry-run       : Don't execute code; verify syntax and compile bytecode only\n"
           "  -O                  : Remove assert and __debug__ dependent code (RUDYOPTIMIZE=1)\n"
           "  -OO                 : Do -O and discard docstrings (RUDYOPTIMIZE=2)\n"
           "  -q                  : Don't print version and copyright messages on startup\n"
           "  -s                  : Don't add user site-directory to sys.path\n"
           "  -S                  : Don't imply 'import site' on initialization\n"
           "  -u                  : Force stdout and stderr streams to be unbuffered (RUDYUNBUFFERED=x)\n"
           "  -v                  : Verbose (trace import statements, GC collections; -vv for more)\n"
           "  -V, --version       : Print the Rudy version number and exit (-VV for build info)\n"
           "  -W <arg>            : Warning control (arg is action:message:category:module:lineno)\n"
           "  -x                  : Skip first line of source, allowing use of non-Unix #!cmd\n"
           "  -X <opt>            : Set implementation-specific option (try -X dev, -X showrefcount)\n"
           "  --skills            : List all 14 AI agent skills (syntax, concurrency, perf, stdlib, tooling, etc.)\n"
           "  --skill <name>      : Read full documentation for an AI skill (e.g. --skill ai, --skill syntax)\n"
           "  --error-format <fmt>: Diagnostic format (rich, ai, json, plain; or --ai-errors)\n"
           "  --python            : Run in strict Python 3.15.2 dialect mode (reject Rudy syntax extensions)\n"
           "  --max-instructions <n> : Abort script after n VM instructions (0 = unlimited; not catchable)\n"
           "  --check-hash-based-pycs <default|always|never> : Control bytecode cache validation\n"
           "  --                  : End of option list; all following arguments are passed as sys.argv\n"
           "  -                   : Read program from stdin (terminates option list)\n"
           "  file                : Program read from script file\n"
           "  arg ...             : Arguments passed to program in sys.argv[1:]\n\n"
           "Rudy Subcommands & Tooling:\n"
           "  doctor [options]    : Diagnose development environment, toolchains & project health\n"
           "  run <file>          : Execute JS, TS, ESM, or Rudy script\n"
           "  format [options] <f>: Format Rudy source code to canonical style\n"
           "  skills [name|install]: List or inspect 14 AI agent skills, or install to project\n"
           "  examples [path]     : Install / sync verified Rudy examples into ./examples/\n"
           "  rudy-examples [path]: Install / sync verified Rudy examples into ./rudy-examples/\n"
           "  build <file> -o <e> : Build self-contained standalone binary (.exe)\n"
           "  transpile <f> -o <c>: Transpile Rudy to standalone ANSI C / WASM\n"
           "  dev <file>          : Run dev server with live auto-reloading on save\n"
           "  pm [start|list|stop]: Zero-downtime process supervisor & daemon manager\n"
           "  pkg [init|add|list] : Universal polyglot package manager (Rudy, npm, pip, go, cargo, composer, gem)\n"
           "  lsp / --lsp         : Launch Language Server Protocol (JSON-RPC 2.0) daemon\n"
           "  bench <file> [runs] : Benchmark script execution throughput & GC\n"
           "  test [path] [opts]  : Discover and run unittest test suites (-v, -f, --fail-fast, --json)\n"
           "  doc <file>          : Generate Markdown documentation from source\n"
           "  check <file>        : Validate static syntax and types\n"
           "  embed [dir] [opts]  : Semantic codebase AST embedding & vector search\n"
           "  e2e [dir] [options] : Autonomous in-memory headless AI E2E test runner\n"
           "  model <info|bench>  : Inspect, benchmark, or compress neural models\n"
           "  run-model <f.rmdl>  : Generate text or execute inference on .rmdl/.rasm\n"
           "  serve <model> [opts]: Launch OpenAI-compatible HTTP & SSE streaming inference server\n"
           "  convert <in> -o <out>: Unified auto-detect model converter (.gguf, .rmdl, .safetensors, .mlx, .onnx)\n"
           "  gguf-to-rmdl <in> -o: Convert GGUF model to native RMDL format (default q4_k_m)\n"
           "  rmdl-to-gguf <in> -o: Convert native RMDL model to GGUF format (-q q8_0|q4_0|f16|f32)\n"
           "  safetensors-to-rmdl : Convert SafeTensors model to native RMDL format\n"
           "  rmdl-to-safetensors : Convert native RMDL model to Hugging Face SafeTensors (-q f16|bf16|f32)\n"
           "  mlx-to-rmdl <in> -o : Convert Apple MLX SafeTensors directory to RMDL format\n"
           "  rmdl-to-mlx <in> -o : Convert native RMDL model to Apple MLX model directory\n"
           "  onnx-to-rmdl <in> -o: Convert ONNX Protobuf graph to native RMDL format\n"
           "  rmdl-to-onnx <in> -o: Convert native RMDL model to standard ONNX Protobuf graph\n"
           "  train-lora <model>  : Train local rank-adaptive LoRA adapter for RMDL model\n"
           "  svd-lora <student>  : Extract residual LoRA adapter via Truncated SVD\n"
           "  model-to-asm <f> -o : AOT Neural Assembly compiler (.rmdl to .rasm)\n"
           "  run-asm <f.rasm>    : Standalone assembly neural inference runner\n"
           "  train-asm <f.rasm>  : In-place SGD neural assembly trainer\n"
           "  audit [dir] [opts]  : Fullstack AST integrity auditor & auto-healer\n"
           "  js <file.js>        : Execute JavaScript ES2023+ (QuickJS-NG engine)\n"
           "  flutter <file.dart> : Execute Flutter / Dart application\n"
           "  rn <file>           : Execute React Native mobile application\n"
           "  web                 : Micro-web framework, route guards & middlewares\n"
           "  edge [init|build|dev]: Serverless Edge & Cloudflare Workers runtime\n"
           "  rsi <cmd> [options] : Recursive Self-Improvement (retrain, eval, tasks, benchmark)\n"
           "  unpack              : Tuple, sequence & extended star unpacking reference\n");

    if (showAll) {
        printf("\n--------------------------------------------------\n\n");
        printCliHelp(true, false, false);
        printf("\n--------------------------------------------------\n\n");
        printCliHelp(false, true, false);
    }
}

void printSubcommandHelp(const char* sub) {
    if (sub == NULL || strlen(sub) == 0) {
        printCliHelp(false, false, false);
        return;
    }

    if (strcmp(sub, "rsi") == 0) {
        printf("Rudy Recursive Self-Improvement Framework (`rudy rsi`):\n\n"
               "Usage:\n"
               "  rudy rsi <command> [options]\n\n"
               "Commands:\n"
               "  retrain-minicpm    : Dedicated GPU-accelerated MiniCPM retraining (alias: retrain)\n"
               "  run                : Multi-generation recursive self-improvement loop\n"
               "  eval               : Evaluate capability score across benchmark tasks\n"
               "  benchmark          : End-to-end multi-generation benchmark\n"
               "  merge              : Fuse LoRA adapter into base model weights\n"
               "  tasks              : List or inspect registered benchmark tasks\n"
               "  dashboard          : Export interactive HTML visualizer\n"
               "  version            : Print RSI engine version\n");
        return;
    }

    if (strcmp(sub, "pkg") == 0) {
        printf("Rudy Package Manager (`rudy pkg`):\n\n"
               "Usage:\n"
               "  rudy pkg init [name]          : Initialize rudy.toml and rudy_package.json\n"
               "  rudy pkg add <package>        : Install package into rudy_modules/\n"
               "  rudy pkg install              : Install all dependencies in manifest\n"
               "  rudy pkg remove <name>        : Remove an installed package\n"
               "  rudy pkg list                 : List locally installed packages\n"
               "  rudy pkg run <script>         : Execute a defined package script\n"
               "  rudy pkg publish              : Bundle and publish to Rudy Global Registry\n\n"
               "Polyglot Ecosystem Prefixes:\n"
               "  npm:<pkg>, pip:<pkg>, go:<module>, cargo:<crate>, composer:<pkg>, gem:<gem>\n");
    } else if (strcmp(sub, "pm") == 0) {
        printf("Rudy Process Supervisor (`rudy pm`):\n\n"
               "Usage:\n"
               "  rudy pm start <file.rdy>      : Start a script under high-availability supervisor\n"
               "  rudy pm list                  : Show all active worker cluster processes\n"
               "  rudy pm restart <id/all>      : Zero-downtime rolling reload\n"
               "  rudy pm stop <id/all>         : Send graceful SIGTERM shutdown\n"
               "  rudy pm logs <id>             : Stream stdout/stderr aggregated logs\n");
    } else if (strcmp(sub, "web") == 0) {
        printf("Rudy Micro-Web Framework (`import web`):\n\n"
               "Usage in Rudy:\n"
               "  app = web.App()                   : Create high-performance web app\n"
               "  app.use(web.cors())               : Attach CORS headers middleware\n"
               "  app.use(web.jwt_auth(secret))     : RFC 7519 HMAC-SHA256 JWT Auth Guard\n"
               "  app.use(web.request_id())         : Monotonic X-Request-Id correlation tracing\n"
               "  app.use(web.ip_filter(opts))      : Client IP allow/deny access guard\n"
               "  app.get(path, g1, g2, handler)    : Variadic per-route guards with short-circuit\n"
               "  c.json(data, 200) / c.html(...)   : Send JSON / HTML SSR response\n"
               "  c.redirect(url, 302)              : Send HTTP redirect\n");
    } else if (strcmp(sub, "lsp") == 0) {
        printf("Rudy Language Server Protocol (`rudy lsp` / `rudy --lsp`):\n\n"
               "Usage:\n"
               "  rudy lsp                      : Start JSON-RPC 2.0 language server on stdio\n"
               "  rudy check <file.rdy>         : Perform offline static syntax check\n");
    } else if (strcmp(sub, "build") == 0) {
        printf("Rudy Standalone Binary Bundler (`rudy build`):\n\n"
               "Usage: rudy build <file.rdy> -o <out.exe>\n");
    } else if (strcmp(sub, "transpile") == 0) {
        printf("Rudy C / WASM Transpiler (`rudy transpile`):\n\n"
               "Usage: rudy transpile <file.rdy> -o <out.c>\n");
    } else if (strcmp(sub, "dev") == 0) {
        printf("Rudy Fast Refresh Dev Server (`rudy dev`):\n\n"
               "Usage: rudy dev <file.rdy> (auto-reloading on file change)\n");
    } else if (strcmp(sub, "format") == 0) {
        printf("Rudy Code Formatter (`rudy format`):\n\n"
               "Usage:\n"
               "  rudy format <file.rdy>        : Print formatted code to stdout\n"
               "  rudy format -i <file.rdy>     : Overwrite and format file in-place\n"
               "  rudy format --check <file.rdy>: Exit 0 if formatted, 1 if not\n");
    } else if (strcmp(sub, "bench") == 0) {
        printf("Rudy Benchmark Runner (`rudy bench`):\n\n"
               "Usage: rudy bench <file.rdy> [runs]\n");
    } else if (strcmp(sub, "test") == 0) {
        printf("Rudy Test Runner (`rudy test`):\n\n"
               "Usage:\n"
               "  rudy test [path] [options]    : Discover and execute Rudy test suites\n"
               "Options:\n"
               "  -v, --verbose                 : Show detailed execution time and traces\n"
               "  -f, --filter <str>            : Only run test files matching pattern\n"
               "  --fail-fast                   : Abort immediately on the first failed test file\n"
               "  --json                        : Output test discovery and results in JSON format\n");
    } else if (strcmp(sub, "examples") == 0 || strcmp(sub, "rudy-examples") == 0) {
        printf("Rudy Verified Examples Installer (`rudy %s`):\n\n"
               "Usage:\n"
               "  rudy %s [path]                      : Install/sync examples into <path>/%s/\n"
               "  rudy skills examples [path]         : Alias via skills subcommand\n"
               "  rudy skills download-examples [path]: Force download examples from GitHub repository\n"
               "  rudy skills install --examples      : Install all 14 skills + ./examples/\n"
               "  rudy skills install --rudy-examples : Install all 14 skills + ./rudy-examples/\n",
               sub, sub, sub);
    } else if (strcmp(sub, "embed") == 0) {
        printf("Rudy Semantic Codebase AST Embedding (`rudy embed`):\n\n"
               "Usage:\n"
               "  rudy embed [dir]              : Extract and index 64D AST entities and check routes\n"
               "  rudy embed [dir] --search=<q> : Semantic vector search across indexed AST entities\n"
               "  rudy embed [dir] --top=<k>    : Maximum number of top matching entities to return\n");
    } else if (strcmp(sub, "e2e") == 0) {
        printf("Rudy Autonomous AI E2E Runner (`rudy e2e`):\n\n"
               "Usage:\n"
               "  rudy e2e [dir]                : Discover and execute headless fullstack user journeys\n"
               "  rudy e2e [dir] -q, --quiet    : Suppress step details and output summary only\n");
    } else if (strcmp(sub, "audit") == 0) {
        printf("Rudy Fullstack AST Integrity Auditor & Auto-Healer (`rudy audit`):\n\n"
               "Usage:\n"
               "  rudy audit [dir]              : Audit routes, actions, method mismatches and security gaps\n"
               "  rudy audit [dir] --auto-heal  : Recursively patch missing files and synthesize route handlers\n"
               "  rudy audit [dir] --apply-fix  : Patch missing endpoints directly into active server files\n"
               "  rudy audit [dir] --html       : Generate interactive visual HTML report\n"
               "  rudy audit [dir] --json       : Output audit findings in JSON format\n");
    } else if (strcmp(sub, "edge") == 0) {
        printf("Rudy Cloudflare Workers & Serverless Edge (`rudy edge`):\n\n"
               "Usage:\n"
               "  rudy edge init [project_name] : Scaffold new Cloudflare Workers + Rudy project\n"
               "  rudy edge build [file.rdy]    : Transpile Rudy and build WebAssembly (app.wasm)\n"
               "  rudy edge dev [file.rdy]      : Local Edge simulation server (KV, D1, CORS hot-reload)\n");
    } else if (strcmp(sub, "skills") == 0 || strcmp(sub, "skill") == 0) {
        printSkillsHelp();
    } else if (strcmp(sub, "doctor") == 0) {
        printf("Rudy Environment & Toolchain Diagnostics (`rudy doctor`):\n\n"
               "Usage:\n"
               "  rudy doctor                   : Run complete system & toolchain health check\n"
               "  rudy doctor -v, --verbose     : Show detailed system paths and versions\n"
               "  rudy doctor --project [dir]   : Audit project manifests and validate scripts\n"
               "  rudy doctor --fix             : Automatically repair missing project files\n");
    } else if (strcmp(sub, "model") == 0 || strcmp(sub, "run-model") == 0 || strcmp(sub, "compress-model") == 0) {
        printf("Rudy Binary AI Model CLI (`rudy model` / `rudy run-model`):\n\n"
               "Usage:\n"
               "  rudy run-model <f.rmdl> --prompt <text> : Generate text response from model\n"
               "  rudy model info <file.rmdl>            : Inspect layers, parameters & precision\n"
               "  rudy model bench <file.rmdl>           : Benchmark inference latency & tokens/sec\n"
               "  rudy model compress <in> -o <out>      : Quantize weights (--quant int4|int8|bit1)\n");
    } else if (strcmp(sub, "model-to-asm") == 0 || strcmp(sub, "run-asm") == 0 || strcmp(sub, "train-asm") == 0 || strcmp(sub, "asm") == 0) {
        printf("Rudy Neural Assembly CLI (`rudy model-to-asm`, `run-asm`, `train-asm`):\n\n"
               "Usage:\n"
               "  rudy model-to-asm <in.rmdl> -o <out.rasm> : Compile .rmdl to standalone assembly\n"
               "  rudy run-asm <file.rasm> [--bench]        : Execute inference or throughput benchmark\n"
               "  rudy run-asm <file.rasm> --prompt <text>  : Autoregressive text generation\n"
               "  rudy train-asm <f.rasm> --epochs N --lr F : In-place SGD training in assembly\n");
    } else if (strcmp(sub, "unpack") == 0 || strcmp(sub, "syntax") == 0) {
        printf("Rudy Tuple & Sequence Unpacking Reference (`a, *rest = seq`):\n\n"
               "Grammar & Patterns:\n"
               "  a, b = 10, 20                      : Multiple assignment & swap (a, b = b, a)\n"
               "  (lat, lon) = (12.5, 45.8)          : Parenthesized tuple unpacking\n"
               "  [width, height] = [1920, 1080]     : Bracketed list unpacking\n"
               "  first, *rest = [1, 2, 3, 4]        : Extended unpacking (*rest absorbs remainder)\n"
               "  *head, tail = [10, 20, 30]         : Leading starred unpack target\n"
               "  start, *mid, stop = [1..5]         : Middle starred unpack target\n"
               "  [x + y for x, y in pairs]          : List / dict comprehension unpacking\n"
               "  for student, *scores in gradebook: : For-loop unpacking with star targets\n");
    } else {
        printf("Unknown subcommand: '%s'. Run 'rudy --help' for a full list.\n", sub);
    }
}
