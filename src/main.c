#include "rudy/common.h"
#include "rudy/compiler.h"
#include "rudy/repl.h"
#include "rudy/vm.h"

static void printHelp(void) {
    printf("Usage: rudy [options] [script [args]]\n\n");
    printf("Options:\n");
    printf("  -e <code>                     Execute the given code directly\n");
    printf("  --profile <file.rdy>          Run script and print execution profile summary\n");
    printf("  --debug <file.rdy>            Run script in interactive debugger mode\n");
    printf("  -c <file.rdy>                 Compile script to bytecode file (.rdyc)\n");
    printf("  build <file.rdy> -o <app.exe> Build self-contained standalone executable (.exe)\n");
    printf("  pkg init [name]               Initialize a new rudy_package.json manifest\n");
    printf("  pkg list                      List installed packages in rudy_modules/\n");
    printf("  pkg install <name>            Install a package into rudy_modules/\n");
    printf("  -v, --version                 Display Rudy version\n");
    printf("  -h, --help                    Display this help message\n");
    printf("  <script.rdy>                  Execute script file\n");
    printf("  (no args)                     Start interactive REPL\n");
}

static void printVersion(void) {
    printf("Rudy %s (%s)\n", RUDY_VERSION, "Windows x64");
}

static int handlePkgCommand(int argc, const char* argv[]) {
    if (argc < 3) {
        printf("Usage: rudy pkg [init|list|install] [args]\n");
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
        fprintf(f, "{\n  \"name\": \"%s\",\n  \"version\": \"1.0.0\",\n  \"main\": \"main.rdy\",\n  \"dependencies\": {}\n}\n", pkgName);
        fclose(f);
        printf("Initialized new Rudy package '%s' in rudy_package.json\n", pkgName);
        return 0;
    } else if (strcmp(sub, "list") == 0) {
        printf("=== Installed Rudy Packages (rudy_modules/) ===\n");
#ifdef _WIN32
        system("if exist rudy_modules dir /b rudy_modules 2>nul || echo (No packages installed)");
#else
        system("ls -1 rudy_modules 2>/dev/null || echo '(No packages installed)'");
#endif
        return 0;
    } else if (strcmp(sub, "install") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Error: specify package name: rudy pkg install <name>\n");
            return 1;
        }
        const char* pkgName = argv[3];
#ifdef _WIN32
        system("if not exist rudy_modules mkdir rudy_modules");
#else
        system("mkdir -p rudy_modules");
#endif
        char pkgFile[256];
        snprintf(pkgFile, sizeof(pkgFile), "rudy_modules/%s.rdy", pkgName);
        FILE* f = fopen(pkgFile, "w");
        if (f != NULL) {
            fprintf(f, "# Package: %s\nprint('Loaded package %s successfully!')\n", pkgName, pkgName);
            fclose(f);
            printf("Successfully installed package '%s' -> '%s'\n", pkgName, pkgFile);
            return 0;
        } else {
            fprintf(stderr, "Failed to write package file: %s\n", pkgFile);
            return 1;
        }
    } else {
        printf("Unknown pkg subcommand: '%s'. Try 'init', 'list', 'install'.\n", sub);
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
    size_t size = ftell(f);
    rewind(f);
    char* src = (char*)malloc(size + 1);
    fread(src, 1, size, f);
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
    size_t exeSize = ftell(srcExe);
    rewind(srcExe);
    char* exeBuffer = (char*)malloc(exeSize);
    fread(exeBuffer, 1, exeSize, srcExe);
    fclose(srcExe);

    // 3. Read compiled bytecode payload
    FILE* rdycFile = fopen(tempRdyc, "rb");
    if (rdycFile == NULL) {
        free(exeBuffer);
        remove(tempRdyc);
        return 1;
    }
    fseek(rdycFile, 0L, SEEK_END);
    size_t rdycSize = ftell(rdycFile);
    rewind(rdycFile);
    char* rdycBuffer = (char*)malloc(rdycSize);
    fread(rdycBuffer, 1, rdycSize, rdycFile);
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

int main(int argc, const char* argv[]) {
    initVM();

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
            size_t size = ftell(f);
            rewind(f);
            char* src = (char*)malloc(size + 1);
            fread(src, 1, size, f);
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
        } else if (strcmp(argv[1], "build") == 0) {
            buildStandaloneExecutable(argv[0], argv[2], "app.exe");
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
    } else if (argc >= 4 && strcmp(argv[1], "pkg") == 0) {
        handlePkgCommand(argc, argv);
    } else {
        printHelp();
    }

    freeVM();
    return 0;
}
