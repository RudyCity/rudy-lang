#include "rudy/common.h"
#include "rudy/compiler.h"
#include "rudy/repl.h"
#include "rudy/vm.h"

static void printHelp(void) {
    printf("Usage: rudy [options] [script [args]]\n\n");
    printf("Options:\n");
    printf("  -e <code>      Execute the given code directly\n");
    printf("  --profile <f>  Run script and print execution profile summary\n");
    printf("  -c <file.rdy>  Compile script to bytecode file (.rdyc)\n");
    printf("  -v, --version  Display Rudy version\n");
    printf("  -h, --help     Display this help message\n");
    printf("  <script.rdy>   Execute script file\n");
    printf("  (no args)      Start interactive REPL\n");
}

static void printVersion(void) {
    printf("Rudy %s (%s)\n", RUDY_VERSION, "Windows x64");
}

int main(int argc, const char* argv[]) {
    initVM();

    if (argc == 1) {
        repl();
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
        } else if (strcmp(argv[1], "-c") == 0) {
            char rdycPath[512];
            snprintf(rdycPath, sizeof(rdycPath), "%sc", argv[2]);
            // Read source and compile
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
        } else {
            printHelp();
        }
    } else {
        printHelp();
    }

    freeVM();
    return 0;
}
