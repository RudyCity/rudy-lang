#include "rudy/common.h"
#include "rudy/repl.h"
#include "rudy/vm.h"

static void printHelp(void) {
    printf("Usage: rudy [options] [script [args]]\n\n");
    printf("Options:\n");
    printf("  -e <code>    Execute the given code directly\n");
    printf("  -v, --version Display Rudy version\n");
    printf("  -h, --help    Display this help message\n");
    printf("  <script.rdy> Execute script file\n");
    printf("  (no args)    Start interactive REPL\n");
}

static void printVersion(void) {
    printf("Rudy %s\n", RUDY_VERSION);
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
    } else if (argc == 3 && strcmp(argv[1], "-e") == 0) {
        runString(argv[2]);
    } else {
        printHelp();
    }

    freeVM();
    return 0;
}
