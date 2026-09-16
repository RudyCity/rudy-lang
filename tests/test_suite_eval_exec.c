
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testEvalExecSuite(void) {
    printf("Running Dynamic Execution (eval/exec) Test Suite...\n");

    const char* code =
        "x = 10\n"
        "y = eval(\"x * 2 + 5\")\n"
        "if y != 25:\n"
        "    raise \"FAIL: eval arithmetic\"\n"
        "\n"
        "exec(\"z = y * 2\")\n"
        "if z != 50:\n"
        "    raise \"FAIL: exec global variable assignment\"\n"
        "\n"
        "def test_local_exec():\n"
        "    # Since exec runs in global scope for Phase 1, we expect side effects to go global\n"
        "    exec(\"w = 99\")\n"
        "test_local_exec()\n"
        "if w != 99:\n"
        "    raise \"FAIL: exec side effects in global scope\"\n"
        "print(\"  [PASS] Eval & Exec Dynamic Execution Verified\")\n"
        ;

    initVM(NULL);
    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("testEvalExecSuite FAILED with result %d\n", result);
        exit(1);
    }
    freeVM();
}

