
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testComplexSuite(void) {
    printf("Running Complex Numbers Test Suite...\n");

    const char* code =
        "c1 = 3 + 4j\n"
        "c2 = complex(1, 2)\n"
        "if not c1:\n"
        "    raise \"FAIL: complex truthiness\"\n"
        "\n"
        "c3 = c1 + c2\n"
        "if c3 != 4 + 6j:\n"
        "    raise \"FAIL: complex addition\"\n"
        "\n"
        "c4 = c1 - c2\n"
        "if c4 != 2 + 2j:\n"
        "    raise \"FAIL: complex subtraction\"\n"
        "\n"
        "c0 = complex()\n"
        "if c0:\n"
        "    raise \"FAIL: complex() truthiness\"\n"
        "\n"
        "print(\"  [PASS] Complex numbers verified\")\n"
        ;

    initVM();
    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("testComplexSuite FAILED with result %d\n", result);
        exit(1);
    }
    freeVM();
}

