
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testBytesByteArraySuite(void) {
    printf("Running Bytes and Bytearray Test Suite...\n");

    const char* code =
        "b1 = b\"hello\"\n"
        "b2 = b\"hello\"\n"
        "if b1 != b2:\n"
        "    raise \"FAIL: bytes equality\"\n"
        "\n"
        "b3 = b\"\\x00\\x01\\x02\"\n"
        "if not b3:\n"
        "    raise \"FAIL: bytes truthiness\"\n"
        "\n"
        "ba1 = bytearray(b\"test\")\n"
        "if not ba1:\n"
        "    raise \"FAIL: bytearray truthiness\"\n"
        "\n"
        "ba2 = bytearray(b\"test\")\n"
        "if ba1 != ba2:\n"
        "    raise \"FAIL: bytearray equality\"\n"
        "\n"
        "b4 = bytes(5)\n"
        "b5 = bytes([104, 101, 108, 108, 111])\n"
        "print(\"  [PASS] Bytes & Bytearray verified\")\n"
        ;

    initVM();
    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("testBytesByteArraySuite FAILED with result %d\n", result);
        exit(1);
    }
    freeVM();
}

