
#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testBytesByteArraySuite(void) {
    printf("Running Bytes and Bytearray Test Suite...\n");

    const char* code =
        "import os\n"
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
        "\n"
        "ba3 = bytearray(b\"AB\")\n"
        "if ba3[0] != 65 or ba3[1] != 66:\n"
        "    raise \"FAIL: bytearray subscript get\"\n"
        "ba3[0] = 90\n"
        "if ba3[0] != 90:\n"
        "    raise \"FAIL: bytearray subscript set\"\n"
        "ba3.append(33)\n"
        "if len(ba3) != 3 or ba3[2] != 33:\n"
        "    raise \"FAIL: bytearray append\"\n"
        "ba3.extend(b\"xy\")\n"
        "if len(ba3) != 5 or ba3[3] != 120 or ba3[4] != 121:\n"
        "    raise \"FAIL: bytearray extend\"\n"
        "\n"
        "raw = bytes([0, 128, 255])\n"
        "if raw[0] != 0 or raw[1] != 128 or raw[2] != 255:\n"
        "    raise \"FAIL: bytes subscript get\"\n"
        "io_path = \"rudy_bytes_io_test.tmp\"\n"
        "writeFileBytes(io_path, raw)\n"
        "back = readFileBytes(io_path)\n"
        "if len(back) != 3 or back[1] != 128 or back[2] != 255:\n"
        "    raise \"FAIL: byte-exact file roundtrip\"\n"
        "os.remove(io_path)\n"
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

