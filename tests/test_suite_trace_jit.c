#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/runtime/jit.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* P3-1: Trace JIT for hot bytecode loops. Behavioral parity is asserted
 * unconditionally (the ASan suite must stay a scalar oracle); the
 * trace-specific counters are only asserted when the JIT is actually
 * live on this build. */

static void fail(const char* what, int code) {
    printf("Trace JIT suite FAILED: %s (code %d)\n", what, code);
    exit(1);
}

static void runOk(const char* code) {
    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) fail(code, (int)res);
}

void testTraceJitSuite(void) {
    printf("Running Trace JIT (P3-1) Test Suite...\n");

    initVM();
    jitSetEnabled(true); /* default; keep initVM-agnostic */

    /* T1: hot while-loop, int arithmetic only. Closed-form check. */
    runOk(
        "s = 0\n"
        "i = 0\n"
        "n = 2000000\n"
        "while i < n:\n"
        "    s = s + i\n"
        "    i += 1\n"
        "if s != 1999999000000:\n"
        "    raise 'FAIL: T1 while-loop sum'\n"
        "if i != 2000000:\n"
        "    raise 'FAIL: T1 while-loop counter'\n");

    /* T2: for-range loop (benchmarks/06 shape: s + i*i). */
    runOk(
        "def hot(n):\n"
        "    s = 0\n"
        "    for i in range(0, n):\n"
        "        s = s + i * i\n"
        "    return s\n"
        "r = hot(300000)\n"
        "if r != 8999955000050000:\n"
        "    raise 'FAIL: T2 for-range sum'\n");

    /* T3: entry-guard type change — same function traced for int, then run
     * with a float live-in slot (guard must side-exit per iteration and the
     * interpreter must still produce the exact result). */
    runOk(
        "def acc(v, n):\n"
        "    i = 0\n"
        "    while i < n:\n"
        "        v = v + 1\n"
        "        i += 1\n"
        "    return v\n"
        "a = acc(0, 400000)\n"
        "b = acc(0.5, 400000)\n"
        "c = acc(0, 100)\n"
        "if a != 400000:\n"
        "    raise 'FAIL: T3 int accumulator'\n"
        "if b != 400000.5:\n"
        "    raise 'FAIL: T3 float guard-miss accumulator'\n"
        "if c != 100:\n"
        "    raise 'FAIL: T3 re-entry after guard misses'\n");

    /* T4: mid-trace division-by-zero guard — the native trace must side-exit
     * at the DIVIDE and the interpreter must raise exactly the same
     * ZeroDivisionError the fully-interpreted run would. */
    runOk(
        "res = 0\n"
        "try:\n"
        "    i = 0\n"
        "    while i < 300000:\n"
        "        x = 100 / (200000 - i)\n"
        "        res = 1\n"
        "        i += 1\n"
        "except ZeroDivisionError:\n"
        "    res = -1\n"
        "if res != -1:\n"
        "    raise 'FAIL: T4 div-by-zero must raise inside traced loop'\n");

    /* T5: loops with calls in the body are rejected but stay correct. */
    runOk(
        "def double(x):\n"
        "    return x * 2\n"
        "s = 0\n"
        "for i in range(0, 300000):\n"
        "    s = s + double(i)\n"
        "if s != 89999700000:\n"
        "    raise 'FAIL: T5 rejected-trace loop sum'\n");

    /* T6: float arithmetic loop. */
    runOk(
        "s = 0.0\n"
        "i = 0.0\n"
        "while i < 200000.0:\n"
        "    s = s + i * 1.5\n"
        "    i += 1.0\n"
        "if s != 29999850000.0:\n"
        "    raise 'FAIL: T6 float loop sum'\n");

    /* T7: nested loops — inner and outer both go through the machinery. */
    runOk(
        "t = 0\n"
        "a = 0\n"
        "while a < 700:\n"
        "    b = 0\n"
        "    for j in range(0, 700):\n"
        "        t = t + 1\n"
        "        b += 1\n"
        "    a += 1\n"
        "if t != 490000:\n"
        "    raise 'FAIL: T7 nested loop total'\n"
        "if b != 700:\n"
        "    raise 'FAIL: T7 inner-loop residue'\n");

    /* T8: kill-switch — no traces may compile while disabled. */
    jitSetEnabled(false);
    {
        uint32_t tracesBefore = jitTraceCount();
        runOk(
            "q = 0\n"
            "k = 0\n"
            "while k < 200000:\n"
            "    q = q + 3\n"
            "    k += 1\n"
            "if q != 600000:\n"
            "    raise 'FAIL: T8 kill-switch loop sum'\n");
        if (jitTraceCount() != tracesBefore)
            fail("T8 traces compiled while disabled", 8);
        if (jitIsEnabled())
            fail("T8 jitIsEnabled after disable", 8);
    }
    jitSetEnabled(true);

    /* Trace-specific counters: only meaningful when the JIT is live. */
    if (jitIsEnabled()) {
        if (jitTraceCount() < 3)
            fail("expected several compiled traces", (int)jitTraceCount());
        if (jitTraceExecCount() < 1)
            fail("expected native trace executions", (int)jitTraceExecCount());
        if (jitTraceRejectCount() < 1)
            fail("expected the call-loop to be rejected", (int)jitTraceRejectCount());
    }

    freeVM();
    printf("Passed!\n\n");
}
