// =============================================================================
// test_suite_vm_registry_lifecycle.c - VM Registry Lifecycle Suite (Task 51)
// =============================================================================
// Regression for the heap-use-after-free found by the Task 50 ASan leg:
// C-static registries (the react server-action registry; the http router
// root) kept GC objects from a torn-down VM heap, and the NEXT VM's first
// collection read them through markRoots. This suite forces that sequence
// deterministically: VM #1 registers server actions, freeVM releases the
// whole heap, VM #2 collects garbage and runs allocation churn, VM #3
// re-registers into the lazily re-initialized registry. Under
// AddressSanitizer any stale read aborts the run; on the fixed tree all
// three lifetimes pass.
// =============================================================================

#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"

#include <stdio.h>

#define CHECK_OK(expr, msg) do { \
    InterpretResult r = (expr); \
    if (r != INTERPRET_OK) { \
        printf("FAIL: %s (at %s:%d)\n", msg, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testVmRegistryLifecycleSuite(void) {
    printf("Running VM Registry Lifecycle Suite (Suite #223)...\n");

    /* VM lifetime #1: populate the C-static server-action registry. */
    initVM();
    const char* registerScript =
        "import react\n"
        "def handler_a(payload):\n"
        "    return {'ok': 1, 'echo': payload['x']}\n"
        "a = react.server_action(handler_a, 't51_action_one')\n"
        "assert a['$$typeof'] == 'react.server_action', 'T51 action A descriptor'\n"
        "b = react.server_action(handler_a, 't51_action_two')\n"
        "assert b['action_id'] != a['action_id'], 'T51 action ids must differ'\n";
    CHECK_OK(interpret(registerScript), "T51 VM#1 server-action registration failed!");
    freeVM(); /* releases every object the registry pointed at (pre-fix) */

    /* VM lifetime #2: collect immediately, then force allocation churn. */
    initVM();
    collectGarbage(); /* deterministic markRoots sweep over every root */
    const char* churnScript =
        "acc = 0\n"
        "for i in range(25000):\n"
        "    d = {'k': i, 'pad': 'abcdefgh'}\n"
        "    acc = acc + d['k']\n"
        "assert acc > 0, 'T51 allocation churn must run'\n";
    CHECK_OK(interpret(churnScript), "T51 VM#2 allocation churn failed!");
    freeVM();

    /* VM lifetime #3: the reset registry must lazily re-initialize. */
    initVM();
    const char* reuseScript =
        "import react\n"
        "def handler_b(payload):\n"
        "    return {'r': 7}\n"
        "c = react.server_action(handler_b, 't51_reuse')\n"
        "assert c['$$typeof'] == 'react.server_action', 'T51 registry usable after reset'\n";
    CHECK_OK(interpret(reuseScript), "T51 VM#3 registry re-registration failed!");
    collectGarbage(); /* must mark the NEW registry entries, all live */
    freeVM();

    printf("VM Registry Lifecycle Suite: ALL ASSERTIONS PASSED!\n");
}
