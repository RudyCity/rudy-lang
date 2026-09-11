#include "rudy/common.h"
#include "rudy/tooling/cli.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#ifdef _WIN32
#include <process.h>
#define setenv(k,v,o) _putenv_s(k,v)
#define unsetenv(k) _putenv_s(k,"")
#endif

void testCliInitRuntimeSuite(void) {
    printf("Running Default Runtime Init Script Suite (v7.198.0)...\n");
    initVM();

    /* 1. Test CLI Option Parsing */
    {
        RudyCliOptions opts;
        initCliOptions(&opts);
        assert(!opts.noInit);

        const char* argv1[] = {"rudy", "--no-init", "-c", "print('test')"};
        int res1 = parseCliOptions(4, argv1, &opts);
        (void)res1;
        assert(res1 == 0);
        assert(opts.noInit == true);
        assert(opts.commandStr != NULL && strcmp(opts.commandStr, "print('test')") == 0);
    }

    /* 2. Test runDefaultInitScript with RUDY_INIT env var */
    {
        const char* tempFile = "scratch_test_init_suite.rdy";
        FILE* f = fopen(tempFile, "w");
        assert(f != NULL);
        fputs("global_init_marker = 42000\n", f);
        fclose(f);

        /* Set environment variable */
        setenv("RUDY_INIT", tempFile, 1);

        /* Case A: Normal invocation with noInit = false */
        {
            RudyCliOptions opts;
            initCliOptions(&opts);
            runDefaultInitScript(&opts);

            Value val;
            bool found = tableGet(&vm.globals, copyString("global_init_marker", 18), &val);
            (void)found;
            assert(found);
            assert(IS_NUMBER(val));
            assert(AS_NUMBER(val) == 42000.0);
        }

        /* Case B: Invocation with noInit = true (should skip) */
        {
            /* Reset the global */
            tableDelete(&vm.globals, copyString("global_init_marker", 18));

            RudyCliOptions opts;
            initCliOptions(&opts);
            opts.noInit = true;
            runDefaultInitScript(&opts);

            Value val;
            bool found = tableGet(&vm.globals, copyString("global_init_marker", 18), &val);
            (void)found;
            assert(!found);
        }

        /* Case C: Invocation with isolated = true (should skip) */
        {
            RudyCliOptions opts;
            initCliOptions(&opts);
            opts.isolated = true;
            runDefaultInitScript(&opts);

            Value val;
            bool found = tableGet(&vm.globals, copyString("global_init_marker", 18), &val);
            (void)found;
            assert(!found);
        }

        /* Clean up */
        unsetenv("RUDY_INIT");
        remove(tempFile);
    }

    /* 3. Test non-fatal error handling on missing file */
    {
        setenv("RUDY_INIT", "non_existent_file_xyz_12345.rdy", 1);
        RudyCliOptions opts;
        initCliOptions(&opts);
        /* Must not crash or raise fatal error */
        runDefaultInitScript(&opts);
        unsetenv("RUDY_INIT");
    }

    freeVM();
    printf("Default Runtime Init Script Suite passed successfully.\n");
}
