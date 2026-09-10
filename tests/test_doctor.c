#include "rudy/tooling/doctor.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s) at %s:%d\n", (msg), #cond, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

void testDoctorDiagnostics(void) {
    printf("Running testDoctorDiagnostics (Environment & Toolchain Diagnostics Suite)...\n");
    initVM();

    /* 1. Test Doctor Options Parsing */
    {
        RudyDoctorOptions opts;
        initDoctorOptions(&opts);
        TEST_ASSERT(!opts.verbose, "default verbose should be false");
        TEST_ASSERT(!opts.projectAudit, "default projectAudit should be false");
        TEST_ASSERT(!opts.autoFix, "default autoFix should be false");
        TEST_ASSERT(strcmp(opts.projectDir, ".") == 0, "default projectDir should be .");

        const char* argv1[] = { "rudy", "doctor", "-v", "--fix" };
        int res1 = parseDoctorOptions(4, argv1, &opts);
        TEST_ASSERT(res1 == 0, "parseDoctorOptions -v --fix should succeed");
        TEST_ASSERT(opts.verbose == true, "opts.verbose should be true");
        TEST_ASSERT(opts.autoFix == true, "opts.autoFix should be true");

        const char* argv2[] = { "rudy", "doctor", "--project", "examples" };
        int res2 = parseDoctorOptions(4, argv2, &opts);
        TEST_ASSERT(res2 == 0, "parseDoctorOptions --project examples should succeed");
        TEST_ASSERT(opts.projectAudit == true, "opts.projectAudit should be true");
        TEST_ASSERT(strcmp(opts.projectDir, "examples") == 0, "opts.projectDir should be examples");

        const char* argvHelp[] = { "rudy", "doctor", "--help" };
        int resHelp = parseDoctorOptions(3, argvHelp, &opts);
        TEST_ASSERT(resHelp == 1, "--help should return 1 for clean exit");

        const char* argvInvalid[] = { "rudy", "doctor", "--unknown-flag-xyz" };
        int resInvalid = parseDoctorOptions(3, argvInvalid, &opts);
        TEST_ASSERT(resInvalid == -1, "unknown flag should return -1");
    }

    /* 2. Test Doctor Diagnostics Execution (Standard & Core Checks) */
    {
        RudyDoctorOptions opts;
        initDoctorOptions(&opts);
        opts.verbose = false;

        RudyDoctorReport report;
        int exitCode = runDoctorDiagnostics(&opts, &report);
        (void)exitCode;

        /* Core runtime and categories must be checked */
        TEST_ASSERT(report.totalCategories >= 5, "at least 5 diagnostic categories required");
        TEST_ASSERT(report.passedCategories >= 1, "at least 1 category must pass");
        printf("  Total diagnostic categories probed: %d (Passed: %d, Warnings: %d)\n",
               report.totalCategories, report.passedCategories, report.warningCount);
    }

    /* 3. Test Project Workspace Audit on examples/ */
    {
        RudyDoctorOptions opts;
        initDoctorOptions(&opts);
        opts.projectAudit = true;
        opts.projectDir = "examples";
        opts.verbose = false;

        RudyDoctorReport report;
        int exitCode = runDoctorDiagnostics(&opts, &report);
        (void)exitCode;

        TEST_ASSERT(report.scriptsScanned > 0, "examples/ should contain .rdy scripts");
        TEST_ASSERT(report.scriptErrors == 0, "all example scripts must have zero syntax errors");
        printf("  Project script audit on 'examples/': verified %d scripts without syntax errors\n",
               report.scriptsScanned);
    }

    freeVM();
    printf("testDoctorDiagnostics passed successfully.\n\n");
}
