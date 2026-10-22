/*
 * tests/test_version_sync_runner.c
 *
 * Standalone main() for the `rudy_version_check` binary. The test
 * logic lives in test_version_sync.c (which is shared with the
 * main rudy_test runner); this file only provides the entry point
 * so the heavy interpreter sources do not need to link.
 *
 * Returns 0 on success, non-zero on drift.
 */

#include <stdio.h>

extern void testVersionSync(void);

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    testVersionSync();
    return 0;
}
