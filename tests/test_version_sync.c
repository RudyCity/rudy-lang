/*
 * tests/test_version_sync.c (v7.119.0)
 *
 * Verifies the Single Source of Truth rule: RUDY_VERSION in
 * include/rudy/common.h must be the only mutable version. If any
 * other location (README.md banner, CHANGELOG.md top entry) drifts,
 * this test fails.
 *
 * This is the build-time guard that catches drift the auto-bump
 * workflow missed. It is wired into the main rudy_test runner
 * (test_runner.c) and is also built as a standalone
 * `rudy_version_check` binary via a separate main file
 * (tests/test_version_sync_runner.c).
 *
 * Per-feature docs that mention "v7.7.0 introduced X" are
 * intentionally NOT checked - they document history.
 */

#include "rudy/common.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Assert helpers. The existing test_runner.c uses the same
 * exit-on-fail pattern; we do not pull in a real test framework
 * to keep the dependency surface minimal.
 */
#define ASSERT_TRUE(cond, msg) do {                                          \
    if (!(cond)) {                                                           \
        printf("FAIL: %s\n  %s\n  at %s:%d\n",                               \
               msg, #cond, __FILE__, __LINE__);                              \
        exit(1);                                                              \
    }                                                                        \
} while (0)

#define ASSERT_EQ_STR(a, b, msg) do {                                        \
    if (strcmp((a), (b)) != 0) {                                             \
        printf("FAIL: %s\n  expected: %s\n  actual:   %s\n  at %s:%d\n",     \
               msg, (b), (a), __FILE__, __LINE__);                           \
        exit(1);                                                              \
    }                                                                        \
} while (0)

/* Walk up from cwd looking for the repo root (which contains
 * include/rudy/common.h). Returns a path prefix on success, or
 * 0 if not found within 6 levels.
 *
 * Writes the result into the caller-provided buffer.
 */
static int findRepoRoot(char* out, size_t outsz) {
    const char* candidates[] = {
        ".",
        "..",
        "../..",
        "../../..",
        "../../../..",
        "../../../../..",
        NULL
    };
    for (int i = 0; candidates[i] != NULL; i++) {
        char marker[1024];
        snprintf(marker, sizeof(marker), "%s/include/rudy/common.h", candidates[i]);
        FILE* f = fopen(marker, "r");
        if (f != NULL) {
            fclose(f);
            snprintf(out, outsz, "%s", candidates[i]);
            return 1;
        }
    }
    return 0;
}

/* Read entire file into a heap-allocated, NUL-terminated buffer.
 * Caller must free. Returns NULL on failure.
 */
static char* slurp(const char* path) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char* buf = (char*)malloc((size_t)sz + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if ((long)n != sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    return buf;
}

/* Find the first "vX.Y.Z" or "[X.Y.Z]" in `haystack` and copy the
 * version part into `out` (size `outsz`). Returns 1 on success, 0
 * if no match.
 */
static int findVersion(const char* haystack, const char* prefix,
                       char* out, size_t outsz) {
    const char* p = strstr(haystack, prefix);
    while (p != NULL) {
        p += strlen(prefix);
        size_t i = 0;
        const char* q = p;
        while (i + 1 < outsz && *q != '\0' &&
               ((*q >= '0' && *q <= '9') || *q == '.')) {
            out[i++] = *q++;
        }
        if (i > 0) {
            out[i] = '\0';
            return 1;
        }
        /* Skip non-version entries such as '## [Unreleased]'. */
        p = strstr(p, prefix);
    }
    out[0] = '\0';
    return 0;
}

/* Public entry point. Returns 0 on success, calls exit(1) on drift
 * (matching the existing test_runner.c convention).
 */
int testVersionSync(void) {
    printf("Running version-sync (single source of truth) test...\n");

    /* 1. RUDY_VERSION macro is the source of truth. */
    const char* truth = RUDY_VERSION;
    ASSERT_TRUE(truth != NULL && truth[0] != '\0', "RUDY_VERSION is empty");

    /* 2. Find repo root. */
    char root[1024];
    int rc = findRepoRoot(root, sizeof(root));
    ASSERT_TRUE(rc,
        "could not find repo root (include/rudy/common.h) from CWD");
    char path[2048];

    /* 3. README.md banner must contain v<truth>. */
    snprintf(path, sizeof(path), "%s/README.md", root);
    char* readme = slurp(path);
    ASSERT_TRUE(readme != NULL, "could not read README.md");
    char readmeVer[64];
    rc = findVersion(readme, "Key Features of Rudy v", readmeVer, sizeof(readmeVer));
    ASSERT_TRUE(rc, "README.md banner 'Key Features of Rudy vX.Y.Z' not found");
    ASSERT_EQ_STR(readmeVer, truth, "README.md banner is out of sync with RUDY_VERSION");
    free(readme);

    /* 4. CHANGELOG.md top entry must contain [truth]. */
    snprintf(path, sizeof(path), "%s/CHANGELOG.md", root);
    char* changelog = slurp(path);
    ASSERT_TRUE(changelog != NULL, "could not read CHANGELOG.md");
    char changelogVer[64];
    rc = findVersion(changelog, "## [", changelogVer, sizeof(changelogVer));
    ASSERT_TRUE(rc, "CHANGELOG.md top entry '## [X.Y.Z]' not found");
    ASSERT_EQ_STR(changelogVer, truth, "CHANGELOG.md top entry is out of sync with RUDY_VERSION");
    free(changelog);

    printf("  RUDY_VERSION = %s (matches README.md + CHANGELOG.md)\n", truth);
    printf("Version-sync test passed.\n");
    return 0;
}
