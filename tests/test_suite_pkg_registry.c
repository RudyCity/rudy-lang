/* Task 49: package registry honesty tests.
 *
 * Verifies that publish/search refuse to fake success (NOT_IMPLEMENTED,
 * exit code 2) when no real registry is configured, that unsafe package
 * names are rejected, and that the local-directory registry roundtrip
 * (publish -> install -> lock checksum -> verify) works with real SHA-256
 * integrity checks including corruption rejection and deterministic
 * archive builds.
 */
#include "rudy/tooling/pkg_registry.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

static void t49Mkdir(const char* dir) {
#ifdef _WIN32
    _mkdir(dir);
#else
    mkdir(dir, 0777);
#endif
}

static void t49Write(const char* path, const char* content) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    fwrite(content, 1, strlen(content), f);
    fclose(f);
}

void testPkgRegistrySuite(void) {
    printf("Running Package Registry Honesty Suite (Task 49)...\n");

    /* --- workspace: build/test_pkg_tmp/{mypkg,proj,reg} --- */
    t49Mkdir("build");
    t49Mkdir("build/test_pkg_tmp");
    t49Mkdir("build/test_pkg_tmp/mypkg");
    t49Mkdir("build/test_pkg_tmp/proj");

    t49Write("build/test_pkg_tmp/mypkg/rudy.toml",
             "[package]\nname = \"hello_pkg\"\nversion = \"1.2.3\"\nentry = \"main.rdy\"\n\n[dependencies]\n");
    t49Write("build/test_pkg_tmp/mypkg/main.rdy", "print('hello from package')\n");
    t49Write("build/test_pkg_tmp/mypkg/util.rdy", "def util_helper():\n    return 42\n");

    /* --- negative: publish without a real registry must NOT succeed --- */
    assert(pkgPublishPackage("build/test_pkg_tmp/mypkg", "hello_pkg", "1.2.3", NULL) == 2);
    assert(pkgPublishPackage("build/test_pkg_tmp/mypkg", "hello_pkg", "1.2.3",
                             "https://pkg.rudy.dev/api/v1") == 2);
    assert(pkgSearchRegistry("hello", NULL) == 2);

    /* --- negative: unsafe names are rejected before any IO --- */
    assert(pkgPublishPackage("build/test_pkg_tmp/mypkg", "../evil", "1.2.3",
                             "build/test_pkg_tmp/reg") == 1);

    /* --- positive: real publish into a local registry directory --- */
    assert(pkgPublishPackage("build/test_pkg_tmp/mypkg", "hello_pkg", "1.2.3",
                             "build/test_pkg_tmp/reg") == 0);

    /* --- deterministic build: same inputs -> identical archive hash --- */
    char sha[65];
    long long size = 0;
    assert(pkgBuildPackageArchive("build/test_pkg_tmp/mypkg",
                                  "build/test_pkg_tmp/proj/manual.rpkg", sha, &size) == 0);
    assert(size > 0);
    assert(strlen(sha) == 64);

    char sha2[65];
    long long size2 = 0;
    assert(pkgBuildPackageArchive("build/test_pkg_tmp/mypkg",
                                  "build/test_pkg_tmp/proj/manual2.rpkg", sha2, &size2) == 0);
    assert(size == size2);
    assert(strcmp(sha, sha2) == 0);

    /* --- lockfile with an UNVERIFIED checksum, then a real install --- */
    PkgManifest m;
    memset(&m, 0, sizeof(m));
    snprintf(m.name, sizeof(m.name), "proj");
    snprintf(m.version, sizeof(m.version), "0.1.0");
    snprintf(m.dependencies[0].name, sizeof(m.dependencies[0].name), "hello_pkg");
    snprintf(m.dependencies[0].constraint, sizeof(m.dependencies[0].constraint), "^1.0.0");
    m.dependencyCount = 1;
    assert(pkgResolvePubGrub(&m, "build/test_pkg_tmp/proj/rudy.lock"));

    char installedSha[65];
    assert(pkgInstallFromRegistry("hello_pkg", "build/test_pkg_tmp/reg",
                                  "build/test_pkg_tmp/proj",
                                  "build/test_pkg_tmp/proj/rudy.lock",
                                  installedSha) == 0);
    assert(strcmp(installedSha, sha) == 0); /* install hash == publish hash */

    /* unpacked content really exists on disk */
    FILE* f = fopen("build/test_pkg_tmp/proj/rudy_modules/hello_pkg/main.rdy", "rb");
    assert(f != NULL);
    char buf[64];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    buf[n] = '\0';
    fclose(f);
    assert(strstr(buf, "hello from package") != NULL);

    /* --- lockfile verify: real recompute, checksum now verified --- */
    int verified = 0, unverified = 0, failed = 0;
    assert(pkgVerifyLockfileEx("build/test_pkg_tmp/proj/rudy.lock",
                               "build/test_pkg_tmp/proj",
                               &verified, &unverified, &failed) == 0);
    assert(verified == 1);
    assert(failed == 0);

    /* --- negative: a corrupted artifact must fail verification --- */
    f = fopen("build/test_pkg_tmp/proj/rudy_modules/hello_pkg/package.rpkg", "r+b");
    assert(f != NULL);
    fseek(f, 20, SEEK_SET);
    int c = fgetc(f);
    fseek(f, 20, SEEK_SET);
    fputc(c ^ 0x5A, f);
    fclose(f);
    verified = unverified = failed = 0;
    assert(pkgVerifyLockfileEx("build/test_pkg_tmp/proj/rudy.lock",
                               "build/test_pkg_tmp/proj",
                               &verified, &unverified, &failed) == 1);
    assert(failed == 1);
    assert(verified == 0);

    /* --- positive: search against a real local registry --- */
    assert(pkgSearchRegistry("hello", "build/test_pkg_tmp/reg") == 0);

    /* --- cleanup --- */
#ifdef _WIN32
    int cleanupRc = system("rmdir /s /q build\\test_pkg_tmp >nul 2>&1");
#else
    int cleanupRc = system("rm -rf build/test_pkg_tmp >/dev/null 2>&1");
#endif
    (void)cleanupRc;   /* best-effort cleanup: system() is warn_unused_result */

    printf("Passed!\n\n");
}
