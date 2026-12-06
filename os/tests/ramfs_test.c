/* Host-side unit test for the RudyOS in-memory filesystem.
 *
 * Build and run on the host (glibc provides memset/memcpy/strlen/strcmp):
 *   gcc -std=c11 -O2 -I os/include os/tests/ramfs_test.c os/kernel/ramfs.c \
 *       -o /tmp/ramfs_test && /tmp/ramfs_test
 *
 * os/kernel/ramfs.c itself stays freestanding and untouched by this file.
 */
#include <stdio.h>
#include <string.h>

#include "ramfs.h"

static int g_pass;
static int g_fail;

static void ok(const char *name, int cond)
{
    if (cond) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s\n", name);
        g_fail++;
    }
}

static void eqi(const char *name, int got, int want)
{
    if (got == want) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s (got %d, want %d)\n", name, got, want);
        g_fail++;
    }
}

static void eql(const char *name, unsigned long got, unsigned long want)
{
    if (got == want) {
        printf("PASS  %s\n", name);
        g_pass++;
    } else {
        printf("FAIL  %s (got %lu, want %lu)\n", name, got, want);
        g_fail++;
    }
}

/* Source blob for the arena tests. ramfs_add copies len bytes out of it, so it
 * must be at least as large as every blob handed over below. */
static u8 g_src[1024 * 1024 + 1];

/* Caller-owned buffer used for ramfs_add_external(). */
static u8 g_ext_blob[256];

static const char HELLO[] = "Hello, ramfs!\n";
static const char README[] = "readme\n";

static void fill(u8 *p, unsigned long n, u8 seed)
{
    unsigned long i;
    for (i = 0; i < n; i++) p[i] = (u8)(seed + (u8)(i & 0xff));
}

static int blob_eq(const u8 *a, const void *b, u32 n)
{
    return memcmp(a, b, (size_t)n) == 0;
}

/* ------------------------------------------------------------------ */
static void test_init_and_add(void)
{
    const u8 *data = NULL;
    u32 len = 0;

    printf("-- init / add / lookup\n");
    eqi("init returns 0", ramfs_init(), 0);
    eqi("count is 0 after init", ramfs_count(), 0);
    eqi("lookup on empty fs misses", ramfs_lookup("/nope", &data, &len), -1);

    eqi("add /hello.txt", ramfs_add("/hello.txt", HELLO, (u32)(sizeof(HELLO) - 1)), 0);
    eqi("add /docs/readme", ramfs_add("/docs/readme", README, (u32)(sizeof(README) - 1)), 0);
    eqi("count is 2", ramfs_count(), 2);

    ok("lookup hit returns 0", ramfs_lookup("/hello.txt", &data, &len) == 0);
    eql("lookup hit reports the blob length", (unsigned long)len, sizeof(HELLO) - 1);
    ok("lookup hit points at a copy of the blob", data && blob_eq(data, HELLO, len));
    ok("nested absolute path is stored verbatim", ramfs_lookup("/docs/readme", &data, &len) == 0);
    eqi("lookup miss returns -1", ramfs_lookup("/missing", &data, &len), -1);
    eqi("lookup relative path misses", ramfs_lookup("hello.txt", &data, &len), -1);
    eqi("lookup NULL path misses", ramfs_lookup(NULL, &data, &len), -1);
}

static void test_open_read_close(void)
{
    char buf[64];
    int fd, fd2, a, b, i;
    const u8 *data = NULL;
    u32 len = 0;

    printf("-- open / read / eof / close / reopen\n");
    ramfs_init();
    ramfs_add("/hello.txt", HELLO, (u32)(sizeof(HELLO) - 1));
    ramfs_add("/docs/readme", README, (u32)(sizeof(README) - 1));

    fd = ramfs_open("/hello.txt", 0);
    ok("open existing file returns fd >= 0", fd >= 0 && fd < RAMFS_MAX_FDS);
    eqi("size of open fd", ramfs_size(fd), (int)(sizeof(HELLO) - 1));

    memset(buf, 0, sizeof(buf));
    eqi("partial read returns 5", ramfs_read(fd, buf, 5), 5);
    ok("partial read copied the prefix", memcmp(buf, "Hello", 5) == 0);
    memset(buf, 0, sizeof(buf));
    eqi("read to EOF returns the remainder", ramfs_read(fd, buf, 100),
        (int)(sizeof(HELLO) - 1 - 5));
    ok("remainder is correct", memcmp(buf, ", ramfs!\n", sizeof(HELLO) - 1 - 5) == 0);
    eqi("read at EOF returns 0", ramfs_read(fd, buf, 8), 0);
    eqi("read at EOF stays 0", ramfs_read(fd, buf, 8), 0);
    eqi("read with n == 0 returns 0", ramfs_read(fd, buf, 0), 0);
    eqi("read with NULL buffer is rejected", ramfs_read(fd, NULL, 4), -1);

    eqi("close returns 0", ramfs_close(fd), 0);
    eqi("close of a closed fd returns -1", ramfs_close(fd), -1);
    eqi("read on a closed fd returns -1", ramfs_read(fd, buf, 1), -1);
    eqi("size on a closed fd returns -1", ramfs_size(fd), -1);

    fd2 = ramfs_open("/hello.txt", 0);
    eqi("fd slot is reused after close", fd2, fd);
    memset(buf, 0, sizeof(buf));
    eqi("reopened fd starts at offset 0", ramfs_read(fd2, buf, sizeof(buf)), (int)(sizeof(HELLO) - 1));
    ok("reopened fd returns full content", memcmp(buf, HELLO, sizeof(HELLO) - 1) == 0);
    eqi("reopened fd is at EOF now", ramfs_read(fd2, buf, 1), 0);
    ramfs_close(fd2);

    a = ramfs_open("/hello.txt", 0);
    b = ramfs_open("/hello.txt", 0);
    ok("two descriptors are independent", a >= 0 && b >= 0 && a != b);
    eqi("read 3 from first descriptor", ramfs_read(a, buf, 3), 3);
    memset(buf, 0, sizeof(buf));
    eqi("second descriptor still reads from offset 0", ramfs_read(b, buf, sizeof(buf)),
        (int)(sizeof(HELLO) - 1));
    ok("second descriptor content is the full file", memcmp(buf, HELLO, sizeof(HELLO) - 1) == 0);
    ramfs_close(a);
    ramfs_close(b);

    eqi("open missing file returns -1", ramfs_open("/missing", 0), -1);
    eqi("open relative path returns -1", ramfs_open("hello.txt", 0), -1);

    /* read-only: a rejected write must not modify the file. */
    fd = ramfs_open("/hello.txt", 0);
    eqi("write is rejected", ramfs_write(fd, "XXX", 3), -1);
    ramfs_close(fd);
    ok("rejected write left the content intact",
       ramfs_lookup("/hello.txt", &data, &len) == 0 && blob_eq(data, HELLO, len));

    /* bad descriptors. */
    eqi("read fd -1 returns -1", ramfs_read(-1, buf, 1), -1);
    eqi("read fd RAMFS_MAX_FDS returns -1", ramfs_read(RAMFS_MAX_FDS, buf, 1), -1);
    eqi("write fd -1 returns -1", ramfs_write(-1, buf, 1), -1);
    eqi("write fd RAMFS_MAX_FDS returns -1", ramfs_write(RAMFS_MAX_FDS, buf, 1), -1);
    eqi("close fd -1 returns -1", ramfs_close(-1), -1);
    eqi("close fd RAMFS_MAX_FDS returns -1", ramfs_close(RAMFS_MAX_FDS), -1);
    eqi("size fd -1 returns -1", ramfs_size(-1), -1);
    eqi("size fd RAMFS_MAX_FDS returns -1", ramfs_size(RAMFS_MAX_FDS), -1);
    eqi("size after reopening works", ramfs_size(ramfs_open("/docs/readme", 0)),
        (int)(sizeof(README) - 1));
    ramfs_close(0);

    /* descriptor table exhaustion. */
    for (i = 0; i < RAMFS_MAX_FDS; i++) {
        int f = ramfs_open("/hello.txt", 0);
        if (f != i) break;
    }
    eqi("all descriptor slots can be used", i, RAMFS_MAX_FDS);
    eqi("open past RAMFS_MAX_FDS returns -1", ramfs_open("/hello.txt", 0), -1);
    for (i = 0; i < RAMFS_MAX_FDS; i++) ramfs_close(i);
    eqi("descriptor slot 0 is reusable after closing all", ramfs_open("/hello.txt", 0), 0);
    ramfs_close(0);
}

static void test_add_validation(void)
{
    char long63[RAMFS_MAX_NAME];
    char long64[RAMFS_MAX_NAME + 1];
    int i;

    printf("-- add validation\n");
    ramfs_init();
    eqi("add baseline file", ramfs_add("/ok.txt", "ok", 2), 0);
    eqi("duplicate path is rejected", ramfs_add("/ok.txt", "other", 5), -1);
    eqi("duplicate rejection keeps count", ramfs_count(), 1);
    eqi("path without leading '/' is rejected", ramfs_add("noslash.txt", "x", 1), -1);
    eqi("relative path with dots is rejected", ramfs_add("../escape", "x", 1), -1);
    eqi("empty path is rejected", ramfs_add("", "x", 1), -1);
    eqi("NULL path is rejected", ramfs_add(NULL, "x", 1), -1);
    eqi("NULL data with non-zero len is rejected", ramfs_add("/nulldata", NULL, 4), -1);
    eqi("empty blob is accepted", ramfs_add("/empty", NULL, 0), 0);

    /* 63 characters + NUL fits; 64 characters does not. */
    long63[0] = '/';
    for (i = 1; i < RAMFS_MAX_NAME - 1; i++) long63[i] = 'a';
    long63[RAMFS_MAX_NAME - 1] = '\0';
    eql("63-char path length", (unsigned long)strlen(long63), RAMFS_MAX_NAME - 1);
    eqi("63-char path is accepted", ramfs_add(long63, "x", 1), 0);

    long64[0] = '/';
    for (i = 1; i < RAMFS_MAX_NAME; i++) long64[i] = 'b';
    long64[RAMFS_MAX_NAME] = '\0';
    eql("64-char path length", (unsigned long)strlen(long64), RAMFS_MAX_NAME);
    eqi("64-char path is rejected", ramfs_add(long64, "x", 1), -1);
    eqi("validation phase did not leak file slots", ramfs_count(), 3);

    /* file table exhaustion: RAMFS_MAX_FILES entries fit, one more does not. */
    ramfs_init();
    for (i = 0; i < RAMFS_MAX_FILES; i++) {
        char p[16];
        snprintf(p, sizeof(p), "/f%d", i);
        if (ramfs_add(p, "x", 1) != 0) break;
    }
    eqi("all RAMFS_MAX_FILES files can be added", i, RAMFS_MAX_FILES);
    eqi("count reports RAMFS_MAX_FILES", ramfs_count(), RAMFS_MAX_FILES);
    eqi("17th file is rejected", ramfs_add("/one-too-many", "x", 1), -1);
    eqi("count stays at RAMFS_MAX_FILES", ramfs_count(), RAMFS_MAX_FILES);
    ok("earlier files survive the rejected add", ramfs_lookup("/f15", NULL, NULL) == 0);
}

static void test_enumeration(void)
{
    printf("-- enumeration\n");
    ramfs_init();
    ramfs_add("/a", "alpha", 5);
    ramfs_add("/b", "beta!", 5);
    eqi("count", ramfs_count(), 2);
    ok("name(0)", strcmp(ramfs_name(0), "/a") == 0);
    ok("name(1)", strcmp(ramfs_name(1), "/b") == 0);
    eql("len(0)", (unsigned long)ramfs_len(0), 5);
    eql("len(1)", (unsigned long)ramfs_len(1), 5);
    ok("data(0)", ramfs_data(0) && memcmp(ramfs_data(0), "alpha", 5) == 0);
    ok("data(1)", ramfs_data(1) && memcmp(ramfs_data(1), "beta!", 5) == 0);
    ok("name(-1) is NULL", ramfs_name(-1) == NULL);
    ok("name(count) is NULL", ramfs_name(ramfs_count()) == NULL);
    ok("data(-1) is NULL", ramfs_data(-1) == NULL);
    ok("data(count) is NULL", ramfs_data(ramfs_count()) == NULL);
    eql("len(-1) is 0", (unsigned long)ramfs_len(-1), 0);
    eql("len(count) is 0", (unsigned long)ramfs_len(ramfs_count()), 0);
}

static void test_arena_exhaustion(void)
{
    char name[16];
    int i, added = 0;
    const u8 *data = NULL;
    u32 len = 0;
    u8 exp_first, exp_mid;

    printf("-- arena exhaustion\n");
    fill(g_src, sizeof(g_src), 0x5a);

    /* The implementation arena is exactly 512 KiB; 64 KiB blobs therefore
     * fill it after eight adds, well before the 16-file limit. */
    ramfs_init();
    for (i = 0; i < RAMFS_MAX_FILES; i++) {
        snprintf(name, sizeof(name), "/chunk%d", i);
        if (ramfs_add(name, g_src, 64 * 1024) == 0) added++;
    }
    eqi("eight 64 KiB blobs fit in the 512 KiB arena", added, 8);
    eqi("arena-full add is rejected", ramfs_add("/chunk-extra", "x", 1), -1);
    eqi("count matches the successful adds", ramfs_count(), 8);
    eqi("rejected path was not created", ramfs_lookup("/chunk-extra", &data, &len), -1);
    ok("first chunk content is a copy of the blob",
       ramfs_lookup("/chunk0", &data, &len) == 0 && len == 64 * 1024 &&
       memcmp(data, g_src, 64 * 1024) == 0);
    ok("last chunk content is a copy of the blob",
       ramfs_lookup("/chunk7", &data, &len) == 0 && len == 64 * 1024 &&
       memcmp(data, g_src, 64 * 1024) == 0);

    /* A single blob larger than the whole arena is rejected. */
    ramfs_init();
    eqi("single 1 MiB blob is rejected", ramfs_add("/too-big", g_src, sizeof(g_src)), -1);
    eqi("no file was created by the rejected add", ramfs_count(), 0);

    /* A failed add must not consume arena space. 400 KiB + 200 KiB exceeds
     * 512 KiB, so the second add fails; a later 100 KiB add still fits. */
    eqi("add 400 KiB", ramfs_add("/uses400k", g_src, 400 * 1024), 0);
    exp_first = g_src[0];
    exp_mid = g_src[200 * 1024];
    ok("400 KiB file is a copy of the blob",
       ramfs_lookup("/uses400k", &data, &len) == 0 && len == 400 * 1024 &&
       memcmp(data, g_src, 400 * 1024) == 0);
    eqi("add 200 KiB over capacity is rejected",
        ramfs_add("/uses200k", g_src + 400 * 1024, 200 * 1024), -1);
    eqi("rejected add consumed no file slot", ramfs_count(), 1);
    eqi("rejected path was not created", ramfs_lookup("/uses200k", &data, &len), -1);
    eqi("add 100 KiB still fits", ramfs_add("/uses100k", g_src + 600 * 1024, 100 * 1024), 0);
    eqi("count after successful adds", ramfs_count(), 2);
    ok("400 KiB file content survived the rejected add",
       ramfs_lookup("/uses400k", &data, &len) == 0 && len == 400 * 1024 &&
       data[0] == exp_first && data[200 * 1024] == exp_mid);
    eqi("remaining 12 KiB cannot hold 13 KiB", ramfs_add("/uses13k", g_src, 13 * 1024), -1);
}

static void test_external_files(void)
{
    char buf[300];
    char long64[RAMFS_MAX_NAME + 1];
    const u8 *data = NULL;
    u32 len = 0;
    int fd, i;

    printf("-- external (no-copy) files\n");
    fill(g_ext_blob, sizeof(g_ext_blob), 0x77);

    ramfs_init();
    eqi("add copied baseline", ramfs_add("/copied.txt", "copied", 6), 0);
    eqi("external add succeeds",
        ramfs_add_external("/bin/ext", g_ext_blob, (u32)sizeof(g_ext_blob)), 0);
    eqi("count after external add", ramfs_count(), 2);

    ok("external lookup returns 0", ramfs_lookup("/bin/ext", &data, &len) == 0);
    eql("external lookup length", (unsigned long)len, sizeof(g_ext_blob));
    ok("external lookup returns the exact caller pointer", data == g_ext_blob);

    fd = ramfs_open("/bin/ext", 0);
    ok("external file can be opened", fd >= 0);
    eqi("external size", ramfs_size(fd), (int)sizeof(g_ext_blob));
    memset(buf, 0, sizeof(buf));
    eqi("external partial read", ramfs_read(fd, buf, 100), 100);
    ok("external partial read content", memcmp(buf, g_ext_blob, 100) == 0);
    memset(buf, 0, sizeof(buf));
    eqi("external read to EOF", ramfs_read(fd, buf, sizeof(buf)),
        (int)(sizeof(g_ext_blob) - 100));
    ok("external read-to-EOF content",
       memcmp(buf, g_ext_blob + 100, sizeof(g_ext_blob) - 100) == 0);
    eqi("external read at EOF", ramfs_read(fd, buf, 1), 0);
    eqi("write on external file is rejected", ramfs_write(fd, "XX", 2), -1);
    ramfs_close(fd);
    ok("rejected write left external content intact",
       ramfs_lookup("/bin/ext", &data, &len) == 0 && data == g_ext_blob &&
       len == (u32)sizeof(g_ext_blob));

    eqi("duplicate external path is rejected",
        ramfs_add_external("/bin/ext", g_ext_blob, 8), -1);
    eqi("copied add cannot shadow an external path", ramfs_add("/bin/ext", "x", 1), -1);
    eqi("external add cannot shadow a copied path",
        ramfs_add_external("/copied.txt", g_ext_blob, 8), -1);
    eqi("duplicates did not change the count", ramfs_count(), 2);

    eqi("NULL path is rejected", ramfs_add_external(NULL, g_ext_blob, 4), -1);
    eqi("NULL data is rejected", ramfs_add_external("/null", NULL, 4), -1);
    eqi("zero-length external file is rejected",
        ramfs_add_external("/zero", g_ext_blob, 0), -1);
    eqi("relative path is rejected",
        ramfs_add_external("relative", g_ext_blob, 4), -1);
    long64[0] = '/';
    for (i = 1; i < RAMFS_MAX_NAME; i++) long64[i] = 'c';
    long64[RAMFS_MAX_NAME] = '\0';
    eqi("64-char external path is rejected",
        ramfs_add_external(long64, g_ext_blob, 4), -1);

    /* enumeration sees an external entry like any other file. */
    ramfs_init();
    ramfs_add_external("/bin/ext", g_ext_blob, (u32)sizeof(g_ext_blob));
    eqi("external enumeration count", ramfs_count(), 1);
    ok("external enumeration name", strcmp(ramfs_name(0), "/bin/ext") == 0);
    eql("external enumeration len", (unsigned long)ramfs_len(0), sizeof(g_ext_blob));
    ok("external enumeration data pointer", ramfs_data(0) == g_ext_blob);

    /* No copy means no arena use: a 1 MiB image fits even next to a 400 KiB
     * copied file in the 512 KiB arena, and the arena stays exhausted. */
    ramfs_init();
    eqi("add 400 KiB copied", ramfs_add("/copied400k", g_src, 400 * 1024), 0);
    eqi("external add of 1 MiB (larger than the arena) succeeds",
        ramfs_add_external("/bin/busybox", g_src, (u32)sizeof(g_src)), 0);
    eqi("external file did not free arena space", ramfs_add("/copied200k", g_src, 200 * 1024), -1);
    eqi("count with external plus copied", ramfs_count(), 2);
    ok("1 MiB external lookup",
       ramfs_lookup("/bin/busybox", &data, &len) == 0 && len == (u32)sizeof(g_src) &&
       data == g_src);
    fd = ramfs_open("/bin/busybox", 0);
    eqi("1 MiB external read prefix", ramfs_read(fd, buf, 16), 16);
    ok("1 MiB external read matches the caller buffer", memcmp(buf, g_src, 16) == 0);
    ramfs_close(fd);

    /* The file-table limit applies to external files too. */
    ramfs_init();
    for (i = 0; i < RAMFS_MAX_FILES; i++) {
        char p[16];
        snprintf(p, sizeof(p), "/e%d", i);
        if (ramfs_add_external(p, g_ext_blob, 4) != 0) break;
    }
    eqi("all RAMFS_MAX_FILES external files fit", i, RAMFS_MAX_FILES);
    eqi("17th external file is rejected",
        ramfs_add_external("/e-too-many", g_ext_blob, 4), -1);
    eqi("external count stays at RAMFS_MAX_FILES", ramfs_count(), RAMFS_MAX_FILES);

    /* re-init drops external entries and never touches the caller's buffer. */
    eqi("re-init clears the table", ramfs_init(), 0);
    eqi("external entry gone after re-init", ramfs_lookup("/bin/ext", &data, &len), -1);
    eqi("count is 0 after re-init", ramfs_count(), 0);
}

static void test_init_resets(void)
{
    int fd;

    printf("-- re-init resets state\n");
    ramfs_init();
    ramfs_add("/persist", "data", 4);
    fd = ramfs_open("/persist", 0);
    ok("precondition: file and descriptor exist", fd >= 0);
    eqi("re-init returns 0", ramfs_init(), 0);
    eqi("count is 0 after re-init", ramfs_count(), 0);
    eqi("lookup misses after re-init", ramfs_lookup("/persist", NULL, NULL), -1);
    eqi("stale descriptor is invalid after re-init", ramfs_read(fd, NULL, 0), -1);
    eqi("stale descriptor size is invalid after re-init", ramfs_size(fd), -1);
}

int main(void)
{
    printf("RudyOS ramfs host test\n");
    printf("sizeof check: RAMFS_MAX_FILES=%d RAMFS_MAX_FDS=%d RAMFS_MAX_NAME=%d\n",
           RAMFS_MAX_FILES, RAMFS_MAX_FDS, RAMFS_MAX_NAME);

    test_init_and_add();
    test_open_read_close();
    test_add_validation();
    test_enumeration();
    test_arena_exhaustion();
    test_external_files();
    test_init_resets();

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0) printf("RESULT: ALL PASS\n");
    else printf("RESULT: FAILURES\n");
    return g_fail ? 1 : 0;
}
