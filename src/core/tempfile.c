/* Exclusive temp-file reservation (REMEDIATION-PLAN.md B-4).
 *
 * RUDY's model exporters, the serving bridge, the REPL payload loader and the
 * bundle builder used to build a temp path with clock()/rand() and then open it
 * with fopen("wb"). That is both predictable and follow-symlink: a file or link
 * already sitting at the guessed path got truncated or written through.
 *
 * rudyReserveTempPath() creates the file with O_CREAT|O_EXCL (O_NOFOLLOW on
 * POSIX, 0600 permissions), retrying a few names, so the caller only ever
 * writes to a regular file it just created.
 */

#include "rudy/core/tempfile.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

static unsigned long rudyTempCounter(void) {
#ifdef _WIN32
    static volatile LONG counter = 0;
    return (unsigned long)InterlockedIncrement(&counter);
#else
    static unsigned long counter = 0;
    /* Single-threaded calls in practice; the counter only needs to differ
     * between attempts inside this process. */
    return ++counter;
#endif
}

static long rudyTempPid(void) {
#ifdef _WIN32
    return (long)GetCurrentProcessId();
#else
    return (long)getpid();
#endif
}

bool rudyReserveTempPath(const char* dir, const char* prefix, const char* suffix,
                         char* outPath, size_t outCap) {
    if (!outPath || outCap == 0) return false;
    outPath[0] = '\0';
    const char* base = (dir && dir[0]) ? dir : ".";
    if (!prefix) prefix = "rudy_tmp";
    if (!suffix) suffix = "";

    for (int attempt = 0; attempt < 64; attempt++) {
        unsigned long counter = rudyTempCounter();
        long pid = rudyTempPid();
        unsigned long stamp = (unsigned long)time(NULL);

        int written;
        if (strcmp(base, ".") == 0) {
            written = snprintf(outPath, outCap, "%s_%ld_%lu_%lu_%d%s",
                               prefix, pid, stamp, counter, attempt, suffix);
        } else {
            written = snprintf(outPath, outCap, "%s/%s_%ld_%lu_%lu_%d%s",
                               base, prefix, pid, stamp, counter, attempt, suffix);
        }
        if (written <= 0 || (size_t)written >= outCap) return false;

#ifdef _WIN32
        int fd = _open(outPath, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY,
                       _S_IREAD | _S_IWRITE);
        if (fd >= 0) {
            _close(fd);
            return true;
        }
#else
        int fd = open(outPath, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
        if (fd >= 0) {
            close(fd);
            return true;
        }
#endif
        /* Name taken (or a symlink sits there): try the next one. */
    }
    outPath[0] = '\0';
    return false;
}

bool rudyReserveTempPathBeside(const char* targetPath, const char* tag, const char* suffix,
                               char* outPath, size_t outCap) {
    if (!targetPath || !*targetPath) return false;

    char dir[3072];
    char stem[512];
    size_t len = strlen(targetPath);
    bool endsWithSep = (targetPath[len - 1] == '/' || targetPath[len - 1] == '\\');

    const char* slash = NULL;
    for (const char* p = targetPath; *p; p++) {
        if (*p == '/' || *p == '\\') slash = p;
    }

    if (endsWithSep) {
        /* Target is a directory: place the temp file inside it. */
        size_t dlen = len;
        while (dlen > 1 && (targetPath[dlen - 1] == '/' || targetPath[dlen - 1] == '\\')) dlen--;
        if (dlen >= sizeof(dir)) return false;
        memcpy(dir, targetPath, dlen);
        dir[dlen] = '\0';
        stem[0] = '\0';
    } else if (slash != NULL) {
        size_t dlen = (size_t)(slash - targetPath);
        if (dlen == 0) {
            dir[0] = '.';
            dir[1] = '\0';
        } else if (dlen >= sizeof(dir)) {
            return false;
        } else {
            memcpy(dir, targetPath, dlen);
            dir[dlen] = '\0';
        }
        if (strlen(slash + 1) >= sizeof(stem)) return false;
        memcpy(stem, slash + 1, strlen(slash + 1) + 1);
    } else {
        dir[0] = '.';
        dir[1] = '\0';
        if (strlen(targetPath) >= sizeof(stem)) return false;
        memcpy(stem, targetPath, strlen(targetPath) + 1);
    }

    char prefix[600];
    int written = (stem[0] != '\0')
        ? snprintf(prefix, sizeof(prefix), "%s.%s", stem, tag ? tag : "tmp")
        : snprintf(prefix, sizeof(prefix), "%s", tag ? tag : "tmp");
    if (written <= 0 || (size_t)written >= sizeof(prefix)) return false;

    return rudyReserveTempPath(dir, prefix, suffix, outPath, outCap);
}
