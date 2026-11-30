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

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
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
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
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

/* Creates the next candidate name exclusively. With outFile == NULL the fd is
 * closed and only the name is returned (path-only contract); otherwise the file
 * is handed back open. O_RDWR rather than O_WRONLY so a "w+b" stream is valid. */
static bool rudyCreateTemp(const char* dir, const char* prefix, const char* suffix,
                           char* outPath, size_t outCap, FILE** outFile) {
    if (!outPath || outCap == 0) return false;
    outPath[0] = '\0';
    if (outFile) *outFile = NULL;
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
        int fd = _open(outPath, _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY,
                       _S_IREAD | _S_IWRITE);
        if (outFile == NULL) {
            if (fd >= 0) {
                _close(fd);
                return true;
            }
        } else if (fd >= 0) {
            FILE* f = _fdopen(fd, "w+b");
            if (f != NULL) {
                *outFile = f;
                return true;
            }
            _close(fd);
            remove(outPath);
            continue;
        }
#else
        int fd = open(outPath, O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW, 0600);
        if (outFile == NULL) {
            if (fd >= 0) {
                close(fd);
                return true;
            }
        } else if (fd >= 0) {
            FILE* f = fdopen(fd, "w+b");
            if (f != NULL) {
                *outFile = f;
                return true;
            }
            close(fd);
            remove(outPath);
            continue;
        }
#endif
        /* Name taken (or a symlink sits there): try the next one. */
    }
    outPath[0] = '\0';
    return false;
}

bool rudyReserveTempPath(const char* dir, const char* prefix, const char* suffix,
                         char* outPath, size_t outCap) {
    return rudyCreateTemp(dir, prefix, suffix, outPath, outCap, NULL);
}

FILE* rudyReserveTempFile(const char* dir, const char* prefix, const char* suffix,
                          char* outPath, size_t outCap) {
    FILE* f = NULL;
    if (!rudyCreateTemp(dir, prefix, suffix, outPath, outCap, &f)) return NULL;
    return f;
}

/* Splits targetPath into the directory and the "<stem>.<tag>" prefix used for a
 * temp file placed next to it. */
static bool rudyBesideParts(const char* targetPath, const char* tag,
                            char* dir, size_t dirCap, char* prefix, size_t prefixCap) {
    if (!targetPath || !*targetPath || dirCap == 0 || prefixCap == 0) return false;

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
        if (dlen >= dirCap) return false;
        memcpy(dir, targetPath, dlen);
        dir[dlen] = '\0';
        stem[0] = '\0';
    } else if (slash != NULL) {
        size_t dlen = (size_t)(slash - targetPath);
        if (dlen == 0) {
            dir[0] = '.';
            dir[1] = '\0';
        } else if (dlen >= dirCap) {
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

    int written = (stem[0] != '\0')
        ? snprintf(prefix, prefixCap, "%s.%s", stem, tag ? tag : "tmp")
        : snprintf(prefix, prefixCap, "%s", tag ? tag : "tmp");
    return written > 0 && (size_t)written < prefixCap;
}

bool rudyReserveTempPathBeside(const char* targetPath, const char* tag, const char* suffix,
                               char* outPath, size_t outCap) {
    char dir[3072];
    char prefix[600];
    if (!rudyBesideParts(targetPath, tag, dir, sizeof(dir), prefix, sizeof(prefix))) return false;
    return rudyReserveTempPath(dir, prefix, suffix, outPath, outCap);
}

FILE* rudyReserveTempFileBeside(const char* targetPath, const char* tag, const char* suffix,
                                char* outPath, size_t outCap) {
    char dir[3072];
    char prefix[600];
    if (!rudyBesideParts(targetPath, tag, dir, sizeof(dir), prefix, sizeof(prefix))) return NULL;
    return rudyReserveTempFile(dir, prefix, suffix, outPath, outCap);
}

/* ==================================================================== */
/* Stale beside-temp cleanup                                            */
/*                                                                      */
/* A temp file reserved with rudyReserveTempPathBeside() is named       */
/* "<stem>.<tag>_<pid>_<stamp>_<counter>_<attempt><suffix>" and is      */
/* removed by the owner on a graceful exit. A hard kill (SIGKILL,       */
/* TerminateProcess, power loss) cannot run that cleanup, so the file   */
/* stays next to the model - for the serving bridge that is hundreds of */
/* megabytes per kill. This helper sweeps the target's directory for    */
/* files carrying that exact prefix and suffix whose PID is no longer   */
/* alive and removes them, so the next run reclaims the space. Files    */
/* owned by a live process (including this one) and anything that is    */
/* not a plain regular file are never touched.                          */
/* ==================================================================== */

static bool rudyPidIsAlive(long pid) {
    if (pid <= 0) return false;
#ifdef _WIN32
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (h) {
        CloseHandle(h);
        return true;
    }
    /* Access denied still proves the process exists; only an invalid PID
     * (ERROR_INVALID_PARAMETER) means it is gone. */
    return GetLastError() == ERROR_ACCESS_DENIED;
#else
    if (kill((pid_t)pid, 0) == 0) return true;
    return errno == EPERM;
#endif
}

static bool rudyNameMatchesCase(const char* name, const char* prefix, size_t prefixLen,
                                const char* suffix) {
#ifdef _WIN32
    if (_strnicmp(name, prefix, prefixLen) != 0) return false;
    size_t nameLen = strlen(name);
    size_t suffixLen = suffix ? strlen(suffix) : 0;
    if (suffixLen == 0) return true;
    if (nameLen < suffixLen) return false;
    return _stricmp(name + nameLen - suffixLen, suffix) == 0;
#else
    if (strncmp(name, prefix, prefixLen) != 0) return false;
    size_t nameLen = strlen(name);
    size_t suffixLen = suffix ? strlen(suffix) : 0;
    if (suffixLen == 0) return true;
    if (nameLen < suffixLen) return false;
    return strcmp(name + nameLen - suffixLen, suffix) == 0;
#endif
}

/* The PID field sits between the prefix and the next '_'; anything that does
 * not parse is left alone (it was not produced by this layout). */
static long rudyStalePidFromName(const char* name, size_t prefixLen) {
    const char* p = name + prefixLen;
    char* end = NULL;
    long pid = strtol(p, &end, 10);
    if (end == p || !end || *end != '_' || pid <= 0) return -1;
    return pid;
}

int rudyCleanStaleTempBeside(const char* targetPath, const char* tag, const char* suffix) {
    char dir[3072];
    char prefix[600];
    if (!rudyBesideParts(targetPath, tag, dir, sizeof(dir), prefix, sizeof(prefix))) return -1;

    char scanPrefix[640];
    int written = snprintf(scanPrefix, sizeof(scanPrefix), "%s_", prefix);
    if (written <= 0 || (size_t)written >= sizeof(scanPrefix)) return -1;
    size_t prefixLen = (size_t)written;

    int removed = 0;
#ifdef _WIN32
    char pattern[3700];
    written = snprintf(pattern, sizeof(pattern), "%s\\%s*%s", dir, scanPrefix,
                       suffix ? suffix : "");
    if (written <= 0 || (size_t)written >= sizeof(pattern)) return -1;

    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        if (!rudyNameMatchesCase(fd.cFileName, scanPrefix, prefixLen, suffix)) continue;
        long pid = rudyStalePidFromName(fd.cFileName, prefixLen);
        if (pid <= 0 || rudyPidIsAlive(pid)) continue;
        char full[4096];
        int n = snprintf(full, sizeof(full), "%s\\%s", dir, fd.cFileName);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;
        if (remove(full) == 0) removed++;
    } while (FindNextFileA(hFind, &fd));
    FindClose(hFind);
#else
    DIR* d = opendir(dir);
    if (!d) return 0;
    struct dirent* ent = NULL;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (!rudyNameMatchesCase(ent->d_name, scanPrefix, prefixLen, suffix)) continue;
        long pid = rudyStalePidFromName(ent->d_name, prefixLen);
        if (pid <= 0 || rudyPidIsAlive(pid)) continue;
        char full[4096];
        int n = snprintf(full, sizeof(full), "%s/%s", dir, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof(full)) continue;
        struct stat st;
        if (lstat(full, &st) != 0 || !S_ISREG(st.st_mode) || S_ISLNK(st.st_mode)) continue;
        if (remove(full) == 0) removed++;
    }
    closedir(d);
#endif
    return removed;
}

/* Reopens a reserved path for writing. The security value is that the descriptor
 * is validated (no symlink, regular file, single link) before any byte is
 * written, so a link planted after reservation cannot redirect the output.
 * A missing file is created exclusively, which preserves fopen("wb") behaviour
 * for an ordinary user-chosen output path. Truncation happens only after the
 * checks pass, so a rejected target is left untouched.
 * `text` selects "w"/_O_TEXT instead of "wb"/_O_BINARY for generated text side
 * files; every check and the truncation are shared by both modes. */
static FILE* rudyOpenReservedMode(const char* path, bool text) {
    if (!path || !path[0]) {
        errno = EINVAL;
        return NULL;
    }

#ifdef _WIN32
    int modeFlags = _O_WRONLY | _O_NOINHERIT | (text ? _O_TEXT : _O_BINARY);
    int fd = _open(path, modeFlags);
    if (fd < 0 && errno == ENOENT) {
        fd = _open(path, modeFlags | _O_CREAT | _O_EXCL, _S_IREAD | _S_IWRITE);
    }
    if (fd < 0) return NULL;

    struct _stat st;
    if (_fstat(fd, &st) != 0) {
        int saved = errno;
        _close(fd);
        errno = saved;
        return NULL;
    }
    if ((st.st_mode & _S_IFMT) != _S_IFREG) {
        _close(fd);
        errno = EINVAL;
        return NULL;
    }
    if (_chsize_s(fd, 0) != 0) {
        int saved = errno;
        _close(fd);
        errno = saved;
        return NULL;
    }

    FILE* f = _fdopen(fd, text ? "w" : "wb");
    if (!f) {
        int saved = errno;
        _close(fd);
        errno = saved;
    }
    return f;
#else
    /* O_NONBLOCK: a FIFO planted at the path must not block the open. The
     * fstat check below then rejects anything that is not a regular file. */
    int fd = open(path, O_WRONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0 && errno == ENOENT) {
        fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0666);
    }
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }
    /* A hard link here means someone else also owns this inode; refuse rather
     * than truncate their file. */
    if (!S_ISREG(st.st_mode) || st.st_nlink != 1) {
        close(fd);
        errno = EINVAL;
        return NULL;
    }
    if (ftruncate(fd, 0) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }

    FILE* f = fdopen(fd, text ? "w" : "wb");
    if (!f) {
        int saved = errno;
        close(fd);
        errno = saved;
    }
    return f;
#endif
}

FILE* rudyOpenReservedForWrite(const char* path) {
    return rudyOpenReservedMode(path, false);
}

FILE* rudyOpenReservedForText(const char* path) {
    return rudyOpenReservedMode(path, true);
}
