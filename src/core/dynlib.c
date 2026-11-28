/* Loader helpers for optional native modules (llama, CUDA, ONNX Runtime, NVML).
 *
 * The audit (REMEDIATION-PLAN.md B-6) found that these libraries were loaded by
 * bare file name, and that the llama engine additionally called
 * SetDllDirectoryA() with a CWD-relative directory. Both let a writable working
 * directory decide which binary the process executed. Everything now goes
 * through rudyLoadLibrarySafe(), which never consults the CWD: bare names are
 * system libraries, paths are made absolute first.
 */

#include "rudy/core/dynlib.h"

#include <stdio.h>
#include <stdlib.h>   /* realpath() on macOS */
#include <string.h>
#include <limits.h>   /* PATH_MAX */

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

#define RUDY_DYNLIB_PATH_MAX 4096

bool rudyExecutableDir(char* out, size_t cap) {
    if (!out || cap < 2) return false;
    out[0] = '\0';

#ifdef _WIN32
    char buf[RUDY_DYNLIB_PATH_MAX];
    DWORD n = GetModuleFileNameA(NULL, buf, (DWORD)sizeof(buf));
    if (n == 0 || n >= (DWORD)sizeof(buf)) return false;
    char* slash = strrchr(buf, '\\');
    if (!slash) slash = strrchr(buf, '/');
    if (!slash) return false;
    *slash = '\0';
    if (strlen(buf) + 1 > cap) return false;
    memcpy(out, buf, strlen(buf) + 1);
    return true;
#else
    char buf[RUDY_DYNLIB_PATH_MAX];
#if defined(__APPLE__)
    uint32_t size = (uint32_t)sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) return false;
    char resolved[PATH_MAX];
    if (realpath(buf, resolved) != NULL) {
        if (strlen(resolved) + 1 > sizeof(buf)) return false;
        memcpy(buf, resolved, strlen(resolved) + 1);
    }
#else
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return false;
    buf[n] = '\0';
#endif
    char* slash = strrchr(buf, '/');
    if (!slash) return false;
    *slash = '\0';
    if (strlen(buf) + 1 > cap) return false;
    memcpy(out, buf, strlen(buf) + 1);
    return true;
#endif
}

static bool rudyIsPathLike(const char* p) {
    if (!p || !*p) return false;
    if (strchr(p, '/') != NULL || strchr(p, '\\') != NULL) return true;
#ifdef _WIN32
    if (p[1] == ':') return true; /* drive-relative like C:foo.dll */
#endif
    return false;
}

void* rudyLoadLibrarySafe(const char* path, int posixFlags) {
    (void)posixFlags;   /* POSIX dlopen flags; unused on the Windows branch */
    if (!path || !*path) return NULL;

#ifdef _WIN32
    if (!rudyIsPathLike(path)) {
        /* Bare name -> OS directories only (System32 and friends). The CWD is
         * never searched. */
        return (void*)LoadLibraryExA(path, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    char absPath[RUDY_DYNLIB_PATH_MAX];
    DWORD n = GetFullPathNameA(path, (DWORD)sizeof(absPath), absPath, NULL);
    if (n == 0 || n >= (DWORD)sizeof(absPath)) return NULL;
    /* The library's own directory is the only extra root - this is what
     * SetDllDirectory() used to provide, but per-load instead of process-wide.
     * Fail closed if the platform rejects the flags: a CWD-searching fallback
     * would reintroduce the hijack. */
    return (void*)LoadLibraryExA(absPath, NULL,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                 LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
#else
    if (!rudyIsPathLike(path)) return dlopen(path, posixFlags);
    char absPath[RUDY_DYNLIB_PATH_MAX];
    if (path[0] == '/') {
        if (strlen(path) + 1 > sizeof(absPath)) return NULL;
        memcpy(absPath, path, strlen(path) + 1);
    } else {
        char cwd[RUDY_DYNLIB_PATH_MAX];
        if (getcwd(cwd, sizeof(cwd)) == NULL) return NULL;
        int written = snprintf(absPath, sizeof(absPath), "%s/%s", cwd, path);
        if (written <= 0 || written >= (int)sizeof(absPath)) return NULL;
    }
    return dlopen(absPath, posixFlags);
#endif
}

void* rudyLoadLibraryBesideExecutable(const char* fileName, int posixFlags) {
    if (!fileName || !*fileName) return NULL;
    char dir[RUDY_DYNLIB_PATH_MAX];
    if (!rudyExecutableDir(dir, sizeof(dir))) return NULL;

    char full[RUDY_DYNLIB_PATH_MAX];
#ifdef _WIN32
    int written = snprintf(full, sizeof(full), "%s\\%s", dir, fileName);
#else
    int written = snprintf(full, sizeof(full), "%s/%s", dir, fileName);
#endif
    if (written <= 0 || written >= (int)sizeof(full)) return NULL;
    return rudyLoadLibrarySafe(full, posixFlags);
}
