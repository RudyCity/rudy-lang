#ifndef RUDY_CORE_DYNLIB_H
#define RUDY_CORE_DYNLIB_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Directory that contains the running executable, without a trailing
 * separator. Returns false when it cannot be determined. */
bool rudyExecutableDir(char* out, size_t cap);

/* Loads a shared library without letting the current working directory
 * influence the search:
 *
 *   - a bare file name ("nvcuda.dll", "libonnxruntime.so") is treated as a
 *     system library and resolved only from the OS directories;
 *   - anything that looks like a path (absolute, or containing a separator) is
 *     resolved to an absolute path first and then loaded with its own directory
 *     as the only extra search root, so its dependencies resolve next to it.
 *
 * `posixFlags` is forwarded to dlopen() (e.g. RTLD_NOW | RTLD_GLOBAL) and is
 * ignored on Windows. Returns NULL on failure. */
void* rudyLoadLibrarySafe(const char* path, int posixFlags);

/* rudyLoadLibrarySafe() for a library that ships beside the executable -
 * the deployment layout, and the only location an operator is expected to
 * control. */
void* rudyLoadLibraryBesideExecutable(const char* fileName, int posixFlags);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_CORE_DYNLIB_H */
