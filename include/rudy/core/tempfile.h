#ifndef RUDY_CORE_TEMPFILE_H
#define RUDY_CORE_TEMPFILE_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reserves a brand-new file name and creates the file exclusively.
 *
 * The old pattern was snprintf("%s.tmp_%u_%u", path, clock(), rand()) followed
 * by fopen("wb"): the name was predictable and an existing file or symlink at
 * that path was silently followed, so a writable working directory could
 * redirect the write. This helper retries with O_CREAT|O_EXCL (plus O_NOFOLLOW
 * on POSIX and 0600 permissions) until it owns a fresh regular file, and writes
 * the chosen path into outPath.
 *
 * `dir` may be "" or "." for the current directory. `prefix` and `suffix` are
 * used verbatim. Returns false when no name could be reserved. The file is left
 * empty (0 bytes) for the caller to write and to remove. */
bool rudyReserveTempPath(const char* dir, const char* prefix, const char* suffix,
                         char* outPath, size_t outCap);

/* Same as rudyReserveTempPath(), but derives the location from an existing
 * target path (the file or directory being produced): the temp file lands next
 * to it, named "<stem>.<tag>...<suffix>". A trailing separator on targetPath
 * means "inside this directory". */
bool rudyReserveTempPathBeside(const char* targetPath, const char* tag, const char* suffix,
                               char* outPath, size_t outCap);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_CORE_TEMPFILE_H */
