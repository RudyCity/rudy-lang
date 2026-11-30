#ifndef RUDY_CORE_TEMPFILE_H
#define RUDY_CORE_TEMPFILE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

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
 * empty (0 bytes) for the caller to remove.
 *
 * A caller that reopens outPath by name afterwards has re-introduced the same
 * reserve->reopen window; use rudyReserveTempFile() instead when the caller
 * has to write the file. */
bool rudyReserveTempPath(const char* dir, const char* prefix, const char* suffix,
                         char* outPath, size_t outCap);

/* Same as rudyReserveTempPath(), but derives the location from an existing
 * target path (the file or directory being produced): the temp file lands next
 * to it, named "<stem>.<tag>...<suffix>". A trailing separator on targetPath
 * means "inside this directory". */
bool rudyReserveTempPathBeside(const char* targetPath, const char* tag, const char* suffix,
                               char* outPath, size_t outCap);

/* Handle form of rudyReserveTempPath(): creates the file exclusively with the
 * same O_EXCL/O_NOFOLLOW/0600 contract and returns it already open ("w+b") for
 * writing, or NULL. The caller owns the stream and must fclose() it exactly
 * once. Writing through this handle is what closes the reserve->reopen window;
 * closing it and reopening outPath by name would not. */
FILE* rudyReserveTempFile(const char* dir, const char* prefix, const char* suffix,
                          char* outPath, size_t outCap);

/* Handle form of rudyReserveTempPathBeside(); same relationship as between the
 * two path-only functions above. */
FILE* rudyReserveTempFileBeside(const char* targetPath, const char* tag, const char* suffix,
                                char* outPath, size_t outCap);

/* Opens an already-reserved path for writing without letting a symlink redirect
 * the write.
 *
 * rudyReserveTempPath(Beside)() creates the file exclusively, but a caller that
 * later reopens it by name re-arms the reserve->reopen window. This opens the
 * file with O_NOFOLLOW, requires an existing one to be a regular file with
 * st_nlink == 1, truncates it and returns a "wb" stream. When the path does not
 * exist yet it is created with O_CREAT|O_EXCL (which also refuses a symlink), so
 * an ordinary new output path keeps working; an existing output file is still
 * truncated and overwritten as fopen("wb") did.
 *
 * Returns NULL on any failure (errno is set). A caller must treat NULL as a
 * failed write, never as "skip the output".
 *
 * Limitation: this defeats swapping in a symlink or a multiply-linked file, but
 * it cannot detect a same-user process that replaces the path with a different
 * single-link regular file between reservation and reopen. */
FILE* rudyOpenReservedForWrite(const char* path);

/* Text-mode sibling of rudyOpenReservedForWrite(), for generated JSON and other
 * text side files. The checks are identical (O_NOFOLLOW, O_NONBLOCK on POSIX,
 * regular file, st_nlink == 1, ENOENT -> O_CREAT|O_EXCL) and so is the
 * truncation; only the stream mode differs: "w" instead of "wb", so line-ending
 * translation is exactly what fopen(path, "w") did. */
FILE* rudyOpenReservedForText(const char* path);

/* Removes beside-temp files left behind by a process that died without running
 * its cleanup, and returns how many files it removed (-1 when the target layout
 * cannot be derived).
 *
 * Only files that match the exact "<stem>.<tag>_<pid>_...<suffix>" layout this
 * module produces are considered. A file whose PID is still alive is kept, so a
 * concurrently running owner is never disturbed, and anything that is not a
 * plain regular file (a directory, a symlink, a Windows reparse point) is
 * skipped. Callers should use it at startup with the same tag/suffix they are
 * about to reserve; it is a reclamation pass, never a delete-by-pattern. */
int rudyCleanStaleTempBeside(const char* targetPath, const char* tag, const char* suffix);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_CORE_TEMPFILE_H */
