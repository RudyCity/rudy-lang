#ifndef RUDY_SQLITE_NATIVE_H
#define RUDY_SQLITE_NATIVE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Optional native SQLite3 backend.
 *
 * The library is loaded at runtime - winsqlite3.dll on Windows (shipped with
 * Windows 10 1709+) or libsqlite3 on Linux/macOS - so the build keeps working
 * on hosts without SQLite. When no library can be loaded, callers fall back to
 * the in-memory SQL subset in builtin_sqlite.c.
 */

bool sqliteNativeAvailable(void);
const char* sqliteNativeVersion(void);   /* e.g. "3.53.4 (winsqlite3)" */
const char* sqliteNativeLibrary(void);   /* resolved library name, or "" */

/* Open a database (":memory:" or a file path). Returns NULL on failure and
 * writes the reason into err. */
void* sqliteNativeOpen(const char* path, char* err, size_t errLen);
/* Open an existing ordinary database file explicitly read-only; requires
 * native main-db read-only and query-only setting verification. No create
 * or simulation fallback. This is not an arbitrary SQL sandbox. */
void* sqliteNativeOpenReadOnly(const char* path, char* err, size_t errLen);
void sqliteNativeClose(void* handle);

/* Execute one or more statements, binding argc positional '?' parameters.
 * Returns false and fills err on failure. */
bool sqliteNativeExecute(void* handle, const char* sql, int argc, Value* argv,
                         int64_t* affected, char* err, size_t errLen);

/* Run one or more statements and return a list of row dicts (column name ->
 * value). Returns NONE_VAL and fills err on failure. */
Value sqliteNativeQuery(void* handle, const char* sql, int argc, Value* argv,
                        char* err, size_t errLen);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_SQLITE_NATIVE_H */
