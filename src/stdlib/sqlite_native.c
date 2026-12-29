// =============================================================================
// sqlite_native.c — optional native SQLite3 backend (runtime-loaded)
// =============================================================================
// The built-in sqlite3 module used to be a pure in-memory SQL subset. This file
// adds a real SQLite3 backend without a build-time dependency: the library is
// resolved at runtime (winsqlite3.dll on Windows, libsqlite3 on POSIX) and the
// handful of C API entry points we need are bound by name. If no library is
// present the caller keeps using the in-memory subset, and sqlite3.engine()
// reports which one is active.
// =============================================================================

#include "rudy/stdlib/sqlite_native.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE SqlLibHandle;
static SqlLibHandle sqlLibOpen(const char* name) { return LoadLibraryA(name); }
static void* sqlLibSym(SqlLibHandle h, const char* name) {
    FARPROC proc = GetProcAddress(h, name);
    void* out = NULL;
    /* Function-pointer to object-pointer conversion is a CStyle extension;
     * memcpy keeps /W4 /WX clean and is size-safe on every supported ABI. */
    if (proc) memcpy(&out, &proc, sizeof(out));
    return out;
}
#else
#include <dlfcn.h>
typedef void* SqlLibHandle;
static SqlLibHandle sqlLibOpen(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
static void* sqlLibSym(SqlLibHandle h, const char* name) { return dlsym(h, name); }
#endif

/* Opaque SQLite types (we never include sqlite3.h). */
typedef struct sqlite3 sqlite3;
typedef struct sqlite3_stmt sqlite3_stmt;

#define SQLITE_OK   0
#define SQLITE_ROW  100
#define SQLITE_DONE 101

#define SQLITE_OPEN_READONLY  0x00000001
#define SQLITE_OPEN_READWRITE 0x00000002
#define SQLITE_OPEN_CREATE    0x00000004

#define SQLITE_INTEGER 1
#define SQLITE_FLOAT   2
#define SQLITE_TEXT    3
#define SQLITE_BLOB    4
#define SQLITE_NULL    5

typedef void (*SqliteDestructor)(void*);
#define SQLITE_TRANSIENT ((SqliteDestructor)-1)

typedef struct {
    int         (*open_v2)(const char*, sqlite3**, int, const char*);
    int         (*close_v2)(sqlite3*);
    int         (*db_readonly)(sqlite3*, const char*); /* optional for readonly API */
    const char* (*errmsg)(sqlite3*);
    const char* (*libversion)(void);
    int         (*prepare_v2)(sqlite3*, const char*, int, sqlite3_stmt**, const char**);
    int         (*step)(sqlite3_stmt*);
    int         (*finalize)(sqlite3_stmt*);
    int         (*bind_int64)(sqlite3_stmt*, int, long long);
    int         (*bind_double)(sqlite3_stmt*, int, double);
    int         (*bind_text)(sqlite3_stmt*, int, const char*, int, SqliteDestructor);
    int         (*bind_null)(sqlite3_stmt*, int);
    int         (*bind_parameter_count)(sqlite3_stmt*);
    int         (*column_count)(sqlite3_stmt*);
    const char* (*column_name)(sqlite3_stmt*, int);
    int         (*column_type)(sqlite3_stmt*, int);
    long long   (*column_int64)(sqlite3_stmt*, int);
    double      (*column_double)(sqlite3_stmt*, int);
    const unsigned char* (*column_text)(sqlite3_stmt*, int);
    const void* (*column_blob)(sqlite3_stmt*, int);
    int         (*column_bytes)(sqlite3_stmt*, int);
    int         (*changes)(sqlite3*);
} SqliteApi;

static SqliteApi g_api;
static SqlLibHandle g_lib = NULL;
static bool g_tried = false;
static bool g_ok = false;
static char g_version[64] = "";
static char g_library[64] = "";

static bool loadApi(void) {
    if (g_tried) return g_ok;
    g_tried = true;

    static const char* candidates[] = {
#ifdef _WIN32
        "winsqlite3.dll", "sqlite3.dll",
#else
        "libsqlite3.so.0", "libsqlite3.so", "libsqlite3.dylib",
#endif
        NULL
    };

    for (int i = 0; candidates[i] != NULL && !g_lib; i++) {
        SqlLibHandle h = sqlLibOpen(candidates[i]);
        if (!h) continue;
        g_lib = h;
        snprintf(g_library, sizeof(g_library), "%s", candidates[i]);
    }
    if (!g_lib) return false;

#define BIND(field, symbol) do { \
        void* sym = sqlLibSym(g_lib, symbol); \
        if (!sym) { return false; } \
        memcpy(&g_api.field, &sym, sizeof(sym)); \
    } while (0)

    BIND(open_v2, "sqlite3_open_v2");
    BIND(close_v2, "sqlite3_close_v2");
    BIND(errmsg, "sqlite3_errmsg");
    BIND(libversion, "sqlite3_libversion");
    BIND(prepare_v2, "sqlite3_prepare_v2");
    BIND(step, "sqlite3_step");
    BIND(finalize, "sqlite3_finalize");
    BIND(bind_int64, "sqlite3_bind_int64");
    BIND(bind_double, "sqlite3_bind_double");
    BIND(bind_text, "sqlite3_bind_text");
    BIND(bind_null, "sqlite3_bind_null");
    BIND(bind_parameter_count, "sqlite3_bind_parameter_count");
    BIND(column_count, "sqlite3_column_count");
    BIND(column_name, "sqlite3_column_name");
    BIND(column_type, "sqlite3_column_type");
    BIND(column_int64, "sqlite3_column_int64");
    BIND(column_double, "sqlite3_column_double");
    BIND(column_text, "sqlite3_column_text");
    BIND(column_blob, "sqlite3_column_blob");
    BIND(column_bytes, "sqlite3_column_bytes");
    BIND(changes, "sqlite3_changes");
#undef BIND

    /* Older library availability must not regress the existing RW API.
     * Only an explicit read-only open requires this extra capability. */
    void* readonlySym = sqlLibSym(g_lib, "sqlite3_db_readonly");
    if (readonlySym) memcpy(&g_api.db_readonly, &readonlySym, sizeof(readonlySym));

    const char* v = g_api.libversion ? g_api.libversion() : NULL;
    snprintf(g_version, sizeof(g_version), "%s (%s)", v ? v : "unknown", g_library);
    g_ok = true;
    return true;
}

bool sqliteNativeAvailable(void) {
    return loadApi();
}

const char* sqliteNativeVersion(void) {
    return loadApi() ? g_version : "unavailable";
}

const char* sqliteNativeLibrary(void) {
    return loadApi() ? g_library : "";
}

static void setErr(char* err, size_t errLen, const char* fmt, ...) {
    if (!err || errLen == 0) return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(err, errLen, fmt, args);
    va_end(args);
}

void* sqliteNativeOpen(const char* path, char* err, size_t errLen) {
    if (!loadApi()) {
        setErr(err, errLen, "no native SQLite library available");
        return NULL;
    }
    sqlite3* db = NULL;
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    int rc = g_api.open_v2(path ? path : ":memory:", &db, flags, NULL);
    if (rc != SQLITE_OK) {
        const char* msg = (db && g_api.errmsg) ? g_api.errmsg(db) : "open failed";
        setErr(err, errLen, "%s", msg ? msg : "open failed");
        if (db) g_api.close_v2(db);
        return NULL;
    }
    return db;
}

static bool sqliteOrdinaryExistingFile(const char* path) {
    /* This explicit API takes ordinary filesystem paths, not special memory
     * databases or SQLite URI strings. This is not a path security sandbox. */
    if (!path || !path[0] || strcmp(path, ":memory:") == 0 ||
        strncmp(path, "file:", 5) == 0) return false;
#ifdef _WIN32
    struct _stat64 st;
    return _stat64(path, &st) == 0 && (st.st_mode & _S_IFMT) == _S_IFREG;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

void* sqliteNativeOpenReadOnly(const char* path, char* err, size_t errLen) {
    if (!loadApi() || !g_api.db_readonly) {
        setErr(err, errLen, "native SQLite read-only capability unavailable");
        return NULL;
    }
    if (!sqliteOrdinaryExistingFile(path)) {
        setErr(err, errLen, "read-only SQLite requires an existing ordinary database file");
        return NULL;
    }

    sqlite3* db = NULL;
    int rc = g_api.open_v2(path, &db, SQLITE_OPEN_READONLY, NULL);
    if (rc != SQLITE_OK || !db) {
        const char* msg = (db && g_api.errmsg) ? g_api.errmsg(db) : "read-only open failed";
        setErr(err, errLen, "%s", msg ? msg : "read-only open failed");
        if (db) g_api.close_v2(db);
        return NULL;
    }
    if (g_api.db_readonly(db, "main") != 1) {
        setErr(err, errLen, "native SQLite main database read-only mode not confirmed");
        g_api.close_v2(db);
        return NULL;
    }

    /* query_only is an additional connection-local setting, not the primary
     * file access mode. Verify the setting before returning the handle. */
    if (!sqliteNativeExecute(db, "PRAGMA query_only = ON", 0, NULL, NULL, err, errLen)) {
        g_api.close_v2(db);
        return NULL;
    }
    sqlite3_stmt* stmt = NULL;
    rc = g_api.prepare_v2(db, "PRAGMA query_only", -1, &stmt, NULL);
    bool queryOnly = rc == SQLITE_OK && stmt && g_api.step(stmt) == SQLITE_ROW &&
                     g_api.column_type(stmt, 0) == SQLITE_INTEGER &&
                     g_api.column_int64(stmt, 0) == 1;
    if (stmt && g_api.finalize(stmt) != SQLITE_OK) queryOnly = false;
    if (!queryOnly) {
        setErr(err, errLen, "native SQLite query-only setting not confirmed");
        g_api.close_v2(db);
        return NULL;
    }
    return db;
}

void sqliteNativeClose(void* handle) {
    if (!handle || !loadApi()) return;
    g_api.close_v2((sqlite3*)handle);
}

/* Bind the positional arguments of one statement. Returns false on a type or
 * arity mismatch (the caller reports it). */
static bool bindParams(sqlite3_stmt* stmt, int argc, Value* argv, char* err, size_t errLen) {
    int want = g_api.bind_parameter_count ? g_api.bind_parameter_count(stmt) : 0;
    if (want != argc) {
        setErr(err, errLen, "statement expects %d parameter%s but %d %s supplied",
               want, want == 1 ? "" : "s", argc, argc == 1 ? "was" : "were");
        return false;
    }
    for (int i = 0; i < argc; i++) {
        int idx = i + 1;
        Value v = argv[i];
        if (IS_NONE(v)) {
            g_api.bind_null(stmt, idx);
        } else if (IS_BOOL(v)) {
            g_api.bind_int64(stmt, idx, AS_BOOL(v) ? 1 : 0);
        } else if (IS_INT(v)) {
            g_api.bind_int64(stmt, idx, (long long)AS_INT(v));
        } else if (IS_FLOAT(v)) {
            g_api.bind_double(stmt, idx, AS_FLOAT(v));
        } else if (IS_STRING(v)) {
            ObjString* s = AS_STRING(v);
            g_api.bind_text(stmt, idx, objStringChars(s), s->length, SQLITE_TRANSIENT);
        } else {
            setErr(err, errLen, "unsupported parameter type at position %d (use str/int/float/bool/None)", idx);
            return false;
        }
    }
    return true;
}

bool sqliteNativeExecute(void* handle, const char* sql, int argc, Value* argv,
                         int64_t* affected, char* err, size_t errLen) {
    if (!handle || !sql) return false;
    if (affected) *affected = 0;

    sqlite3* db = (sqlite3*)handle;
    const char* tail = sql;
    bool bound = false;

    while (tail && *tail) {
        sqlite3_stmt* stmt = NULL;
        const char* next = NULL;
        int rc = g_api.prepare_v2(db, tail, -1, &stmt, &next);
        if (rc != SQLITE_OK) {
            setErr(err, errLen, "%s", g_api.errmsg ? g_api.errmsg(db) : "prepare failed");
            if (stmt) g_api.finalize(stmt);
            return false;
        }
        if (stmt == NULL) {
            tail = next;
            continue;
        }
        int want = g_api.bind_parameter_count ? g_api.bind_parameter_count(stmt) : 0;
        if (want > 0 && !bound) {
            if (!bindParams(stmt, argc, argv, err, errLen)) {
                g_api.finalize(stmt);
                return false;
            }
            bound = true;
        }
        do {
            rc = g_api.step(stmt);
        } while (rc == SQLITE_ROW);
        if (rc != SQLITE_DONE) {
            setErr(err, errLen, "%s", g_api.errmsg ? g_api.errmsg(db) : "execution failed");
            g_api.finalize(stmt);
            return false;
        }
        g_api.finalize(stmt);
        tail = next;
    }

    if (affected && g_api.changes) *affected = (int64_t)g_api.changes(db);
    return true;
}

static Value columnValue(sqlite3_stmt* stmt, int col) {
    switch (g_api.column_type(stmt, col)) {
        case SQLITE_INTEGER:
            return INT_VAL((int64_t)g_api.column_int64(stmt, col));
        case SQLITE_FLOAT:
            return FLOAT_VAL(g_api.column_double(stmt, col));
        case SQLITE_TEXT: {
            const unsigned char* txt = g_api.column_text(stmt, col);
            int len = g_api.column_bytes(stmt, col);
            if (!txt) return NONE_VAL;
            return OBJ_VAL(copyString((const char*)txt, len));
        }
        case SQLITE_BLOB: {
            const void* blob = g_api.column_blob(stmt, col);
            int len = g_api.column_bytes(stmt, col);
            if (!blob) return NONE_VAL;
            return OBJ_VAL(copyString((const char*)blob, len));
        }
        default:
            return NONE_VAL;
    }
}

Value sqliteNativeQuery(void* handle, const char* sql, int argc, Value* argv,
                        char* err, size_t errLen) {
    if (!handle || !sql) return NONE_VAL;
    sqlite3* db = (sqlite3*)handle;
    const char* tail = sql;
    bool bound = false;

    ObjList* rows = newList();
    push(OBJ_VAL(rows));

    while (tail && *tail) {
        sqlite3_stmt* stmt = NULL;
        const char* next = NULL;
        int rc = g_api.prepare_v2(db, tail, -1, &stmt, &next);
        if (rc != SQLITE_OK) {
            setErr(err, errLen, "%s", g_api.errmsg ? g_api.errmsg(db) : "prepare failed");
            if (stmt) g_api.finalize(stmt);
            pop();
            return NONE_VAL;
        }
        if (stmt == NULL) {
            tail = next;
            continue;
        }
        int want = g_api.bind_parameter_count ? g_api.bind_parameter_count(stmt) : 0;
        if (want > 0 && !bound) {
            if (!bindParams(stmt, argc, argv, err, errLen)) {
                g_api.finalize(stmt);
                pop();
                return NONE_VAL;
            }
            bound = true;
        }
        int cols = g_api.column_count(stmt);
        while ((rc = g_api.step(stmt)) == SQLITE_ROW) {
            if (cols <= 0) continue;
            ObjDict* row = newDict();
            push(OBJ_VAL(row));
            for (int c = 0; c < cols; c++) {
                const char* name = g_api.column_name(stmt, c);
                ObjString* key = copyString(name ? name : "col", (int)strlen(name ? name : "col"));
                push(OBJ_VAL(key));
                Value v = columnValue(stmt, c);
                push(v); /* root across dictSet growth / hashing */
                dictSet(row, OBJ_VAL(key), v);
                pop();
                pop();
            }
            listAppend(rows, OBJ_VAL(row));
            pop();
        }
        if (rc != SQLITE_DONE) {
            setErr(err, errLen, "%s", g_api.errmsg ? g_api.errmsg(db) : "query failed");
            g_api.finalize(stmt);
            pop();
            return NONE_VAL;
        }
        g_api.finalize(stmt);
        tail = next;
    }

    return pop();
}
