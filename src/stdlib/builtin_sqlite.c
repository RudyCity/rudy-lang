#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/stdlib/sqlite_native.h"
// ==========================================
// 10. SQLite3 Embedded Database Engine
// ==========================================
//
// I8 NOTE: This is a STUB implementation of SQLite3.
// It does NOT link against libsqlite3. Instead, it provides an in-memory,
// zero-dependency simulation that supports a subset of SQL:
//   - CREATE TABLE, INSERT INTO, SELECT (with WHERE), UPDATE, DELETE
//   - No persistence (data is lost when the program exits)
//   - No transactions, no JOINs, no subqueries, no indexes
//   - String comparison only (no type coercion in WHERE clauses)
//
// For production use with a real SQLite3 file database, link against
// libsqlite3 and replace these functions with sqlite3_open / sqlite3_exec.
//

/* The built-in engine is an in-memory SQL subset simulation (see the note at
 * the top of this file) with no prepared statements. A '?' placeholder used to
 * be parsed as the number 0, so a parameterized INSERT silently stored a
 * zeroed row; report the unsupported construct instead of corrupting data. */
static bool sqliteHasPlaceholder(const char* sql) {
    bool inString = false;
    char quote = 0;
    for (const char* p = sql; *p; p++) {
        if (inString) {
            if (*p == quote) inString = false;
            continue;
        }
        if (*p == '\'' || *p == '"') { inString = true; quote = *p; continue; }
        if (*p == '?') return true;
    }
    return false;
}

/* Opt-out knob for tests that specifically exercise the in-memory subset. */
static bool sqliteForceSimulation(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* mode = getenv("RUDY_SQLITE");
        cached = (mode && (strcmp(mode, "simulation") == 0 || strcmp(mode, "subset") == 0)) ? 1 : 0;
    }
    return cached == 1;
}

static Value sqlite3Connect(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("sqlite3.connect() requires a database path string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjSqliteDb* db = newSqliteDb(path);

    /* Prefer the runtime-loaded native SQLite library; fall back to the
     * in-memory subset only when no library is present (or when explicitly
     * requested through RUDY_SQLITE=simulation). */
    if (!sqliteForceSimulation() && sqliteNativeAvailable()) {
        char err[256] = {0};
        void* native = sqliteNativeOpen(path, err, sizeof(err));
        if (!native) {
            runtimeError("sqlite3: cannot open '%s': %s", path, err[0] ? err : "unknown error");
            return NONE_VAL;
        }
        db->nativeDb = native;
    }
    return OBJ_VAL(db);
}

static Value sqlite3ConnectReadOnly(int argc, Value* args) {
    if (argc != 1 || !IS_STRING(args[0])) {
        runtimeError("sqlite3.connect_readonly() requires one ordinary database path string.");
        return NONE_VAL;
    }
    if (sqliteForceSimulation() || !sqliteNativeAvailable()) {
        runtimeError("sqlite3.connect_readonly(): native SQLite engine required (no simulation fallback).");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    char err[256] = {0};
    void* native = sqliteNativeOpenReadOnly(path, err, sizeof(err));
    if (!native) {
        runtimeError("sqlite3.connect_readonly(): %s", err[0] ? err : "read-only open failed");
        return NONE_VAL;
    }
    ObjSqliteDb* db = newSqliteDb(path);
    db->nativeDb = native;
    return OBJ_VAL(db);
}

bool sqliteDbExecute(ObjSqliteDb* db, const char* sql, int argc, Value* argv, int* outAffected) {
    if (!db || !sql) return false;
    if (!db->isOpen) {
        runtimeError("Cannot execute on closed database.");
        return false;
    }
    if (db->nativeDb) {
        char err[512] = {0};
        int64_t affected = 0;
        if (!sqliteNativeExecute(db->nativeDb, sql, argc, argv, &affected, err, sizeof(err))) {
            runtimeError("sqlite3: %s", err[0] ? err : "execution failed");
            return false;
        }
        if (outAffected) *outAffected = (int)affected;
        return true;
    }
    if (argc > 0) {
        runtimeError("sqlite3: bound parameters need the native engine (no SQLite library found); "
                     "inline literal values instead");
        return false;
    }
    return sqliteExecuteInternal(db, sql, outAffected);
}

Value sqliteDbQuery(ObjSqliteDb* db, const char* sql, int argc, Value* argv) {
    if (!db || !sql) return NONE_VAL;
    if (!db->isOpen) {
        runtimeError("Cannot query closed database.");
        return NONE_VAL;
    }
    if (db->nativeDb) {
        char err[512] = {0};
        Value rows = sqliteNativeQuery(db->nativeDb, sql, argc, argv, err, sizeof(err));
        if (IS_NONE(rows)) {
            runtimeError("sqlite3: %s", err[0] ? err : "query failed");
            return NONE_VAL;
        }
        return rows;
    }
    if (argc > 0) {
        runtimeError("sqlite3: bound parameters need the native engine (no SQLite library found); "
                     "inline literal values instead");
        return NONE_VAL;
    }
    return sqliteQueryInternal(db, sql);
}

void sqliteDbClose(ObjSqliteDb* db) {
    if (!db) return;
    if (db->nativeDb) {
        sqliteNativeClose(db->nativeDb);
        db->nativeDb = NULL;
    }
    db->isOpen = false;
}

static Value sqliteEngineNative(int argc, Value* args) {
    (void)argc; (void)args;
    const char* engine = (sqliteForceSimulation() || !sqliteNativeAvailable()) ? "simulation" : "native";
    return OBJ_VAL(copyString(engine, (int)strlen(engine)));
}

static Value sqliteVersionNative(int argc, Value* args) {
    (void)argc; (void)args;
    if (!sqliteForceSimulation() && sqliteNativeAvailable()) {
        const char* v = sqliteNativeVersion();
        return OBJ_VAL(copyString(v, (int)strlen(v)));
    }
    const char* fallback = "in-memory SQL subset (no native library)";
    return OBJ_VAL(copyString(fallback, (int)strlen(fallback)));
}

bool sqliteExecuteInternal(ObjSqliteDb* db, const char* sql, int* outAffected) {
    if (!db->isOpen) {
        runtimeError("Cannot execute on closed database.");
        return false;
    }
    while (*sql == ' ' || *sql == '\t' || *sql == '\n' || *sql == '\r') sql++;

    if (_strnicmp(sql, "UPDATE", 6) == 0) {
        runtimeError("sqlite3: UPDATE is not implemented by the built-in in-memory SQL subset "
                     "(supported: CREATE TABLE, INSERT, DELETE, SELECT).");
        return false;
    }
    if (sqliteHasPlaceholder(sql)) {
        runtimeError("sqlite3: bound parameters ('?') are not supported by the built-in in-memory "
                     "SQL subset; inline literal values in the SQL text.");
        return false;
    }

    if (_strnicmp(sql, "CREATE TABLE", 12) == 0) {
        const char* p = sql + 12;
        while (*p == ' ') p++;
        if (_strnicmp(p, "IF NOT EXISTS", 13) == 0) {
            p += 13;
            while (*p == ' ') p++;
        }
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != '(' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        ObjString* tNameStr = copyString(tableName, tlen);
        push(OBJ_VAL(tNameStr)); /* T32: root across newList */
        ObjList* rowList = newList();
        pop();
        tableSet(&db->tables, tNameStr, OBJ_VAL(rowList));
        if (outAffected) *outAffected = 0;
        return true;
    }

    if (_strnicmp(sql, "INSERT INTO", 11) == 0) {
        const char* p = sql + 11;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != '(' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        char cols[16][64];
        int colCount = 0;
        while (*p == ' ') p++;
        if (*p == '(') {
            p++;
            while (*p && *p != ')') {
                while (*p == ' ' || *p == ',') p++;
                if (colCount >= 16) {
                    runtimeError("sqlite3: maximum columns exceeded (limit: 16).");
                    return false;
                }
                int clen = 0;
                while (*p && *p != ' ' && *p != ',' && *p != ')' && clen < 63) {
                    cols[colCount][clen++] = *p++;
                }
                cols[colCount][clen] = '\0';
                if (clen > 0) colCount++;
            }
            if (*p == ')') p++;
        }

        const char* vpos = strstr(p, "VALUES");
        if (!vpos) vpos = strstr(p, "values");
        if (vpos) {
            p = vpos + 6;
            while (*p == ' ' || *p == '(') p++;

            ObjDict* rowDict = newDict();
            push(OBJ_VAL(rowDict)); /* KI-27 (T33): root across the VALUES loop */
            int valIdx = 0;
            while (*p && *p != ')') {
                while (*p == ' ' || *p == ',') p++;
                if (*p == '\'') {
                    p++;
                    char strVal[512];
                    int slen = 0;
                    while (*p && *p != '\'' && slen < 511) {
                        strVal[slen++] = *p++;
                    }
                    strVal[slen] = '\0';
                    if (*p == '\'') p++;

                    const char* colKey = (valIdx < colCount) ? cols[valIdx] : "col";
                    char autoCol[32];
                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    ObjString* colKeyStr = copyString(colKey, (int)strlen(colKey));
                    push(OBJ_VAL(colKeyStr)); /* KI-27 (T33): key-first (arg-eval window) */
                    dictSet(rowDict, OBJ_VAL(colKeyStr), OBJ_VAL(copyString(strVal, slen)));
                    pop();
                } else {
                    char numBuf[64];
                    int nlen = 0;
                    while (*p && *p != ',' && *p != ')' && *p != ' ' && nlen < 63) {
                        numBuf[nlen++] = *p++;
                    }
                    numBuf[nlen] = '\0';
                    Value v = INT_VAL(atoll(numBuf));
                    if (strchr(numBuf, '.')) v = FLOAT_VAL(atof(numBuf));
                    const char* colKey = (valIdx < colCount) ? cols[valIdx] : "col";
                    char autoCol[32];
                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    ObjString* colKeyStr = copyString(colKey, (int)strlen(colKey));
                    push(OBJ_VAL(colKeyStr)); /* KI-27 (T33): key-first (arg-eval window) */
                    dictSet(rowDict, OBJ_VAL(colKeyStr), v);
                    pop();
                }
                valIdx++;
                while (*p == ' ') p++;
            }

            ObjString* tNameStr = copyString(tableName, tlen);
            push(OBJ_VAL(tNameStr)); /* KI-27 (T33): root across the store window */
            Value tblVal;
            if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
                listAppend(AS_LIST(tblVal), OBJ_VAL(rowDict));
            } else {
                ObjList* list = newList();
                listAppend(list, OBJ_VAL(rowDict));
                tableSet(&db->tables, tNameStr, OBJ_VAL(list));
            }
            pop(); /* KI-27 (T33): tNameStr */
            pop(); /* KI-27 (T33): rowDict */
            if (outAffected) *outAffected = 1;
            return true;
        }
    }

    if (_strnicmp(sql, "DELETE FROM", 11) == 0) {
        const char* p = sql + 11;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != ';' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';
        ObjString* tNameStr = copyString(tableName, tlen);
        push(OBJ_VAL(tNameStr)); /* KI-27 (T33): root across the WHERE loop */
        Value tblVal;
        int count = 0;
        if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
            ObjList* l = AS_LIST(tblVal);
            const char* wherePos = strstr(p, "WHERE");
            if (!wherePos) wherePos = strstr(p, "where");
            if (!wherePos) {
                count = l->items.count;
                l->items.count = 0;
            } else {
                const char* wp = wherePos + 5;
                while (*wp == ' ') wp++;
                char condCol[64]; int clen = 0;
                while (*wp && *wp != ' ' && *wp != '=' && clen < 63) condCol[clen++] = *wp++;
                condCol[clen] = '\0';
                while (*wp == ' ' || *wp == '=') wp++;
                char condVal[128]; int vlen = 0;
                bool isStr = (*wp == '\'');
                if (isStr) wp++;
                while (*wp && *wp != ';' && *wp != ' ' && (!isStr || *wp != '\'') && vlen < 127) {
                    condVal[vlen++] = *wp++;
                }
                condVal[vlen] = '\0';

                ObjString* condColObj = copyString(condCol, clen);
                push(OBJ_VAL(condColObj));
                ObjList* retained = newList();
                push(OBJ_VAL(retained));
                for (int i = 0; i < l->items.count; i++) {
                    Value rowVal = l->items.values[i];
                    push(rowVal); /* KI-27 (T33): root across valueToStringAlloc */
                    bool match = false;
                    if (IS_DICT(rowVal)) {
                        ObjDict* d = AS_DICT(rowVal);
                        Value colVal;
                        if (dictGet(d, OBJ_VAL(condColObj), &colVal)) {
                            char* s = valueToStringAlloc(colVal);
                            if (isStr && IS_STRING(colVal) && strcmp(AS_CSTRING(colVal), condVal) == 0) match = true;
                            else if (!isStr && (strcmp(s, condVal) == 0 || (IS_INT(colVal) && AS_INT(colVal) == atoll(condVal)))) match = true;
                            free(s);
                        }
                    }
                    if (match) {
                        count++;
                    } else {
                        listAppend(retained, rowVal);
                    }
                    pop(); /* KI-27 (T33): rowVal */
                }
                tableSet(&db->tables, tNameStr, OBJ_VAL(retained));
                pop(); // retained
                pop(); // condColObj
            }
        }
        pop(); /* KI-27 (T33): tNameStr */
        if (outAffected) *outAffected = count;
        return true;
    }

    if (outAffected) *outAffected = 0;
    return true;
}

Value sqliteQueryInternal(ObjSqliteDb* db, const char* sql) {
    if (!db->isOpen) {
        runtimeError("Cannot query closed database.");
        return NONE_VAL;
    }
    while (*sql == ' ') sql++;
    if (sqliteHasPlaceholder(sql)) {
        runtimeError("sqlite3: bound parameters ('?') are not supported by the built-in in-memory "
                     "SQL subset; inline literal values in the SQL text.");
        return NONE_VAL;
    }
    if (_strnicmp(sql, "SELECT", 6) == 0) {
        const char* fromPos = strstr(sql, "FROM");
        if (!fromPos) fromPos = strstr(sql, "from");
        if (!fromPos) {
            return OBJ_VAL(newList());
        }
        const char* p = fromPos + 4;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != ';' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        ObjString* tNameStr = copyString(tableName, tlen);
        Value tblVal;
        if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
            ObjList* srcList = AS_LIST(tblVal);
            const char* wherePos = strstr(p, "WHERE");
            if (!wherePos) wherePos = strstr(p, "where");
            if (!wherePos) {
                ObjList* res = newList();
                for (int i = 0; i < srcList->items.count; i++) {
                    listAppend(res, srcList->items.values[i]);
                }
                return OBJ_VAL(res);
            } else {
                p = wherePos + 5;
                while (*p == ' ') p++;
                char condCol[64]; int clen = 0;
                while (*p && *p != ' ' && *p != '=' && clen < 63) condCol[clen++] = *p++;
                condCol[clen] = '\0';
                while (*p == ' ' || *p == '=') p++;
                char condVal[128]; int vlen = 0;
                bool isStr = (*p == '\'');
                if (isStr) p++;
                while (*p && *p != ';' && *p != ' ' && (!isStr || *p != '\'') && vlen < 127) {
                    condVal[vlen++] = *p++;
                }
                condVal[vlen] = '\0';

                ObjString* condColObj = copyString(condCol, clen);
                push(OBJ_VAL(condColObj));
                ObjList* res = newList();
                push(OBJ_VAL(res));
                for (int i = 0; i < srcList->items.count; i++) {
                    Value rowVal = srcList->items.values[i];
                    push(rowVal); /* KI-27 (T33): root across valueToStringAlloc */
                    if (IS_DICT(rowVal)) {
                        ObjDict* d = AS_DICT(rowVal);
                        Value colVal;
                        if (dictGet(d, OBJ_VAL(condColObj), &colVal)) {
                            char* s = valueToStringAlloc(colVal);
                            bool match = false;
                            if (isStr && IS_STRING(colVal) && strcmp(AS_CSTRING(colVal), condVal) == 0) match = true;
                            else if (!isStr && (strcmp(s, condVal) == 0 || (IS_INT(colVal) && AS_INT(colVal) == atoll(condVal)))) match = true;
                            free(s);
                            if (match) listAppend(res, rowVal);
                        }
                    }
                    pop(); /* KI-27 (T33): rowVal */
                }
                pop(); // res
                pop(); // condColObj
                return OBJ_VAL(res);
            }
        }
    }
    return OBJ_VAL(newList());
}


void registerBuiltinSqlite(void) {
    ObjModule* sqlMod = getOrCreateModule("sqlite3");
    defineNativeInTable(&sqlMod->globals, "connect", sqlite3Connect, -1);
    defineNativeInTable(&sqlMod->globals, "connect_readonly", sqlite3ConnectReadOnly, 1);
    defineNativeInTable(&sqlMod->globals, "engine", sqliteEngineNative, 0);
    defineNativeInTable(&sqlMod->globals, "version", sqliteVersionNative, 0);
}
