#include "rudy/stdlib/builtin_internal.h"

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

bool callFileMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_FILE(receiver)) {
        ObjFile* file = AS_FILE(receiver);

        if (strcmp(methodName, "read") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            int64_t requested = -1;
            if (argCount >= 1 && (IS_INT(args[0]) || IS_FLOAT(args[0]))) {
                requested = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_FLOAT(args[0]);
            }
            if (requested == 0) {
                *outResult = OBJ_VAL(copyString("", 0));
                return true;
            }
            if (requested > 0) {
                char* buffer = ALLOCATE(char, (size_t)requested + 1);
                if (!buffer) {
                    runtimeError("Cannot allocate memory for file read.");
                    return false;
                }
                size_t readCount = fread(buffer, sizeof(char), (size_t)requested, file->handle);
                buffer[readCount] = '\0';
                *outResult = OBJ_VAL(takeString(buffer, (int)readCount));
                return true;
            }
            // requested < 0: read from current position to EOF
            int64_t cur = FTELL64(file->handle);
            if (cur >= 0) {
                if (FSEEK64(file->handle, 0LL, SEEK_END) == 0) {
                    int64_t end = FTELL64(file->handle);
                    FSEEK64(file->handle, cur, SEEK_SET);
                    int64_t remaining = (end > cur) ? (end - cur) : 0;
                    char* buffer = ALLOCATE(char, (size_t)remaining + 1);
                    if (!buffer) {
                        runtimeError("Cannot allocate memory for file read.");
                        return false;
                    }
                    size_t readCount = fread(buffer, sizeof(char), (size_t)remaining, file->handle);
                    buffer[readCount] = '\0';
                    *outResult = OBJ_VAL(takeString(buffer, (int)readCount));
                    return true;
                }
            }
            size_t cap = 4096;
            size_t total = 0;
            char* buf = (char*)malloc(cap);
            if (!buf) {
                runtimeError("Cannot allocate memory for file read.");
                return false;
            }
            while (true) {
                if (total + 4096 > cap) {
                    cap *= 2;
                    char* newBuf = (char*)realloc(buf, cap);
                    if (!newBuf) { free(buf); runtimeError("Cannot allocate memory for file read."); return false; }
                    buf = newBuf;
                }
                size_t n = fread(buf + total, 1, 4096, file->handle);
                total += n;
                if (n < 4096) break;
            }
            buf[total] = '\0';
            *outResult = OBJ_VAL(copyString(buf, (int)total));
            free(buf);
            return true;
        }

        if (strcmp(methodName, "tell") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            long pos = ftell(file->handle);
            *outResult = INT_VAL((int64_t)pos);
            return true;
        }

        if (strcmp(methodName, "flush") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            fflush(file->handle);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "readlines") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            ObjList* list = newList();
            push(OBJ_VAL(list));
            char lineBuf[4096];
            while (fgets(lineBuf, sizeof(lineBuf), file->handle) != NULL) {
                size_t len = strlen(lineBuf);
                if (len < sizeof(lineBuf) - 1 || lineBuf[len - 1] == '\n') {
                    listAppend(list, OBJ_VAL(copyString(lineBuf, (int)len)));
                } else {
                    size_t cap = 8192;
                    char* heapBuf = (char*)malloc(cap);
                    if (heapBuf) {
                        memcpy(heapBuf, lineBuf, len);
                        while (len > 0 && heapBuf[len - 1] != '\n') {
                            if (len + 4096 >= cap) {
                                cap *= 2;
                                char* nb = (char*)realloc(heapBuf, cap);
                                if (!nb) break;
                                heapBuf = nb;
                            }
                            if (fgets(heapBuf + len, (int)(cap - len), file->handle) == NULL) break;
                            len += strlen(heapBuf + len);
                        }
                        listAppend(list, OBJ_VAL(copyString(heapBuf, (int)len)));
                        free(heapBuf);
                    }
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "readline") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            char stackBuf[4096];
            if (fgets(stackBuf, sizeof(stackBuf), file->handle) == NULL) {
                *outResult = OBJ_VAL(copyString("", 0));
                return true;
            }
            size_t len = strlen(stackBuf);
            if (len < sizeof(stackBuf) - 1 || stackBuf[len - 1] == '\n') {
                *outResult = OBJ_VAL(copyString(stackBuf, (int)len));
                return true;
            }
            size_t cap = 8192;
            char* heapBuf = (char*)malloc(cap);
            if (!heapBuf) {
                *outResult = OBJ_VAL(copyString(stackBuf, (int)len));
                return true;
            }
            memcpy(heapBuf, stackBuf, len);
            while (len > 0 && heapBuf[len - 1] != '\n') {
                if (len + 4096 >= cap) {
                    cap *= 2;
                    char* newBuf = (char*)realloc(heapBuf, cap);
                    if (!newBuf) break;
                    heapBuf = newBuf;
                }
                if (fgets(heapBuf + len, (int)(cap - len), file->handle) == NULL) break;
                len += strlen(heapBuf + len);
            }
            *outResult = OBJ_VAL(copyString(heapBuf, (int)len));
            free(heapBuf);
            return true;
        }
        if (strcmp(methodName, "seek") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            int64_t offset = 0;
            int whence = SEEK_SET;
            if (argCount >= 1 && (IS_INT(args[0]) || IS_FLOAT(args[0]))) {
                offset = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_FLOAT(args[0]);
            }
            if (argCount >= 2 && (IS_INT(args[1]) || IS_FLOAT(args[1]))) {
                int w = (int)(IS_INT(args[1]) ? AS_INT(args[1]) : AS_FLOAT(args[1]));
                if (w == 1) whence = SEEK_CUR;
                else if (w == 2) whence = SEEK_END;
            }
            int res = FSEEK64(file->handle, offset, whence);
            *outResult = INT_VAL((int64_t)res);
            return true;
        }

        if (strcmp(methodName, "tell") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            int64_t pos = FTELL64(file->handle);
            *outResult = INT_VAL(pos);
            return true;
        }

        if (strcmp(methodName, "write") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("write() requires 1 string argument.");
                return false;
            }
            ObjString* str = AS_STRING(args[0]);
            size_t written = fwrite(objStringChars(str), sizeof(char), str->length, file->handle);
            *outResult = INT_VAL((int64_t)written);
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: close deletes */
                file->deleteOnClose = false;
            }
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: __exit__ deletes */
                file->deleteOnClose = false;
            }
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "encoding") == 0) {
            *outResult = file->encoding ? OBJ_VAL(copyString(file->encoding, (int)strlen(file->encoding))) : OBJ_VAL(copyString("utf-8", 5));
            return true;
        }

        if (strcmp(methodName, "mode") == 0) {
            *outResult = file->mode ? OBJ_VAL(copyString(file->mode, (int)strlen(file->mode))) : OBJ_VAL(copyString("r", 1));
            return true;
        }

        if (strcmp(methodName, "name") == 0) {
            *outResult = file->path ? OBJ_VAL(copyString(file->path, (int)strlen(file->path))) : OBJ_VAL(copyString("", 0));
            return true;
        }
    }


    return false;
}

bool callSqliteMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_SQLITE_DB(receiver)) {
        ObjSqliteDb* db = AS_SQLITE_DB(receiver);

        if (strcmp(methodName, "execute") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("execute() requires a SQL string argument.");
                return false;
            }
            /* Optional second argument: positional '?' parameters. */
            int paramCount = 0;
            Value* params = NULL;
            if (argCount >= 2 && !IS_NONE(args[1])) {
                if (!IS_LIST(args[1])) {
                    runtimeError("execute() parameters must be a list or tuple.");
                    return false;
                }
                ObjList* paramList = AS_LIST(args[1]);
                paramCount = paramList->items.count;
                params = paramList->items.values;
            }
            int affected = 0;
            if (!sqliteDbExecute(db, AS_CSTRING(args[0]), paramCount, params, &affected)) {
                return false;
            }
            *outResult = INT_VAL((int64_t)affected);
            return true;
        }

        if (strcmp(methodName, "query") == 0 || strcmp(methodName, "fetchall") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("query() requires a SQL string argument.");
                return false;
            }
            int paramCount = 0;
            Value* params = NULL;
            if (argCount >= 2 && !IS_NONE(args[1])) {
                if (!IS_LIST(args[1])) {
                    runtimeError("query() parameters must be a list or tuple.");
                    return false;
                }
                ObjList* paramList = AS_LIST(args[1]);
                paramCount = paramList->items.count;
                params = paramList->items.values;
            }
            *outResult = sqliteDbQuery(db, AS_CSTRING(args[0]), paramCount, params);
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            sqliteDbClose(db);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
            db->isOpen = false;
            *outResult = NONE_VAL;
            return true;
        }
    }


    return false;
}
