#include "rudy/builtin_internal.h"

bool callFileMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_FILE(receiver)) {
        ObjFile* file = AS_FILE(receiver);

        if (strcmp(methodName, "read") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            fseek(file->handle, 0L, SEEK_END);
            long rawSize = ftell(file->handle);
            rewind(file->handle);

            if (rawSize < 0) {
                runtimeError("Cannot determine file size for read.");
                return false;
            }
            size_t size = (size_t)rawSize;

            char* buffer = ALLOCATE(char, size + 1);
            size_t readCount = fread(buffer, sizeof(char), size, file->handle);
            buffer[readCount] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, (int)readCount));
            return true;
        }

        if (strcmp(methodName, "readline") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            char lineBuf[4096];
            if (fgets(lineBuf, sizeof(lineBuf), file->handle) == NULL) {
                *outResult = OBJ_VAL(copyString("", 0));
            } else {
                *outResult = OBJ_VAL(copyString(lineBuf, (int)strlen(lineBuf)));
            }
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
            size_t written = fwrite(str->chars, sizeof(char), str->length, file->handle);
            *outResult = INT_VAL((int64_t)written);
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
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
            int affected = 0;
            if (!sqliteExecuteInternal(db, AS_CSTRING(args[0]), &affected)) {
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
            *outResult = sqliteQueryInternal(db, AS_CSTRING(args[0]));
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            db->isOpen = false;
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
