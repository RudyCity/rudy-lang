#include "rudy/stdlib/builtin_internal.h"

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

/* ---- byte-exact file primitives -----------------------------------------
 * read()/readline() return a string whose bytes are decoded as codepoints by
 * len(), indexing and slicing; that is the right model for text but wrong for
 * binary data (PPM pixels, ISO images, ELF/GGUF blobs). read_bytes() and
 * write_bytes() move the bytes untouched, so a byte count from one is the
 * byte count of the other. */

static Value fileBytesValue(uint8_t* buffer, int length) {
    ObjBytes* out = allocateBytes(buffer, length);
    free(buffer);
    return OBJ_VAL(out);
}

/* requested < 0: read from the current position to EOF.
 * requested == 0: empty bytes.
 * requested > 0: read up to that many bytes. */
static Value fileReadBytesValue(ObjFile* file, int64_t requested) {
    if (requested == 0) return fileBytesValue(NULL, 0);
    if (requested < 0) {
        size_t capacity = 4096;
        size_t total = 0;
        uint8_t* buffer = (uint8_t*)malloc(capacity);
        if (buffer == NULL) {
            runtimeError("Cannot allocate memory for file read.");
            return NONE_VAL;
        }
        for (;;) {
            if (total == capacity) {
                if (capacity > ((size_t)-1) / 2) break; /* size_t overflow guard */
                capacity *= 2;
                uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
                if (grown == NULL) {
                    free(buffer);
                    runtimeError("Cannot allocate memory for file read.");
                    return NONE_VAL;
                }
                buffer = grown;
            }
            size_t got = fread(buffer + total, 1, capacity - total, file->handle);
            total += got;
            if (got == 0) break;
        }
        return fileBytesValue(buffer, (int)total);
    }
    uint8_t* buffer = (uint8_t*)malloc((size_t)requested);
    if (buffer == NULL) {
        runtimeError("Cannot allocate memory for file read.");
        return NONE_VAL;
    }
    size_t got = fread(buffer, 1, (size_t)requested, file->handle);
    return fileBytesValue(buffer, (int)got);
}

/* One line, byte-exact: stops after '\n' (included) or at EOF. NUL bytes are
 * ordinary data here, so fgets()/strlen() cannot be used. */
static Value fileReadLineBytesValue(ObjFile* file) {
    size_t capacity = 256;
    size_t total = 0;
    uint8_t* buffer = (uint8_t*)malloc(capacity);
    if (buffer == NULL) {
        runtimeError("Cannot allocate memory for file read.");
        return NONE_VAL;
    }
    for (;;) {
        int c = fgetc(file->handle);
        if (c == EOF) break;
        if (total + 1 >= capacity) {
            capacity *= 2;
            uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                runtimeError("Cannot allocate memory for file read.");
                return NONE_VAL;
            }
            buffer = grown;
        }
        buffer[total++] = (uint8_t)c;
        if (c == '\n') break;
    }
    return fileBytesValue(buffer, (int)total);
}

/* Write bytes/bytearray/string (raw string bytes) or a list of ints. Returns
 * the number of bytes written, or -1 after raising a runtime error. */
static int64_t fileWriteRawValue(ObjFile* file, Value data) {
    const uint8_t* bytes = NULL;
    int length = 0;
    uint8_t* scratch = NULL;

    if (IS_BYTES(data)) {
        bytes = AS_BYTES(data)->bytes;
        length = AS_BYTES(data)->length;
    } else if (IS_BYTEARRAY(data)) {
        bytes = AS_BYTEARRAY(data)->bytes;
        length = AS_BYTEARRAY(data)->count;
    } else if (IS_STRING(data)) {
        ObjString* s = AS_STRING(data);
        bytes = (const uint8_t*)objStringChars(s);
        length = s->length;
    } else if (IS_LIST(data)) {
        ObjList* list = AS_LIST(data);
        length = list->items.count;
        if (length > 0) {
            scratch = (uint8_t*)malloc((size_t)length);
            if (scratch == NULL) {
                runtimeError("Cannot allocate memory for file write.");
                return -1;
            }
            for (int i = 0; i < length; i++) {
                Value v = list->items.values[i];
                int64_t n = IS_INT(v) ? AS_INT(v) : (int64_t)AS_NUMBER(v);
                if (n < 0) n = 0;
                if (n > 255) n = 255;
                scratch[i] = (uint8_t)n;
            }
            bytes = scratch;
        }
    } else {
        runtimeError("write() expects bytes, bytearray, string or a list of ints.");
        return -1;
    }

    size_t written = (length > 0) ? fwrite(bytes, 1, (size_t)length, file->handle) : 0;
    if (scratch != NULL) free(scratch);
    return (int64_t)written;
}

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

        if (strcmp(methodName, "read_bytes") == 0 || strcmp(methodName, "read_buffer") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            int64_t requested = -1;
            if (argCount >= 1 && (IS_INT(args[0]) || IS_FLOAT(args[0]))) {
                requested = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_FLOAT(args[0]);
            }
            *outResult = fileReadBytesValue(file, requested);
            return true;
        }

        if (strcmp(methodName, "readline_bytes") == 0 || strcmp(methodName, "readline_buffer") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            *outResult = fileReadLineBytesValue(file);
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
            if (argCount < 1) {
                runtimeError("write() requires 1 argument.");
                return false;
            }
            int64_t written = fileWriteRawValue(file, args[0]);
            if (written < 0) return false;
            *outResult = INT_VAL(written);
            return true;
        }

        if (strcmp(methodName, "write_bytes") == 0 || strcmp(methodName, "write_buffer") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            if (argCount < 1) {
                runtimeError("write_bytes() requires 1 argument.");
                return false;
            }
            int64_t written = fileWriteRawValue(file, args[0]);
            if (written < 0) return false;
            *outResult = INT_VAL(written);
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
