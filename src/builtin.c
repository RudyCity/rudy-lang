#include "rudy/builtin.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/vm.h"
#include <ctype.h>

// Builtin: print(*args)
static Value builtinPrint(int argCount, Value* args) {
    for (int i = 0; i < argCount; i++) {
        printValue(args[i]);
        if (i < argCount - 1) printf(" ");
    }
    printf("\n");
    return NONE_VAL;
}

// Builtin: input([prompt])
static Value builtinInput(int argCount, Value* args) {
    if (argCount > 0) {
        printValue(args[0]);
        fflush(stdout);
    }

    char buffer[4096];
    if (fgets(buffer, sizeof(buffer), stdin) == NULL) {
        return OBJ_VAL(copyString("", 0));
    }

    // Strip trailing newline
    size_t len = strlen(buffer);
    while (len > 0 && (buffer[len - 1] == '\r' || buffer[len - 1] == '\n')) {
        buffer[--len] = '\0';
    }

    return OBJ_VAL(copyString(buffer, (int)len));
}

// Builtin: len(obj)
static Value builtinLen(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("len() takes exactly 1 argument (%d given).", argCount);
        return NONE_VAL;
    }

    Value val = args[0];
    if (IS_STRING(val)) {
        return INT_VAL(AS_STRING(val)->length);
    } else if (IS_LIST(val)) {
        return INT_VAL(AS_LIST(val)->items.count);
    } else if (IS_DICT(val)) {
        return INT_VAL(AS_DICT(val)->count);
    }

    runtimeError("Object of type '%s' has no len().", IS_OBJ(val) ? "object" : "primitive");
    return NONE_VAL;
}

// Builtin: range(stop) or range(start, stop[, step])
static Value builtinRange(int argCount, Value* args) {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    if (argCount == 1) {
        if (!IS_INT(args[0])) {
            runtimeError("range() stop argument must be an integer.");
            return NONE_VAL;
        }
        stop = AS_INT(args[0]);
    } else if (argCount == 2) {
        if (!IS_INT(args[0]) || !IS_INT(args[1])) {
            runtimeError("range() arguments must be integers.");
            return NONE_VAL;
        }
        start = AS_INT(args[0]);
        stop = AS_INT(args[1]);
    } else if (argCount == 3) {
        if (!IS_INT(args[0]) || !IS_INT(args[1]) || !IS_INT(args[2])) {
            runtimeError("range() arguments must be integers.");
            return NONE_VAL;
        }
        start = AS_INT(args[0]);
        stop = AS_INT(args[1]);
        step = AS_INT(args[2]);
        if (step == 0) {
            runtimeError("range() arg 3 must not be zero.");
            return NONE_VAL;
        }
    } else {
        runtimeError("range() expected 1 to 3 arguments, got %d.", argCount);
        return NONE_VAL;
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

    if (step > 0) {
        for (int64_t i = start; i < stop; i += step) {
            listAppend(list, INT_VAL(i));
        }
    } else {
        for (int64_t i = start; i > stop; i += step) {
            listAppend(list, INT_VAL(i));
        }
    }

    pop();
    return OBJ_VAL(list);
}

// Builtin: type(obj)
static Value builtinType(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("type() takes exactly 1 argument (%d given).", argCount);
        return NONE_VAL;
    }

    Value val = args[0];
    const char* typeName = "unknown";

    switch (val.type) {
        case VAL_NONE:  typeName = "NoneType"; break;
        case VAL_BOOL:  typeName = "bool"; break;
        case VAL_INT:   typeName = "int"; break;
        case VAL_FLOAT: typeName = "float"; break;
        case VAL_OBJ: {
            switch (OBJ_TYPE(val)) {
                case OBJ_STRING:   typeName = "str"; break;
                case OBJ_LIST:     typeName = "list"; break;
                case OBJ_DICT:     typeName = "dict"; break;
                case OBJ_FUNCTION:
                case OBJ_CLOSURE:  typeName = "function"; break;
                case OBJ_NATIVE:   typeName = "builtin_function"; break;
                case OBJ_FILE:     typeName = "file"; break;
                default:           typeName = "object"; break;
            }
            break;
        }
    }

    return OBJ_VAL(copyString(typeName, (int)strlen(typeName)));
}

// Builtin: str(val)
static Value builtinStr(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("str() takes exactly 1 argument.");
        return NONE_VAL;
    }

    char* str = valueToStringAlloc(args[0]);
    ObjString* objStr = copyString(str, (int)strlen(str));
    free(str);
    return OBJ_VAL(objStr);
}

// Builtin: int(val)
static Value builtinInt(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("int() takes exactly 1 argument.");
        return NONE_VAL;
    }

    Value val = args[0];
    if (IS_INT(val)) return val;
    if (IS_FLOAT(val)) return INT_VAL((int64_t)AS_FLOAT(val));
    if (IS_BOOL(val)) return INT_VAL(AS_BOOL(val) ? 1 : 0);
    if (IS_STRING(val)) {
        int64_t num = _strtoi64(AS_CSTRING(val), NULL, 0);
        return INT_VAL(num);
    }

    runtimeError("Cannot convert object to int.");
    return NONE_VAL;
}

// Builtin: float(val)
static Value builtinFloat(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("float() takes exactly 1 argument.");
        return NONE_VAL;
    }

    Value val = args[0];
    if (IS_FLOAT(val)) return val;
    if (IS_INT(val)) return FLOAT_VAL((double)AS_INT(val));
    if (IS_BOOL(val)) return FLOAT_VAL(AS_BOOL(val) ? 1.0 : 0.0);
    if (IS_STRING(val)) {
        double num = strtod(AS_CSTRING(val), NULL);
        return FLOAT_VAL(num);
    }

    runtimeError("Cannot convert object to float.");
    return NONE_VAL;
}

// Builtin: bool(val)
static Value builtinBool(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("bool() takes exactly 1 argument.");
        return NONE_VAL;
    }
    return BOOL_VAL(isTruthy(args[0]));
}

// Builtin: abs(val)
static Value builtinAbs(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("abs() takes exactly 1 argument.");
        return NONE_VAL;
    }
    if (IS_INT(args[0])) {
        int64_t n = AS_INT(args[0]);
        return INT_VAL(n < 0 ? -n : n);
    }
    if (IS_FLOAT(args[0])) {
        double n = AS_FLOAT(args[0]);
        return FLOAT_VAL(fabs(n));
    }
    runtimeError("abs() argument must be a number.");
    return NONE_VAL;
}

// Builtin: min(...)
static Value builtinMin(int argCount, Value* args) {
    if (argCount == 0) {
        runtimeError("min() requires at least 1 argument.");
        return NONE_VAL;
    }

    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        if (list->items.count == 0) {
            runtimeError("min() arg is an empty sequence.");
            return NONE_VAL;
        }
        Value minVal = list->items.values[0];
        for (int i = 1; i < list->items.count; i++) {
            if (AS_NUMBER(list->items.values[i]) < AS_NUMBER(minVal)) {
                minVal = list->items.values[i];
            }
        }
        return minVal;
    }

    Value minVal = args[0];
    for (int i = 1; i < argCount; i++) {
        if (AS_NUMBER(args[i]) < AS_NUMBER(minVal)) {
            minVal = args[i];
        }
    }
    return minVal;
}

// Builtin: max(...)
static Value builtinMax(int argCount, Value* args) {
    if (argCount == 0) {
        runtimeError("max() requires at least 1 argument.");
        return NONE_VAL;
    }

    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        if (list->items.count == 0) {
            runtimeError("max() arg is an empty sequence.");
            return NONE_VAL;
        }
        Value maxVal = list->items.values[0];
        for (int i = 1; i < list->items.count; i++) {
            if (AS_NUMBER(list->items.values[i]) > AS_NUMBER(maxVal)) {
                maxVal = list->items.values[i];
            }
        }
        return maxVal;
    }

    Value maxVal = args[0];
    for (int i = 1; i < argCount; i++) {
        if (AS_NUMBER(args[i]) > AS_NUMBER(maxVal)) {
            maxVal = args[i];
        }
    }
    return maxVal;
}

// Builtin: sum(list)
static Value builtinSum(int argCount, Value* args) {
    if (argCount != 1 || !IS_LIST(args[0])) {
        runtimeError("sum() takes exactly 1 list argument.");
        return NONE_VAL;
    }

    ObjList* list = AS_LIST(args[0]);
    bool isFloat = false;
    double sumFloat = 0.0;
    int64_t sumInt = 0;

    for (int i = 0; i < list->items.count; i++) {
        Value val = list->items.values[i];
        if (IS_FLOAT(val)) {
            if (!isFloat) {
                sumFloat = (double)sumInt;
                isFloat = true;
            }
            sumFloat += AS_FLOAT(val);
        } else if (IS_INT(val)) {
            if (isFloat) {
                sumFloat += (double)AS_INT(val);
            } else {
                sumInt += AS_INT(val);
            }
        }
    }

    return isFloat ? FLOAT_VAL(sumFloat) : INT_VAL(sumInt);
}

// Builtin: round(num[, digits])
static Value builtinRound(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) {
        runtimeError("round() takes 1 or 2 arguments.");
        return NONE_VAL;
    }

    double val = AS_NUMBER(args[0]);
    int digits = 0;
    if (argCount == 2 && IS_INT(args[1])) {
        digits = (int)AS_INT(args[1]);
    }

    if (digits == 0) {
        return INT_VAL((int64_t)round(val));
    }

    double factor = pow(10.0, digits);
    return FLOAT_VAL(round(val * factor) / factor);
}

// Builtin: clock() / time()
static Value builtinClock(int argCount, Value* args) {
    (void)argCount; (void)args;
    return FLOAT_VAL((double)clock() / CLOCKS_PER_SEC);
}

static Value builtinTime(int argCount, Value* args) {
    (void)argCount; (void)args;
    return FLOAT_VAL((double)time(NULL));
}

// Builtin: open(path, mode)
static Value builtinOpen(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) {
        runtimeError("open() takes 1 or 2 arguments.");
        return NONE_VAL;
    }

    if (!IS_STRING(args[0])) {
        runtimeError("open() path must be a string.");
        return NONE_VAL;
    }

    const char* path = AS_CSTRING(args[0]);
    const char* mode = "r";
    if (argCount == 2) {
        if (!IS_STRING(args[1])) {
            runtimeError("open() mode must be a string.");
            return NONE_VAL;
        }
        mode = AS_CSTRING(args[1]);
    }

    FILE* file = fopen(path, mode);
    if (file == NULL) {
        runtimeError("Could not open file '%s' with mode '%s'.", path, mode);
        return NONE_VAL;
    }

    return OBJ_VAL(newFile(file, path, mode));
}

// Builtin: readFile(path)
static Value builtinReadFile(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("readFile() takes 1 string argument.");
        return NONE_VAL;
    }

    const char* path = AS_CSTRING(args[0]);
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }

    fseek(file, 0L, SEEK_END);
    size_t fileSize = ftell(file);
    rewind(file);

    char* buffer = ALLOCATE(char, fileSize + 1);
    size_t bytesRead = fread(buffer, sizeof(char), fileSize, file);
    buffer[bytesRead] = '\0';
    fclose(file);

    return OBJ_VAL(takeString(buffer, (int)bytesRead));
}

// Builtin: writeFile(path, content)
static Value builtinWriteFile(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("writeFile() takes 2 string arguments (path, content).");
        return NONE_VAL;
    }

    const char* path = AS_CSTRING(args[0]);
    ObjString* content = AS_STRING(args[1]);

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        runtimeError("Could not open file '%s' for writing.", path);
        return NONE_VAL;
    }

    fwrite(content->chars, sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

// Builtin: exit([code])
static Value builtinExit(int argCount, Value* args) {
    int code = 0;
    if (argCount >= 1 && IS_INT(args[0])) {
        code = (int)AS_INT(args[0]);
    }
    exit(code);
    return NONE_VAL;
}

void registerBuiltins(void) {
    defineNative("print", builtinPrint, -1);
    defineNative("input", builtinInput, -1);
    defineNative("len", builtinLen, 1);
    defineNative("range", builtinRange, -1);
    defineNative("type", builtinType, 1);
    defineNative("str", builtinStr, 1);
    defineNative("int", builtinInt, 1);
    defineNative("float", builtinFloat, 1);
    defineNative("bool", builtinBool, 1);
    defineNative("abs", builtinAbs, 1);
    defineNative("min", builtinMin, -1);
    defineNative("max", builtinMax, -1);
    defineNative("sum", builtinSum, 1);
    defineNative("round", builtinRound, -1);
    defineNative("clock", builtinClock, 0);
    defineNative("time", builtinTime, 0);
    defineNative("open", builtinOpen, -1);
    defineNative("readFile", builtinReadFile, 1);
    defineNative("writeFile", builtinWriteFile, 2);
    defineNative("exit", builtinExit, -1);
}

// Object Method Dispatch
bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult) {
    const char* methodName = name->chars;

    // 1. String Methods
    if (IS_STRING(receiver)) {
        ObjString* str = AS_STRING(receiver);

        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
            *outResult = INT_VAL(str->length);
            return true;
        }

        if (strcmp(methodName, "upper") == 0) {
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) buffer[i] = (char)toupper((unsigned char)str->chars[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "lower") == 0) {
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) buffer[i] = (char)tolower((unsigned char)str->chars[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "strip") == 0) {
            int start = 0;
            while (start < str->length && isspace((unsigned char)str->chars[start])) start++;
            int end = str->length - 1;
            while (end >= start && isspace((unsigned char)str->chars[end])) end--;
            int newLen = end - start + 1;
            *outResult = OBJ_VAL(copyString(str->chars + start, newLen > 0 ? newLen : 0));
            return true;
        }

        if (strcmp(methodName, "split") == 0) {
            const char* delim = " ";
            int delimLen = 1;
            if (argCount >= 1 && IS_STRING(args[0])) {
                delim = AS_CSTRING(args[0]);
                delimLen = AS_STRING(args[0])->length;
            }

            ObjList* list = newList();
            push(OBJ_VAL(list));

            if (delimLen == 0) {
                // Split each char
                for (int i = 0; i < str->length; i++) {
                    listAppend(list, OBJ_VAL(copyString(&str->chars[i], 1)));
                }
            } else {
                const char* cur = str->chars;
                const char* end = str->chars + str->length;
                while (cur < end) {
                    const char* found = strstr(cur, delim);
                    if (found == NULL || found >= end) {
                        listAppend(list, OBJ_VAL(copyString(cur, (int)(end - cur))));
                        break;
                    }
                    listAppend(list, OBJ_VAL(copyString(cur, (int)(found - cur))));
                    cur = found + delimLen;
                }
            }

            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "find") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("find() requires 1 string argument.");
                return false;
            }
            const char* sub = AS_CSTRING(args[0]);
            const char* found = strstr(str->chars, sub);
            *outResult = INT_VAL(found ? (int64_t)(found - str->chars) : -1);
            return true;
        }

        if (strcmp(methodName, "startswith") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("startswith() requires 1 string argument.");
                return false;
            }
            ObjString* prefix = AS_STRING(args[0]);
            if (prefix->length > str->length) {
                *outResult = BOOL_VAL(false);
            } else {
                *outResult = BOOL_VAL(memcmp(str->chars, prefix->chars, prefix->length) == 0);
            }
            return true;
        }

        if (strcmp(methodName, "endswith") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("endswith() requires 1 string argument.");
                return false;
            }
            ObjString* suffix = AS_STRING(args[0]);
            if (suffix->length > str->length) {
                *outResult = BOOL_VAL(false);
            } else {
                *outResult = BOOL_VAL(memcmp(str->chars + str->length - suffix->length, suffix->chars, suffix->length) == 0);
            }
            return true;
        }
    }

    // 2. List Methods
    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);

        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "count") == 0) {
            *outResult = INT_VAL(list->items.count);
            return true;
        }

        if (strcmp(methodName, "append") == 0) {
            if (argCount < 1) {
                runtimeError("append() takes 1 argument.");
                return false;
            }
            listAppend(list, args[0]);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "pop") == 0) {
            int idx = list->items.count - 1;
            if (argCount >= 1 && IS_INT(args[0])) {
                idx = (int)AS_INT(args[0]);
                if (idx < 0) idx += list->items.count;
            }
            Value popped;
            if (!listRemove(list, idx, &popped)) {
                runtimeError("pop index out of range.");
                return false;
            }
            *outResult = popped;
            return true;
        }

        if (strcmp(methodName, "insert") == 0) {
            if (argCount < 2 || !IS_INT(args[0])) {
                runtimeError("insert() requires (index, item).");
                return false;
            }
            int idx = (int)AS_INT(args[0]);
            listInsert(list, idx, args[1]);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "clear") == 0) {
            list->items.count = 0;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "reverse") == 0) {
            for (int i = 0; i < list->items.count / 2; i++) {
                Value temp = list->items.values[i];
                list->items.values[i] = list->items.values[list->items.count - 1 - i];
                list->items.values[list->items.count - 1 - i] = temp;
            }
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "join") == 0) {
            const char* delim = "";
            int delimLen = 0;
            if (argCount >= 1 && IS_STRING(args[0])) {
                delim = AS_CSTRING(args[0]);
                delimLen = AS_STRING(args[0])->length;
            }

            size_t cap = 64;
            char* buffer = ALLOCATE(char, cap);
            size_t len = 0;
            buffer[0] = '\0';

            for (int i = 0; i < list->items.count; i++) {
                char* elemStr = valueToStringAlloc(list->items.values[i]);
                size_t elemLen = strlen(elemStr);
                size_t needed = len + elemLen + delimLen + 1;
                if (needed > cap) {
                    cap = needed * 2;
                    buffer = (char*)realloc(buffer, cap);
                }
                memcpy(buffer + len, elemStr, elemLen);
                len += elemLen;
                if (i < list->items.count - 1 && delimLen > 0) {
                    memcpy(buffer + len, delim, delimLen);
                    len += delimLen;
                }
                buffer[len] = '\0';
                free(elemStr);
            }

            *outResult = OBJ_VAL(takeString(buffer, (int)len));
            return true;
        }
    }

    // 3. Dict Methods
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);

        if (strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(dict->count);
            return true;
        }

        if (strcmp(methodName, "keys") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].key);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "values") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].value);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "get") == 0) {
            if (argCount < 1) {
                runtimeError("get() takes at least 1 argument.");
                return false;
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }

        if (strcmp(methodName, "has") == 0 || strcmp(methodName, "contains") == 0) {
            if (argCount < 1) {
                runtimeError("has() requires 1 key argument.");
                return false;
            }
            Value val;
            *outResult = BOOL_VAL(dictGet(dict, args[0], &val));
            return true;
        }

        if (strcmp(methodName, "remove") == 0 || strcmp(methodName, "pop") == 0) {
            if (argCount < 1) {
                runtimeError("pop() requires 1 key argument.");
                return false;
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                dictDelete(dict, args[0]);
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }
    }

    // 4. File Methods
    if (IS_FILE(receiver)) {
        ObjFile* file = AS_FILE(receiver);

        if (strcmp(methodName, "read") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            fseek(file->handle, 0L, SEEK_END);
            size_t size = ftell(file->handle);
            rewind(file->handle);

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
    }

    runtimeError("Object has no method or attribute '%s'.", methodName);
    return false;
}
