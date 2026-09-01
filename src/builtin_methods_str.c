#include "rudy/builtin_internal.h"

bool callStringMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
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
                for (int i = 0; i < str->length; i++) {
                    listAppend(list, OBJ_VAL(copyDynamicString(&str->chars[i], 1)));
                }
            } else if (delimLen == 1) {
                char ch = delim[0];
                const char* cur = str->chars;
                const char* end = str->chars + str->length;
                while (cur < end) {
                    const char* found = (const char*)memchr(cur, ch, (size_t)(end - cur));
                    if (found == NULL) {
                        listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(end - cur))));
                        break;
                    }
                    listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(found - cur))));
                    cur = found + 1;
                }
            } else {
                const char* cur = str->chars;
                const char* end = str->chars + str->length;
                while (cur < end) {
                    const char* found = strstr(cur, delim);
                    if (found == NULL || found >= end) {
                        listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(end - cur))));
                        break;
                    }
                    listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(found - cur))));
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

        if (strcmp(methodName, "join") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("join() requires 1 list argument.");
                return false;
            }
            ObjList* list = AS_LIST(args[0]);
            const char* delim = str->chars;
            int delimLen = str->length;

            if (list->items.count == 0) {
                *outResult = OBJ_VAL(copyString("", 0));
                return true;
            }

            size_t totalLen = (size_t)delimLen * (size_t)(list->items.count - 1);
            for (int i = 0; i < list->items.count; i++) {
                Value val = list->items.values[i];
                if (IS_STRING(val)) {
                    totalLen += (size_t)AS_STRING(val)->length;
                } else {
                    char* valStr = valueToStringAlloc(val);
                    if (valStr) {
                        totalLen += strlen(valStr);
                        free(valStr);
                    }
                }
            }

            char* buffer = ALLOCATE(char, totalLen + 1);
            size_t offset = 0;
            for (int i = 0; i < list->items.count; i++) {
                Value val = list->items.values[i];
                if (IS_STRING(val)) {
                    ObjString* s = AS_STRING(val);
                    if (s->length > 0) {
                        memcpy(buffer + offset, s->chars, (size_t)s->length);
                        offset += (size_t)s->length;
                    }
                } else {
                    char* valStr = valueToStringAlloc(val);
                    if (valStr) {
                        size_t sLen = strlen(valStr);
                        memcpy(buffer + offset, valStr, sLen);
                        offset += sLen;
                        free(valStr);
                    }
                }
                if (i < list->items.count - 1 && delimLen > 0) {
                    memcpy(buffer + offset, delim, (size_t)delimLen);
                    offset += (size_t)delimLen;
                }
            }
            buffer[offset] = '\0';
            *outResult = OBJ_VAL(takeDynamicString(buffer, (int)offset));
            return true;
        }
    }


    return false;
}
