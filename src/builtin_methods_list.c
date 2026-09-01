#include "rudy/builtin_internal.h"

bool callListMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);

        if (methodName[0] == 'a' && strcmp(methodName, "append") == 0) {
            if (argCount < 1) {
                runtimeError("append() takes 1 argument.");
                return false;
            }
            listAppend(list, args[0]);
            *outResult = NONE_VAL;
            return true;
        }

        if ((methodName[0] == 'l' && strcmp(methodName, "len") == 0) ||
            (methodName[0] == 'c' && strcmp(methodName, "count") == 0)) {
            *outResult = INT_VAL(list->items.count);
            return true;
        }

        if (strcmp(methodName, "slice_set") == 0 || strcmp(methodName, "set_slice") == 0) {
            if (argCount >= 3 && IS_INT(args[0]) && IS_INT(args[1]) && IS_LIST(args[2])) {
                int start = (int)AS_INT(args[0]);
                int end = (int)AS_INT(args[1]);
                ObjList* rep = AS_LIST(args[2]);
                if (start < 0) start = 0;
                if (end > list->items.count) end = list->items.count;
                for (int i = start, r = 0; i < end && r < rep->items.count; i++, r++) {
                    list->items.values[i] = rep->items.values[r];
                }
                *outResult = receiver;
                return true;
            }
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
            const char* delim = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "";
            int delimLen = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0])->length : 0;

            if (list->items.count == 0) {
                *outResult = OBJ_VAL(copyString("", 0));
                return true;
            }

            // Pre-calculate total length in a fast pass
            size_t totalLen = (size_t)delimLen * (size_t)(list->items.count - 1);
            bool allStrings = true;
            for (int i = 0; i < list->items.count; i++) {
                Value val = list->items.values[i];
                if (IS_STRING(val)) {
                    totalLen += (size_t)AS_STRING(val)->length;
                } else {
                    allStrings = false;
                    break;
                }
            }

            if (allStrings) {
                char* buffer = ALLOCATE(char, totalLen + 1);
                size_t offset = 0;
                for (int i = 0; i < list->items.count; i++) {
                    ObjString* str = AS_STRING(list->items.values[i]);
                    if (str->length > 0) {
                        memcpy(buffer + offset, str->chars, (size_t)str->length);
                        offset += (size_t)str->length;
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

            // Fallback for non-string or mixed elements
            size_t cap = 256;
            char* buffer = ALLOCATE(char, cap);
            size_t len = 0;
            buffer[0] = '\0';

            for (int i = 0; i < list->items.count; i++) {
                Value val = list->items.values[i];
                const char* elemChars;
                size_t elemLen;
                char* elemAlloc = NULL;

                if (IS_STRING(val)) {
                    ObjString* s = AS_STRING(val);
                    elemChars = s->chars;
                    elemLen = (size_t)s->length;
                } else {
                    elemAlloc = valueToStringAlloc(val);
                    elemChars = elemAlloc;
                    elemLen = strlen(elemAlloc);
                }

                size_t needed = len + elemLen + delimLen + 1;
                if (needed > cap) {
                    size_t newCap = needed * 2;
                    buffer = (char*)realloc(buffer, newCap);
                    cap = newCap;
                }
                memcpy(buffer + len, elemChars, elemLen);
                len += elemLen;
                if (i < list->items.count - 1 && delimLen > 0) {
                    memcpy(buffer + len, delim, delimLen);
                    len += delimLen;
                }
                buffer[len] = '\0';
                if (elemAlloc != NULL) free(elemAlloc);
            }

            *outResult = OBJ_VAL(takeString(buffer, (int)len));
            return true;
        }
    }


    return false;
}
