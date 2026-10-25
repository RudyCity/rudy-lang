#include "rudy/stdlib/builtin_internal.h"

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

        if (strcmp(methodName, "encode") == 0) {
            const char* codec = "utf-8";
            if (argCount >= 1) {
                if (!IS_STRING(args[0])) {
                    runtimeError("str.encode() codec must be a string.");
                    return false;
                }
                codec = AS_CSTRING(args[0]);
            }
            if (strcmp(codec, "utf-8") != 0 && strcmp(codec, "utf8") != 0) {
                runtimeError("str.encode() unsupported codec '%s' (only 'utf-8').", codec);
                return false;
            }
            *outResult = OBJ_VAL(allocateBytes((const uint8_t*)str->chars, str->length));
            return true;
        }
        /* KI-24 note: str.decode() stays a compatibility no-op returning the
           receiver (pre-existing behavior); real decoding lives on bytes. */
        if (strcmp(methodName, "decode") == 0) {
            *outResult = receiver;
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
                int count = 1;
                while (cur < end) {
                    const char* f = (const char*)memchr(cur, ch, (size_t)(end - cur));
                    if (!f) break;
                    count++;
                    cur = f + 1;
                }
                list->items.values = ALLOCATE(Value, count);
                list->items.capacity = count;
                cur = str->chars;
                while (cur < end) {
                    const char* found = (const char*)memchr(cur, ch, (size_t)(end - cur));
                    if (found == NULL) {
                        list->items.values[list->items.count++] = OBJ_VAL(copyDynamicString(cur, (int)(end - cur)));
                        break;
                    }
                    list->items.values[list->items.count++] = OBJ_VAL(copyDynamicString(cur, (int)(found - cur)));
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

        if (strcmp(methodName, "replace") == 0) {
            if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
                runtimeError("replace(old, new) requires 2 string arguments.");
                return false;
            }
            const char* oldSub = AS_CSTRING(args[0]);
            int oldLen = AS_STRING(args[0])->length;
            const char* newSub = AS_CSTRING(args[1]);
            int newLen = AS_STRING(args[1])->length;
            int maxCount = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : -1;

            if (oldLen == 0) {
                *outResult = receiver;
                return true;
            }

            int matches = 0;
            const char* p = str->chars;
            const char* end = str->chars + str->length;
            while (p <= end - oldLen && (maxCount < 0 || matches < maxCount)) {
                const char* found = strstr(p, oldSub);
                if (found == NULL || found > end - oldLen) break;
                matches++;
                p = found + oldLen;
            }

            if (matches == 0) {
                *outResult = receiver;
                return true;
            }

            int newTotalLen = str->length + matches * (newLen - oldLen);
            char* buffer = ALLOCATE(char, newTotalLen + 1);
            int bufOffset = 0;
            p = str->chars;
            int replaced = 0;
            while (p <= end - oldLen && (maxCount < 0 || replaced < maxCount)) {
                const char* found = strstr(p, oldSub);
                if (found == NULL || found > end - oldLen) break;
                int prefixLen = (int)(found - p);
                if (prefixLen > 0) {
                    memcpy(buffer + bufOffset, p, prefixLen);
                    bufOffset += prefixLen;
                }
                if (newLen > 0) {
                    memcpy(buffer + bufOffset, newSub, newLen);
                    bufOffset += newLen;
                }
                p = found + oldLen;
                replaced++;
            }
            int remaining = (int)(end - p);
            if (remaining > 0) {
                memcpy(buffer + bufOffset, p, remaining);
                bufOffset += remaining;
            }
            buffer[bufOffset] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, bufOffset));
            return true;
        }

        if (strcmp(methodName, "count") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                *outResult = INT_VAL(str->length);
                return true;
            }
            const char* sub = AS_CSTRING(args[0]);
            int subLen = AS_STRING(args[0])->length;
            if (subLen == 0) {
                *outResult = INT_VAL(str->length + 1);
                return true;
            }
            int cnt = 0;
            const char* p = str->chars;
            while ((p = strstr(p, sub)) != NULL) {
                cnt++;
                p += subLen;
            }
            *outResult = INT_VAL(cnt);
            return true;
        }

        if (strcmp(methodName, "isdigit") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isdigit((unsigned char)str->chars[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isalpha") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isalpha((unsigned char)str->chars[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isalnum") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isalnum((unsigned char)str->chars[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isspace") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isspace((unsigned char)str->chars[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "zfill") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            if (width <= str->length) { *outResult = receiver; return true; }
            int pad = width - str->length;
            char* buffer = ALLOCATE(char, width + 1);
            memset(buffer, '0', pad);
            memcpy(buffer + pad, str->chars, str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "ljust") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? AS_STRING(args[1])->chars[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, width + 1);
            memcpy(buffer, str->chars, str->length);
            memset(buffer + str->length, fill, width - str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "rjust") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? AS_STRING(args[1])->chars[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            int pad = width - str->length;
            char* buffer = ALLOCATE(char, width + 1);
            memset(buffer, fill, pad);
            memcpy(buffer + pad, str->chars, str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "capitalize") == 0) {
            if (str->length == 0) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, str->length + 1);
            buffer[0] = (char)toupper((unsigned char)str->chars[0]);
            for (int i = 1; i < str->length; i++) buffer[i] = (char)tolower((unsigned char)str->chars[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "center") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? AS_STRING(args[1])->chars[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            int padTotal = width - str->length;
            int padLeft = padTotal / 2;
            int padRight = padTotal - padLeft;
            char* buffer = ALLOCATE(char, width + 1);
            memset(buffer, fill, padLeft);
            memcpy(buffer + padLeft, str->chars, str->length);
            memset(buffer + padLeft + str->length, fill, padRight);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "swapcase") == 0) {
            if (str->length == 0) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) {
                char c = str->chars[i];
                if (isupper((unsigned char)c)) buffer[i] = (char)tolower((unsigned char)c);
                else if (islower((unsigned char)c)) buffer[i] = (char)toupper((unsigned char)c);
                else buffer[i] = c;
            }
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "removeprefix") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                ObjString* pre = AS_STRING(args[0]);
                if (pre->length > 0 && str->length >= pre->length && strncmp(str->chars, pre->chars, pre->length) == 0) {
                    *outResult = OBJ_VAL(copyString(str->chars + pre->length, str->length - pre->length));
                    return true;
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "removesuffix") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                ObjString* suf = AS_STRING(args[0]);
                if (suf->length > 0 && str->length >= suf->length && strncmp(str->chars + str->length - suf->length, suf->chars, suf->length) == 0) {
                    *outResult = OBJ_VAL(copyString(str->chars, str->length - suf->length));
                    return true;
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "partition") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("partition() requires a separator string.");
                return false;
            }
            ObjString* sep = AS_STRING(args[0]);
            ObjList* res = newList();
            push(OBJ_VAL(res));
            const char* found = (sep->length > 0) ? strstr(str->chars, sep->chars) : NULL;
            if (found != NULL) {
                int prefixLen = (int)(found - str->chars);
                listAppend(res, OBJ_VAL(copyString(str->chars, prefixLen)));
                listAppend(res, args[0]);
                int suffixOffset = prefixLen + sep->length;
                listAppend(res, OBJ_VAL(copyString(str->chars + suffixOffset, str->length - suffixOffset)));
            } else {
                listAppend(res, receiver);
                listAppend(res, OBJ_VAL(copyString("", 0)));
                listAppend(res, OBJ_VAL(copyString("", 0)));
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "format") == 0) {
            int cap = str->length * 2 + 64;
            char* out = ALLOCATE(char, cap);
            int outLen = 0;
            int argIdx = 0;
            int i = 0;

            while (i < str->length) {
                if (str->chars[i] == '{') {
                    if (i + 1 < str->length && str->chars[i + 1] == '{') {
                        if (outLen + 1 >= cap) {
                            out = GROW_ARRAY(char, out, cap, cap * 2);
                            cap *= 2;
                        }
                        out[outLen++] = '{';
                        i += 2;
                        continue;
                    }
                    i++;
                    int targetArg = -1;
                    char keyBuf[64];
                    bool isNamed = false;
                    if (i < str->length && isdigit((unsigned char)str->chars[i])) {
                        targetArg = 0;
                        while (i < str->length && isdigit((unsigned char)str->chars[i])) {
                            targetArg = targetArg * 10 + (str->chars[i] - '0');
                            i++;
                        }
                    } else if (i < str->length && str->chars[i] == '}') {
                        targetArg = argIdx++;
                    } else {
                        int klen = 0;
                        while (i < str->length && str->chars[i] != '}' && klen < 63) {
                            keyBuf[klen++] = str->chars[i++];
                        }
                        keyBuf[klen] = '\0';
                        isNamed = true;
                    }

                    while (i < str->length && str->chars[i] != '}') i++;
                    if (i < str->length && str->chars[i] == '}') i++;

                    Value v = NONE_VAL;
                    if (isNamed) {
                        for (int a = 0; a < argCount; a++) {
                            if (IS_DICT(args[a])) {
                                if (dictGetByCString(AS_DICT(args[a]), keyBuf, &v)) {
                                    break;
                                }
                            }
                        }
                    } else if (targetArg >= 0 && targetArg < argCount) {
                        v = args[targetArg];
                    }

                    const char* sPtr = "";
                    int sLen = 0;
                    char* dynStr = NULL;
                    if (IS_STRING(v)) {
                        ObjString* os = AS_STRING(v);
                        sPtr = os->chars;
                        sLen = os->length;
                    } else {
                        dynStr = valueToStringAlloc(v);
                        if (dynStr) {
                            sPtr = dynStr;
                            sLen = (int)strlen(dynStr);
                        }
                    }

                    while (outLen + sLen + 1 >= cap) {
                        out = GROW_ARRAY(char, out, cap, cap * 2);
                        cap *= 2;
                    }
                    memcpy(out + outLen, sPtr, (size_t)sLen);
                    outLen += sLen;
                    if (dynStr) free(dynStr);
                } else if (str->chars[i] == '}' && i + 1 < str->length && str->chars[i + 1] == '}') {
                    if (outLen + 1 >= cap) {
                        out = GROW_ARRAY(char, out, cap, cap * 2);
                        cap *= 2;
                    }
                    out[outLen++] = '}';
                    i += 2;
                } else {
                    if (outLen + 1 >= cap) {
                        out = GROW_ARRAY(char, out, cap, cap * 2);
                        cap *= 2;
                    }
                    out[outLen++] = str->chars[i++];
                }
            }
            out[outLen] = '\0';
            *outResult = OBJ_VAL(takeString(out, outLen));
            return true;
        }
    }

    return false;
}
