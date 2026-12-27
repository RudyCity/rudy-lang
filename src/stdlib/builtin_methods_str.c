#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/utf8.h"
#include "rudy/core/unicode_casefold_data.h"
#include <stdlib.h>
#include <limits.h>

static const RudyCasefoldEntry* rudyCasefoldLookup(uint32_t cp) {
    int lo = 0, hi = RUDY_CASEFOLD_COUNT;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (rudyCasefoldEntries[mid].source < cp) lo = mid + 1;
        else hi = mid;
    }
    return lo < RUDY_CASEFOLD_COUNT && rudyCasefoldEntries[lo].source == cp
        ? &rudyCasefoldEntries[lo] : NULL;
}

static uint32_t rudyDecodeScalar(const unsigned char* data, int span) {
    if (span == 1) return data[0];
    if (span == 2) return ((uint32_t)(data[0] & 31) << 6) | (data[1] & 63);
    if (span == 3) return ((uint32_t)(data[0] & 15) << 12) |
                          ((uint32_t)(data[1] & 63) << 6) | (data[2] & 63);
    return ((uint32_t)(data[0] & 7) << 18) |
           ((uint32_t)(data[1] & 63) << 12) |
           ((uint32_t)(data[2] & 63) << 6) | (data[3] & 63);
}

static int rudyEncodeScalar(uint32_t cp, char* dest) {
    if (cp < 0x80u) { dest[0] = (char)cp; return 1; }
    if (cp < 0x800u) {
        dest[0] = (char)(0xc0u | (cp >> 6));
        dest[1] = (char)(0x80u | (cp & 63u));
        return 2;
    }
    if (cp < 0x10000u) {
        dest[0] = (char)(0xe0u | (cp >> 12));
        dest[1] = (char)(0x80u | ((cp >> 6) & 63u));
        dest[2] = (char)(0x80u | (cp & 63u));
        return 3;
    }
    dest[0] = (char)(0xf0u | (cp >> 18));
    dest[1] = (char)(0x80u | ((cp >> 12) & 63u));
    dest[2] = (char)(0x80u | ((cp >> 6) & 63u));
    dest[3] = (char)(0x80u | (cp & 63u));
    return 4;
}

static bool rudyStringCasefold(ObjString* s, Value* out) {
    const char* input = objStringChars(s);
    size_t cap = (size_t)s->length + 1;
    char* bytes = (char*)malloc(cap);
    if (!bytes) { runtimeError("Out of memory during Unicode casefold."); return false; }
    size_t used = 0;
    for (int offset = 0; offset < s->length;) {
        int span = rudyUtf8Span(input + offset, s->length - offset);
        uint32_t cp = rudyDecodeScalar((const unsigned char*)input + offset, span);
        offset += span;
        const RudyCasefoldEntry* e = rudyCasefoldLookup(cp);
        uint32_t single[1] = {cp};
        const uint32_t* mapped = e ? e->mapped : single;
        uint32_t n = e ? e->count : 1u;
        for (uint32_t j = 0; j < n; ++j) {
            char buf[4];
            int amount = rudyEncodeScalar(mapped[j], buf);
            if (used > (size_t)INT_MAX - (size_t)amount) {
                free(bytes);
                runtimeError("Unicode casefold result too large.");
                return false;
            }
            if (used + (size_t)amount + 1 > cap) {
                size_t wanted = used + (size_t)amount + 1;
                size_t next = cap + cap / 2 + 8;
                if (next < wanted) next = wanted;
                if (next > (size_t)INT_MAX + 1) next = (size_t)INT_MAX + 1;
                char* larger = (char*)realloc(bytes, next);
                if (!larger) {
                    free(bytes);
                    runtimeError("Out of memory during Unicode casefold.");
                    return false;
                }
                bytes = larger; cap = next;
            }
            memcpy(bytes + used, buf, (size_t)amount);
            used += (size_t)amount;
        }
    }
    bytes[used] = '\0';
    *out = OBJ_VAL(copyString(bytes, (int)used));
    free(bytes);
    return true;
}

bool callStringMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_STRING(receiver)) {
        ObjString* str = AS_STRING(receiver);

        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
            *outResult = INT_VAL(str->length);
            return true;
        }

        if (strcmp(methodName, "casefold") == 0) {
            if (argCount != 0) {
                runtimeError("str.casefold() takes no arguments.");
                return false;
            }
            return rudyStringCasefold(str, outResult);
        }

        if (strcmp(methodName, "upper") == 0) {
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) buffer[i] = (char)toupper((unsigned char)objStringChars(str)[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "lower") == 0) {
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) buffer[i] = (char)tolower((unsigned char)objStringChars(str)[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "strip") == 0) {
            int start = 0;
            while (start < str->length && isspace((unsigned char)objStringChars(str)[start])) start++;
            int end = str->length - 1;
            while (end >= start && isspace((unsigned char)objStringChars(str)[end])) end--;
            int newLen = end - start + 1;
            *outResult = OBJ_VAL(copyString(objStringChars(str) + start, newLen > 0 ? newLen : 0));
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
            *outResult = OBJ_VAL(allocateBytes((const uint8_t*)objStringChars(str), str->length));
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
                    listAppend(list, OBJ_VAL(copyDynamicString(&objStringChars(str)[i], 1)));
                }
            } else if (delimLen == 1) {
                char ch = delim[0];
                const char* cur = objStringChars(str);
                const char* end = objStringChars(str) + str->length;
                int count = 1;
                while (cur < end) {
                    const char* f = (const char*)memchr(cur, ch, (size_t)(end - cur));
                    if (!f) break;
                    count++;
                    cur = f + 1;
                }
                list->items.values = ALLOCATE(Value, count);
                list->items.capacity = count;
                cur = objStringChars(str);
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
                const char* cur = objStringChars(str);
                const char* end = objStringChars(str) + str->length;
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
            const char* text = objStringChars(str);
            ObjString* needle = AS_STRING(args[0]);
            const char* sub = objStringChars(needle);
            int64_t length = rudyUtf8Count(text, str->length);
            int64_t start = argCount >= 2 && IS_INT(args[1]) ? AS_INT(args[1]) : 0;
            int64_t end = argCount >= 3 && IS_INT(args[2]) ? AS_INT(args[2]) : length;
            if (start < 0) start += length;
            if (start < 0) start = 0;
            if (end < 0) end += length;
            if (end < 0) end = 0;
            if (end > length) end = length;
            *outResult = INT_VAL(-1);
            if (start > end) return true;
            if (needle->length == 0) {
                *outResult = INT_VAL(start);
                return true;
            }
            int from = rudyUtf8ByteOffset(text, str->length, start);
            int until = rudyUtf8ByteOffset(text, str->length, end);
            int64_t pos = start;
            for (int off = from; off < until && needle->length <= until - off;) {
                if (memcmp(text + off, sub, (size_t)needle->length) == 0) {
                    *outResult = INT_VAL(pos);
                    return true;
                }
                off += rudyUtf8Span(text + off, until - off);
                ++pos;
            }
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
                *outResult = BOOL_VAL(memcmp(objStringChars(str), objStringChars(prefix), prefix->length) == 0);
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
                *outResult = BOOL_VAL(memcmp(objStringChars(str) + str->length - suffix->length, objStringChars(suffix), suffix->length) == 0);
            }
            return true;
        }

        if (strcmp(methodName, "join") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("join() requires 1 list argument.");
                return false;
            }
            ObjList* list = AS_LIST(args[0]);
            const char* delim = objStringChars(str);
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
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        if (valStr) free(valStr);
                        return false;
                    }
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
                        memcpy(buffer + offset, objStringChars(s), (size_t)s->length);
                        offset += (size_t)s->length;
                    }
                } else {
                    char* valStr = valueToStringAlloc(val);
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        if (valStr) free(valStr);
                        FREE_ARRAY(char, buffer, totalLen + 1);
                        return false;
                    }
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
            const char* p = objStringChars(str);
            const char* end = objStringChars(str) + str->length;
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
            p = objStringChars(str);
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
            const char* p = objStringChars(str);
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
                if (!isdigit((unsigned char)objStringChars(str)[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isalpha") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isalpha((unsigned char)objStringChars(str)[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isalnum") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isalnum((unsigned char)objStringChars(str)[i])) { *outResult = BOOL_VAL(false); return true; }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "isspace") == 0) {
            if (str->length == 0) { *outResult = BOOL_VAL(false); return true; }
            for (int i = 0; i < str->length; i++) {
                if (!isspace((unsigned char)objStringChars(str)[i])) { *outResult = BOOL_VAL(false); return true; }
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
            memcpy(buffer + pad, objStringChars(str), str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "ljust") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? objStringChars(AS_STRING(args[1]))[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, width + 1);
            memcpy(buffer, objStringChars(str), str->length);
            memset(buffer + str->length, fill, width - str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "rjust") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? objStringChars(AS_STRING(args[1]))[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            int pad = width - str->length;
            char* buffer = ALLOCATE(char, width + 1);
            memset(buffer, fill, pad);
            memcpy(buffer + pad, objStringChars(str), str->length);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "capitalize") == 0) {
            if (str->length == 0) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, str->length + 1);
            buffer[0] = (char)toupper((unsigned char)objStringChars(str)[0]);
            for (int i = 1; i < str->length; i++) buffer[i] = (char)tolower((unsigned char)objStringChars(str)[i]);
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "center") == 0) {
            int width = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : str->length;
            char fill = (argCount >= 2 && IS_STRING(args[1]) && AS_STRING(args[1])->length > 0) ? objStringChars(AS_STRING(args[1]))[0] : ' ';
            if (width <= str->length) { *outResult = receiver; return true; }
            int padTotal = width - str->length;
            int padLeft = padTotal / 2;
            int padRight = padTotal - padLeft;
            char* buffer = ALLOCATE(char, width + 1);
            memset(buffer, fill, padLeft);
            memcpy(buffer + padLeft, objStringChars(str), str->length);
            memset(buffer + padLeft + str->length, fill, padRight);
            buffer[width] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, width));
            return true;
        }

        if (strcmp(methodName, "swapcase") == 0) {
            if (str->length == 0) { *outResult = receiver; return true; }
            char* buffer = ALLOCATE(char, str->length + 1);
            for (int i = 0; i < str->length; i++) {
                char c = objStringChars(str)[i];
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
                if (pre->length > 0 && str->length >= pre->length && strncmp(objStringChars(str), objStringChars(pre), pre->length) == 0) {
                    *outResult = OBJ_VAL(copyString(objStringChars(str) + pre->length, str->length - pre->length));
                    return true;
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "removesuffix") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                ObjString* suf = AS_STRING(args[0]);
                if (suf->length > 0 && str->length >= suf->length && strncmp(objStringChars(str) + str->length - suf->length, objStringChars(suf), suf->length) == 0) {
                    *outResult = OBJ_VAL(copyString(objStringChars(str), str->length - suf->length));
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
            const char* found = (sep->length > 0) ? strstr(objStringChars(str), objStringChars(sep)) : NULL;
            if (found != NULL) {
                int prefixLen = (int)(found - objStringChars(str));
                listAppend(res, OBJ_VAL(copyString(objStringChars(str), prefixLen)));
                listAppend(res, args[0]);
                int suffixOffset = prefixLen + sep->length;
                listAppend(res, OBJ_VAL(copyString(objStringChars(str) + suffixOffset, str->length - suffixOffset)));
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
                if (objStringChars(str)[i] == '{') {
                    if (i + 1 < str->length && objStringChars(str)[i + 1] == '{') {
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
                    if (i < str->length && isdigit((unsigned char)objStringChars(str)[i])) {
                        targetArg = 0;
                        while (i < str->length && isdigit((unsigned char)objStringChars(str)[i])) {
                            targetArg = targetArg * 10 + (objStringChars(str)[i] - '0');
                            i++;
                        }
                    } else if (i < str->length && objStringChars(str)[i] == '}') {
                        targetArg = argIdx++;
                    } else {
                        int klen = 0;
                        while (i < str->length && objStringChars(str)[i] != '}' && klen < 63) {
                            keyBuf[klen++] = objStringChars(str)[i++];
                        }
                        keyBuf[klen] = '\0';
                        isNamed = true;
                    }

                    while (i < str->length && objStringChars(str)[i] != '}') i++;
                    if (i < str->length && objStringChars(str)[i] == '}') i++;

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
                        sPtr = objStringChars(os);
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
                } else if (objStringChars(str)[i] == '}' && i + 1 < str->length && objStringChars(str)[i + 1] == '}') {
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
                    out[outLen++] = objStringChars(str)[i++];
                }
            }
            out[outLen] = '\0';
            *outResult = OBJ_VAL(takeString(out, outLen));
            return true;
        }
    }

    return false;
}
