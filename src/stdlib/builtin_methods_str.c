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

typedef enum {
    ENC_ERROR_STRICT,
    ENC_ERROR_IGNORE,
    ENC_ERROR_REPLACE
} EncodeErrorMode;

static bool parseEncodeErrorMode(Value v, EncodeErrorMode* mode) {
    *mode = ENC_ERROR_STRICT;
    if (IS_NONE(v)) return true;
    if (!IS_STRING(v)) {
        runtimeError("str.encode() errors must be a string.");
        return false;
    }
    const char* name = AS_CSTRING(v);
    if (strcmp(name, "strict") == 0) *mode = ENC_ERROR_STRICT;
    else if (strcmp(name, "ignore") == 0) *mode = ENC_ERROR_IGNORE;
    else if (strcmp(name, "replace") == 0) *mode = ENC_ERROR_REPLACE;
    else {
        runtimeError("str.encode(): unknown error handler '%s' (strict, ignore, replace).", name);
        return false;
    }
    return true;
}

/* Decode the UTF-8 codepoint starting at s[*pos] and advance *pos by its byte
 * span. Used by the ascii/latin-1 encoders to work per codepoint. */
static uint32_t utf8CodepointStep(const char* s, int length, int* pos) {
    int span = rudyUtf8Span(s + *pos, length - *pos);
    if (span < 1) span = 1;
    unsigned char b0 = (unsigned char)s[*pos];
    uint32_t cp;
    if (span == 1) cp = b0;
    else if (span == 2) cp = (uint32_t)((b0 & 0x1F) << 6) | ((unsigned char)s[*pos + 1] & 0x3F);
    else if (span == 3) cp = ((uint32_t)(b0 & 0x0F) << 12) |
                             ((uint32_t)((unsigned char)s[*pos + 1] & 0x3F) << 6) |
                             ((unsigned char)s[*pos + 2] & 0x3F);
    else cp = ((uint32_t)(b0 & 0x07) << 18) |
              ((uint32_t)((unsigned char)s[*pos + 1] & 0x3F) << 12) |
              ((uint32_t)((unsigned char)s[*pos + 2] & 0x3F) << 6) |
              ((unsigned char)s[*pos + 3] & 0x3F);
    *pos += span;
    return cp;
}

bool callStringMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_STRING(receiver)) {
        ObjString* str = AS_STRING(receiver);

        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
            /* Codepoint count, matching len(s) and s[i] (Python 3 semantics).
               For the byte size use bytes_len()/len_bytes(). */
            *outResult = INT_VAL(rudyUtf8Count(objStringChars(str), str->length));
            return true;
        }

        /* Byte length of the stored UTF-8 buffer. `len(str)` counts codepoints
         * (Python semantics); this is the size binary file I/O sees. */
        if (strcmp(methodName, "bytes_len") == 0 || strcmp(methodName, "byte_length") == 0) {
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
            EncodeErrorMode mode = ENC_ERROR_STRICT;
            if (argCount >= 2 && !parseEncodeErrorMode(args[1], &mode)) return false;

            if (strcmp(codec, "utf-8") == 0 || strcmp(codec, "utf8") == 0) {
                /* Every Rudy string is stored as UTF-8, so this never fails. */
                *outResult = OBJ_VAL(allocateBytes((const uint8_t*)objStringChars(str), str->length));
                return true;
            }
            if (strcmp(codec, "ascii") == 0 || strcmp(codec, "us-ascii") == 0) {
                uint8_t* buffer = (uint8_t*)malloc(str->length > 0 ? (size_t)str->length : 1);
                if (buffer == NULL) {
                    runtimeError("Out of memory in str.encode().");
                    return false;
                }
                int used = 0;
                int pos = 0;
                while (pos < str->length) {
                    uint32_t cp = utf8CodepointStep(objStringChars(str), str->length, &pos);
                    if (cp < 0x80) {
                        buffer[used++] = (uint8_t)cp;
                    } else if (mode == ENC_ERROR_IGNORE) {
                        continue;
                    } else if (mode == ENC_ERROR_REPLACE) {
                        buffer[used++] = '?';
                    } else {
                        free(buffer);
                        runtimeError("UnicodeEncodeError: 'ascii' codec can't encode character U+%04X.", (unsigned)cp);
                        return false;
                    }
                }
                *outResult = OBJ_VAL(allocateBytes(buffer, used));
                free(buffer);
                return true;
            }
            if (strcmp(codec, "latin-1") == 0 || strcmp(codec, "latin1") == 0 ||
                strcmp(codec, "iso-8859-1") == 0 || strcmp(codec, "iso8859-1") == 0) {
                uint8_t* buffer = (uint8_t*)malloc(str->length > 0 ? (size_t)str->length : 1);
                if (buffer == NULL) {
                    runtimeError("Out of memory in str.encode().");
                    return false;
                }
                int used = 0;
                int pos = 0;
                while (pos < str->length) {
                    uint32_t cp = utf8CodepointStep(objStringChars(str), str->length, &pos);
                    if (cp <= 0xFF) {
                        buffer[used++] = (uint8_t)cp;
                    } else if (mode == ENC_ERROR_IGNORE) {
                        continue;
                    } else if (mode == ENC_ERROR_REPLACE) {
                        buffer[used++] = '?';
                    } else {
                        free(buffer);
                        runtimeError("UnicodeEncodeError: 'latin-1' codec can't encode character U+%04X.", (unsigned)cp);
                        return false;
                    }
                }
                *outResult = OBJ_VAL(allocateBytes(buffer, used));
                free(buffer);
                return true;
            }
            runtimeError("str.encode() unsupported codec '%s' (utf-8, ascii, latin-1).", codec);
            return false;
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
            const char* sub = AS_CSTRING(args[0]);
            const char* found = strstr(objStringChars(str), sub);
            *outResult = INT_VAL(found ? (int64_t)(found - objStringChars(str)) : -1);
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
            int charLen = (int)rudyUtf8Count(objStringChars(str), str->length);
            if (width <= charLen) { *outResult = receiver; return true; }
            int padTotal = width - charLen;
            /* CPython puts the odd extra on the left when both width and the
               padding amount are odd: "ab".center(5, "-") == "--ab-". */
            int padLeft = padTotal / 2 + ((padTotal & width) & 1);
            int padRight = padTotal - padLeft;
            char* buffer = ALLOCATE(char, str->length + padTotal + 1);
            memset(buffer, fill, padLeft);
            memcpy(buffer + padLeft, objStringChars(str), str->length);
            memset(buffer + padLeft + str->length, fill, padRight);
            buffer[str->length + padTotal] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length + padTotal));
            return true;
        }

        if (strcmp(methodName, "title") == 0) {
            char* buffer = ALLOCATE(char, str->length + 1);
            bool atWordStart = true;
            for (int i = 0; i < str->length; i++) {
                char c = objStringChars(str)[i];
                if (isalpha((unsigned char)c)) {
                    buffer[i] = atWordStart ? (char)toupper((unsigned char)c)
                                            : (char)tolower((unsigned char)c);
                    atWordStart = false;
                } else {
                    buffer[i] = c;
                    atWordStart = true;
                }
            }
            buffer[str->length] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, str->length));
            return true;
        }

        if (strcmp(methodName, "isascii") == 0) {
            for (int i = 0; i < str->length; i++) {
                if ((unsigned char)objStringChars(str)[i] >= 0x80) {
                    *outResult = BOOL_VAL(false);
                    return true;
                }
            }
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "splitlines") == 0) {
            ObjList* lines = newList();
            push(OBJ_VAL(lines));
            int start = 0;
            int i = 0;
            while (i < str->length) {
                char c = objStringChars(str)[i];
                if (c == '\n' || c == '\r' || c == '\v' || c == '\f' ||
                    c == '\x1c' || c == '\x1d' || c == '\x1e') {
                    listAppend(lines, OBJ_VAL(copyString(objStringChars(str) + start, i - start)));
                    if (c == '\r' && i + 1 < str->length && objStringChars(str)[i + 1] == '\n') i++;
                    i++;
                    start = i;
                } else {
                    i++;
                }
            }
            if (start < str->length) {
                listAppend(lines, OBJ_VAL(copyString(objStringChars(str) + start, str->length - start)));
            }
            pop();
            *outResult = OBJ_VAL(lines);
            return true;
        }

        if (strcmp(methodName, "expandtabs") == 0) {
            int tabsize = 8;
            if (argCount >= 1 && IS_INT(args[0])) tabsize = (int)AS_INT(args[0]);
            if (tabsize <= 0) tabsize = 1;
            size_t capacity = (size_t)str->length + 16;
            char* buffer = (char*)malloc(capacity);
            if (buffer == NULL) { runtimeError("Out of memory in expandtabs()."); return false; }
            size_t used = 0;
            int column = 0;
            for (int i = 0; i < str->length; i++) {
                char c = objStringChars(str)[i];
                if (c == '\t') {
                    int spaces = tabsize - (column % tabsize);
                    while ((size_t)used + (size_t)spaces + 1 > capacity) capacity *= 2;
                    char* grown = (char*)realloc(buffer, capacity);
                    if (grown == NULL) { free(buffer); runtimeError("Out of memory in expandtabs()."); return false; }
                    buffer = grown;
                    memset(buffer + used, ' ', (size_t)spaces);
                    used += (size_t)spaces;
                    column += spaces;
                } else {
                    if (used + 2 > capacity) {
                        capacity *= 2;
                        char* grown = (char*)realloc(buffer, capacity);
                        if (grown == NULL) { free(buffer); runtimeError("Out of memory in expandtabs()."); return false; }
                        buffer = grown;
                    }
                    buffer[used++] = c;
                    column++;
                }
            }
            buffer[used] = '\0';
            *outResult = OBJ_VAL(copyString(buffer, (int)used));
            free(buffer);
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

        if (strcmp(methodName, "partition") == 0 || strcmp(methodName, "rpartition") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("%s() requires a separator string.", methodName);
                return false;
            }
            ObjString* sep = AS_STRING(args[0]);
            const char* hay = objStringChars(str);
            int hit = -1;
            if (sep->length > 0 && str->length >= sep->length) {
                if (methodName[0] == 'r') {
                    for (int i = str->length - sep->length; i >= 0; i--) {
                        if (memcmp(hay + i, objStringChars(sep), (size_t)sep->length) == 0) { hit = i; break; }
                    }
                } else {
                    const char* found = strstr(hay, objStringChars(sep));
                    if (found != NULL) hit = (int)(found - hay);
                }
            }
            ObjTuple* res = newTuple(3);
            push(OBJ_VAL(res));
            if (hit >= 0) {
                res->items.values[0] = OBJ_VAL(copyString(hay, hit));
                res->items.values[1] = args[0];
                res->items.values[2] = OBJ_VAL(copyString(hay + hit + sep->length,
                                                          str->length - hit - sep->length));
            } else if (methodName[0] == 'r') {
                res->items.values[0] = OBJ_VAL(copyString("", 0));
                res->items.values[1] = OBJ_VAL(copyString("", 0));
                res->items.values[2] = receiver;
            } else {
                res->items.values[0] = receiver;
                res->items.values[1] = OBJ_VAL(copyString("", 0));
                res->items.values[2] = OBJ_VAL(copyString("", 0));
            }
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "format") == 0 || strcmp(methodName, "format_map") == 0) {
            if (strcmp(methodName, "format_map") == 0 &&
                (argCount != 1 || !IS_DICT(args[0]))) {
                runtimeError("format_map() requires a mapping argument.");
                return false;
            }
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
                    int nameStart = i;
                    while (i < str->length && objStringChars(str)[i] != '}' &&
                           objStringChars(str)[i] != ':' && objStringChars(str)[i] != '!') i++;
                    int nameLen = i - nameStart;
                    char conversion = 0;
                    if (i < str->length && objStringChars(str)[i] == '!') {
                        i++;
                        if (i < str->length) conversion = objStringChars(str)[i++];
                    }
                    char specBuf[160];
                    int specLen = 0;
                    if (i < str->length && objStringChars(str)[i] == ':') {
                        i++;
                        while (i < str->length && objStringChars(str)[i] != '}' && specLen < 159) {
                            specBuf[specLen++] = objStringChars(str)[i++];
                        }
                    }
                    specBuf[specLen] = '\0';
                    if (i < str->length && objStringChars(str)[i] == '}') i++;

                    bool isNamed = false;
                    int targetArg = -1;
                    if (nameLen == 0) {
                        targetArg = argIdx++;
                    } else {
                        bool allDigits = true;
                        targetArg = 0;
                        for (int k = 0; k < nameLen; k++) {
                            char c = objStringChars(str)[nameStart + k];
                            if (!isdigit((unsigned char)c)) { allDigits = false; break; }
                            targetArg = targetArg * 10 + (c - '0');
                        }
                        if (!allDigits) isNamed = true;
                    }

                    Value v = NONE_VAL;
                    if (isNamed) {
                        ObjString* keyStr = copyString(objStringChars(str) + nameStart, nameLen);
                        for (int a = 0; a < argCount; a++) {
                            if (IS_DICT(args[a]) && dictGet(AS_DICT(args[a]), OBJ_VAL(keyStr), &v)) {
                                break;
                            }
                        }
                    } else if (targetArg >= 0 && targetArg < argCount) {
                        v = args[targetArg];
                    }

                    Value textVal = v;
                    if (conversion == 'r' || conversion == 'a') {
                        Value reprFn;
                        if (tableGet(&vm.globals, copyString("repr", 4), &reprFn) && IS_NATIVE(reprFn)) {
                            Value one = v;
                            textVal = AS_NATIVE(reprFn)->function(1, &one);
                            if (vm.exceptionRaised) return false;
                        }
                        if (conversion == 'a' && IS_STRING(textVal)) {
                            char* escaped = asciiEscapeAlloc(AS_CSTRING(textVal));
                            if (escaped != NULL) {
                                textVal = OBJ_VAL(copyString(escaped, (int)strlen(escaped)));
                                free(escaped);
                            }
                        }
                    }
                    if (specLen > 0) {
                        textVal = formatValueWithSpec(textVal, specBuf);
                        if (vm.exceptionRaised) return false;
                    }

                    const char* sPtr = "";
                    int sLen = 0;
                    char* dynStr = NULL;
                    if (IS_STRING(textVal)) {
                        ObjString* os = AS_STRING(textVal);
                        sPtr = objStringChars(os);
                        sLen = os->length;
                    } else {
                        dynStr = valueToStringAlloc(textVal);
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
