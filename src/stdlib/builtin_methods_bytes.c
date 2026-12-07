#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/utf8.h"
#include "rudy/core/bigint.h"

/* bytes / bytearray standard-library methods (Python 3 parity subset).
 *
 * The runtime gives bytes and bytearray a separate object type from str so
 * binary data never passes through the codepoint layer. These methods are the
 * byte-oriented counterparts of the str methods: every search, split and trim
 * works on raw bytes, offsets are byte offsets, and a bytearray receiver
 * produces bytearray results where CPython does (slices, strip, replace, join)
 * while bytes receivers produce immutable bytes. */

typedef struct {
    const uint8_t* data;
    int len;
} BytesSpan;

static bool bytesSpanOf(Value v, BytesSpan* out) {
    if (IS_BYTES(v)) {
        ObjBytes* b = AS_BYTES(v);
        out->data = b->bytes;
        out->len = b->length;
        return true;
    }
    if (IS_BYTEARRAY(v)) {
        ObjByteArray* b = AS_BYTEARRAY(v);
        out->data = b->bytes;
        out->len = b->count;
        return true;
    }
    return false;
}

/* Accept bytes, bytearray or a string (its raw UTF-8 bytes) for arguments such
 * as separators and prefixes. */
static bool bytesSpanArg(Value v, BytesSpan* out) {
    if (bytesSpanOf(v, out)) return true;
    if (IS_STRING(v)) {
        ObjString* s = AS_STRING(v);
        out->data = (const uint8_t*)objStringChars(s);
        out->len = s->length;
        return true;
    }
    return false;
}

/* Build a result of the same flavour as the receiver. */
static Value bytesResultOf(Value receiver, const uint8_t* data, int len) {
    if (IS_BYTEARRAY(receiver)) {
        ObjByteArray* ba = allocateByteArray(len > 0 ? len : 0);
        ba->count = len;
        if (len > 0 && data != NULL) memcpy(ba->bytes, data, (size_t)len);
        return OBJ_VAL(ba);
    }
    return OBJ_VAL(allocateBytes(data, len));
}

static bool asciiIsSpace(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static bool spanHasByte(const BytesSpan* set, uint8_t c) {
    for (int i = 0; i < set->len; i++) {
        if (set->data[i] == c) return true;
    }
    return false;
}

/* Strict UTF-8 validation (same rules as bytes.decode has always used). */
static bool bytesValidUtf8(const uint8_t* s, int len) {
    int i = 0;
    while (i < len) {
        uint8_t c = s[i];
        if (c < 0x80) { i++; continue; }
        if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2 || i + 1 >= len || (s[i + 1] & 0xC0) != 0x80) return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;
            if ((c == 0xE0 && s[i + 1] < 0xA0) || (c == 0xED && s[i + 1] > 0x9F)) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 ||
                (s[i + 3] & 0xC0) != 0x80) return false;
            if (c > 0xF4 || (c == 0xF0 && s[i + 1] < 0x90) || (c == 0xF4 && s[i + 1] > 0x8F)) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

typedef enum {
    DECODE_STRICT,
    DECODE_IGNORE,
    DECODE_REPLACE
} DecodeErrorMode;

static bool parseDecodeErrorMode(Value v, DecodeErrorMode* mode, const char* who) {
    *mode = DECODE_STRICT;
    if (IS_NONE(v)) return true;
    if (!IS_STRING(v)) {
        runtimeError("%s errors must be a string.", who);
        return false;
    }
    const char* name = AS_CSTRING(v);
    if (strcmp(name, "strict") == 0) *mode = DECODE_STRICT;
    else if (strcmp(name, "ignore") == 0) *mode = DECODE_IGNORE;
    else if (strcmp(name, "replace") == 0) *mode = DECODE_REPLACE;
    else {
        runtimeError("%s: unknown error handler '%s' (strict, ignore, replace).", who, name);
        return false;
    }
    return true;
}

/* Append the UTF-8 encoding of U+FFFD (the 'replace' error handler). */
static bool appendReplacementChar(char* buffer, size_t capacity, size_t* used) {
    if (*used + 3 > capacity) return false;
    memcpy(buffer + *used, "\xEF\xBF\xBD", 3);
    *used += 3;
    return true;
}

static bool decodeBytesValue(Value receiver, const char* codec, DecodeErrorMode mode, Value* outResult) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    const char* who = IS_BYTEARRAY(receiver) ? "bytearray.decode()" : "bytes.decode()";

    if (strcmp(codec, "utf-8") == 0 || strcmp(codec, "utf8") == 0) {
        if (mode == DECODE_STRICT && span.len > 0 && !bytesValidUtf8(span.data, span.len)) {
            runtimeError("%s: invalid utf-8 byte sequence.", who);
            return false;
        }
        if (mode == DECODE_STRICT) {
            *outResult = OBJ_VAL(copyString(span.len > 0 ? (const char*)span.data : "", span.len));
            return true;
        }
        /* ignore/replace: walk the sequence, skipping or substituting every
           malformed byte (one U+FFFD per bad byte, like CPython). */
        size_t capacity = (size_t)span.len * 3 + 1;
        char* buffer = (char*)malloc(capacity);
        if (buffer == NULL) {
            runtimeError("Out of memory in decode().");
            return false;
        }
        size_t used = 0;
        int i = 0;
        bool ok = true;
        while (i < span.len && ok) {
            int c = span.data[i];
            int seqLen = 0;
            if (c < 0x80) {
                seqLen = 1;
            } else if ((c & 0xE0) == 0xC0 && c >= 0xC2 && i + 1 < span.len &&
                       (span.data[i + 1] & 0xC0) == 0x80) {
                seqLen = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < span.len &&
                       (span.data[i + 1] & 0xC0) == 0x80 && (span.data[i + 2] & 0xC0) == 0x80 &&
                       !(c == 0xE0 && span.data[i + 1] < 0xA0) &&
                       !(c == 0xED && span.data[i + 1] > 0x9F)) {
                seqLen = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < span.len &&
                       (span.data[i + 1] & 0xC0) == 0x80 && (span.data[i + 2] & 0xC0) == 0x80 &&
                       (span.data[i + 3] & 0xC0) == 0x80 &&
                       c <= 0xF4 && !(c == 0xF0 && span.data[i + 1] < 0x90) &&
                       !(c == 0xF4 && span.data[i + 1] > 0x8F)) {
                seqLen = 4;
            }
            if (seqLen > 0) {
                memcpy(buffer + used, span.data + i, (size_t)seqLen);
                used += (size_t)seqLen;
                i += seqLen;
            } else {
                if (mode == DECODE_REPLACE) ok = appendReplacementChar(buffer, capacity, &used);
                i++;
            }
        }
        if (!ok) {
            free(buffer);
            runtimeError("Out of memory in decode().");
            return false;
        }
        buffer[used] = '\0';
        *outResult = OBJ_VAL(copyString(buffer, (int)used));
        free(buffer);
        return true;
    }
    if (strcmp(codec, "ascii") == 0 || strcmp(codec, "us-ascii") == 0) {
        for (int i = 0; i < span.len; i++) {
            if (span.data[i] > 0x7F && mode == DECODE_STRICT) {
                runtimeError("%s: byte 0x%02X is not ASCII.", who, (unsigned)span.data[i]);
                return false;
            }
        }
        if (mode == DECODE_STRICT) {
            *outResult = OBJ_VAL(copyString((const char*)span.data, span.len));
            return true;
        }
        size_t capacity = (size_t)span.len * 3 + 1;
        char* buffer = (char*)malloc(capacity);
        if (buffer == NULL) {
            runtimeError("Out of memory in decode().");
            return false;
        }
        size_t used = 0;
        bool ok = true;
        for (int i = 0; i < span.len && ok; i++) {
            if (span.data[i] <= 0x7F) {
                buffer[used++] = (char)span.data[i];
            } else if (mode == DECODE_REPLACE) {
                ok = appendReplacementChar(buffer, capacity, &used);
            }
        }
        if (!ok) {
            free(buffer);
            runtimeError("Out of memory in decode().");
            return false;
        }
        buffer[used] = '\0';
        *outResult = OBJ_VAL(copyString(buffer, (int)used));
        free(buffer);
        return true;
    }
    if (strcmp(codec, "latin-1") == 0 || strcmp(codec, "latin1") == 0 ||
        strcmp(codec, "iso-8859-1") == 0 || strcmp(codec, "iso8859-1") == 0) {
        /* Latin-1 maps every byte to U+0000..U+00FF; encode those codepoints
           back into UTF-8 (0x80..0xFF become two bytes). The error handler is
           irrelevant because every byte is valid. */
        char* buffer = (char*)malloc((size_t)span.len * 2 + 1);
        if (buffer == NULL) {
            runtimeError("Out of memory in decode().");
            return false;
        }
        int used = 0;
        for (int i = 0; i < span.len; i++) {
            uint8_t c = span.data[i];
            if (c < 0x80) {
                buffer[used++] = (char)c;
            } else {
                buffer[used++] = (char)(0xC0 | (c >> 6));
                buffer[used++] = (char)(0x80 | (c & 0x3F));
            }
        }
        buffer[used] = '\0';
        *outResult = OBJ_VAL(copyString(buffer, used));
        free(buffer);
        return true;
    }
    runtimeError("%s: unsupported codec '%s' (utf-8, ascii, latin-1).", who, codec);
    return false;
}

static bool indexArg(Value v, int* out) {
    if (IS_INT(v)) { *out = (int)AS_INT(v); return true; }
    if (IS_FLOAT(v)) { *out = (int)AS_FLOAT(v); return true; }
    if (IS_BOOL(v)) { *out = AS_BOOL(v) ? 1 : 0; return true; }
    return false;
}

/* Python's start/end clamping for sequence search: negative values count from
 * the end, then everything is clamped into [0, len]. */
static void normalizeSearchRange(int len, int* start, int* end) {
    int s = *start;
    int e = *end;
    if (s < 0) { s += len; if (s < 0) s = 0; }
    if (s > len) s = len;
    if (e < 0) { e += len; if (e < 0) e = 0; }
    if (e > len) e = len;
    *start = s;
    *end = e;
}

static int findInRange(const uint8_t* hay, int start, int end, const uint8_t* needle, int needleLen, bool fromRight) {
    int limit = end - needleLen;
    if (needleLen == 0) return start <= end ? start : -1;
    if (limit < start) return -1;
    if (fromRight) {
        for (int i = limit; i >= start; i--) {
            if (memcmp(hay + i, needle, (size_t)needleLen) == 0) return i;
        }
    } else {
        for (int i = start; i <= limit; i++) {
            if (memcmp(hay + i, needle, (size_t)needleLen) == 0) return i;
        }
    }
    return -1;
}

static Value splitBytesValue(Value receiver, BytesSpan sep, bool whitespace, int maxsplit, bool fromRight) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    Value listValue = OBJ_VAL(newList());
    push(listValue);
    ObjList* list = AS_LIST(listValue);
    const uint8_t* data = span.data;
    int len = span.len;
    int splits = 0;

    if (whitespace) {
        if (!fromRight) {
            int i = 0;
            while (i < len && asciiIsSpace(data[i])) i++;
            while (i < len) {
                if (maxsplit >= 0 && splits >= maxsplit) {
                    listAppend(list, bytesResultOf(receiver, data + i, len - i));
                    break;
                }
                int start = i;
                while (i < len && !asciiIsSpace(data[i])) i++;
                listAppend(list, bytesResultOf(receiver, data + start, i - start));
                splits++;
                while (i < len && asciiIsSpace(data[i])) i++;
            }
        } else {
            int i = len - 1;
            while (i >= 0 && asciiIsSpace(data[i])) i--;
            while (i >= 0) {
                if (maxsplit >= 0 && splits >= maxsplit) {
                    listAppend(list, bytesResultOf(receiver, data, i + 1));
                    break;
                }
                int end = i + 1;
                while (i >= 0 && !asciiIsSpace(data[i])) i--;
                listAppend(list, bytesResultOf(receiver, data + i + 1, end - i - 1));
                splits++;
                while (i >= 0 && asciiIsSpace(data[i])) i--;
            }
            /* Parts were collected right-to-left; reverse them. */
            for (int a = 0, b = list->items.count - 1; a < b; a++, b--) {
                Value tmp = list->items.values[a];
                list->items.values[a] = list->items.values[b];
                list->items.values[b] = tmp;
            }
        }
        pop();
        return listValue;
    }

    if (sep.len == 0) {
        pop();
        runtimeError("ValueError: empty separator");
        return NONE_VAL;
    }

    if (!fromRight) {
        int pos = 0;
        for (;;) {
            if (maxsplit >= 0 && splits >= maxsplit) break;
            int hit = findInRange(data, pos, len, sep.data, sep.len, false);
            if (hit < 0) break;
            listAppend(list, bytesResultOf(receiver, data + pos, hit - pos));
            pos = hit + sep.len;
            splits++;
        }
        listAppend(list, bytesResultOf(receiver, data + pos, len - pos));
    } else {
        int pos = len;
        for (;;) {
            if (maxsplit >= 0 && splits >= maxsplit) break;
            int hit = findInRange(data, 0, pos, sep.data, sep.len, true);
            if (hit < 0) break;
            listAppend(list, bytesResultOf(receiver, data + hit + sep.len, pos - hit - sep.len));
            pos = hit;
            splits++;
        }
        listAppend(list, bytesResultOf(receiver, data, pos));
        for (int a = 0, b = list->items.count - 1; a < b; a++, b--) {
            Value tmp = list->items.values[a];
            list->items.values[a] = list->items.values[b];
            list->items.values[b] = tmp;
        }
    }
    pop();
    return listValue;
}

static bool trimBytesValue(Value receiver, bool left, bool right, bool hasChars, BytesSpan chars, Value* outResult) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    int start = 0;
    int end = span.len;
    for (;;) {
        bool changed = false;
        if (left && start < end) {
            bool trim = hasChars ? (chars.len > 0 && spanHasByte(&chars, span.data[start]))
                                 : asciiIsSpace(span.data[start]);
            if (trim) { start++; changed = true; }
        }
        if (right && start < end) {
            bool trim = hasChars ? (chars.len > 0 && spanHasByte(&chars, span.data[end - 1]))
                                 : asciiIsSpace(span.data[end - 1]);
            if (trim) { end--; changed = true; }
        }
        if (!changed) break;
    }
    *outResult = bytesResultOf(receiver, span.data + start, end - start);
    return true;
}

static bool startsWithValue(const uint8_t* data, int len, Value prefix, int start, int end, bool wantEnd) {
    if (IS_TUPLE(prefix)) {
        ObjTuple* tuple = AS_TUPLE(prefix);
        for (int i = 0; i < tuple->items.count; i++) {
            if (startsWithValue(data, len, tuple->items.values[i], start, end, wantEnd)) return true;
        }
        return false;
    }
    BytesSpan pre;
    if (!bytesSpanArg(prefix, &pre)) return false;
    if (pre.len == 0) return true;
    if (pre.len > end - start) return false;
    if (wantEnd) {
        return memcmp(data + end - pre.len, pre.data, (size_t)pre.len) == 0;
    }
    return memcmp(data + start, pre.data, (size_t)pre.len) == 0;
}

static Value replaceBytesValue(Value receiver, BytesSpan oldSpan, BytesSpan newSpan, int maxCount) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    if (maxCount == 0) return bytesResultOf(receiver, span.data, span.len);

    /* CPython inserts the replacement around every byte for an empty old value
       (including one replacement for an empty haystack: b"".replace(b"", b"-")
       is b"-"). */
    if (oldSpan.len == 0) {
        size_t need = (size_t)span.len * (size_t)(newSpan.len + 1) + (size_t)newSpan.len + 1;
        uint8_t* buffer = (uint8_t*)malloc(need);
        if (buffer == NULL) {
            runtimeError("Out of memory in replace().");
            return NONE_VAL;
        }
        size_t used = 0;
        if (newSpan.len > 0) { memcpy(buffer + used, newSpan.data, (size_t)newSpan.len); used += (size_t)newSpan.len; }
        for (int i = 0; i < span.len; i++) {
            buffer[used++] = span.data[i];
            if (maxCount < 0 || i + 1 < maxCount) {
                if (newSpan.len > 0) { memcpy(buffer + used, newSpan.data, (size_t)newSpan.len); used += (size_t)newSpan.len; }
            }
        }
        Value result = bytesResultOf(receiver, buffer, (int)used);
        free(buffer);
        return result;
    }
    if (span.len == 0 || oldSpan.len > span.len) {
        return bytesResultOf(receiver, span.data, span.len);
    }
    size_t capacity = (size_t)span.len + 32;
    uint8_t* buffer = (uint8_t*)malloc(capacity);
    if (buffer == NULL) {
        runtimeError("Out of memory in replace().");
        return NONE_VAL;
    }
    int used = 0;
    int replaced = 0;
    int pos = 0;
    while (pos < span.len) {
        bool hit = false;
        if (oldSpan.len > 0 && (maxCount < 0 || replaced < maxCount) &&
            pos + oldSpan.len <= span.len &&
            memcmp(span.data + pos, oldSpan.data, (size_t)oldSpan.len) == 0) {
            hit = true;
        }
        if (hit) {
            if ((size_t)used + (size_t)newSpan.len + 1 > capacity) {
                while ((size_t)used + (size_t)newSpan.len + 1 > capacity) capacity *= 2;
                uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
                if (grown == NULL) { free(buffer); runtimeError("Out of memory in replace()."); return NONE_VAL; }
                buffer = grown;
            }
            if (newSpan.len > 0) memcpy(buffer + used, newSpan.data, (size_t)newSpan.len);
            used += newSpan.len;
            pos += oldSpan.len;
            replaced++;
        } else {
            if ((size_t)used + 2 > capacity) {
                capacity *= 2;
                uint8_t* grown = (uint8_t*)realloc(buffer, capacity);
                if (grown == NULL) { free(buffer); runtimeError("Out of memory in replace()."); return NONE_VAL; }
                buffer = grown;
            }
            buffer[used++] = span.data[pos++];
        }
    }
    Value result = bytesResultOf(receiver, buffer, used);
    free(buffer);
    return result;
}

static Value partitionBytesValue(Value receiver, BytesSpan sep, bool fromRight) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    if (sep.len == 0) {
        runtimeError("ValueError: empty separator");
        return NONE_VAL;
    }
    int hit = findInRange(span.data, 0, span.len, sep.data, sep.len, fromRight);
    ObjTuple* tuple = newTuple(3);
    push(OBJ_VAL(tuple));
    if (hit < 0) {
        tuple->items.values[0] = bytesResultOf(receiver, span.data, span.len);
        tuple->items.values[1] = bytesResultOf(receiver, NULL, 0);
        tuple->items.values[2] = bytesResultOf(receiver, NULL, 0);
    } else {
        tuple->items.values[0] = bytesResultOf(receiver, span.data, hit);
        tuple->items.values[1] = bytesResultOf(receiver, span.data + hit, sep.len);
        tuple->items.values[2] = bytesResultOf(receiver, span.data + hit + sep.len, span.len - hit - sep.len);
    }
    pop();
    return OBJ_VAL(tuple);
}

static Value joinBytesValue(Value receiver, Value iterable) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    ObjList* list = NULL;
    ObjTuple* tuple = NULL;
    int count = 0;
    if (IS_LIST(iterable)) {
        list = AS_LIST(iterable);
        count = list->items.count;
    } else if (IS_TUPLE(iterable)) {
        tuple = AS_TUPLE(iterable);
        count = tuple->items.count;
    } else {
        runtimeError("join() expects a list or tuple of byte strings.");
        return NONE_VAL;
    }
    size_t total = 0;
    for (int i = 0; i < count; i++) {
        BytesSpan item;
        Value v = list ? list->items.values[i] : tuple->items.values[i];
        if (!bytesSpanArg(v, &item)) {
            runtimeError("join() items must be bytes, bytearray or string.");
            return NONE_VAL;
        }
        total += (size_t)item.len;
        if (i > 0) total += (size_t)span.len;
    }
    uint8_t* buffer = (uint8_t*)malloc(total > 0 ? total : 1);
    if (buffer == NULL) {
        runtimeError("Out of memory in join().");
        return NONE_VAL;
    }
    size_t used = 0;
    for (int i = 0; i < count; i++) {
        BytesSpan item;
        Value v = list ? list->items.values[i] : tuple->items.values[i];
        bytesSpanArg(v, &item);
        if (i > 0 && span.len > 0) {
            memcpy(buffer + used, span.data, (size_t)span.len);
            used += (size_t)span.len;
        }
        if (item.len > 0) {
            memcpy(buffer + used, item.data, (size_t)item.len);
            used += (size_t)item.len;
        }
    }
    Value result = bytesResultOf(receiver, buffer, (int)used);
    free(buffer);
    return result;
}

static Value bytesIsCheck(const uint8_t* data, int len, int kind) {
    /* kind: 0 alpha, 1 digit, 2 space, 3 lower, 4 upper */
    if (len == 0) return BOOL_VAL(false);
    bool anyCased = false;
    for (int i = 0; i < len; i++) {
        uint8_t c = data[i];
        switch (kind) {
            case 0:
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return BOOL_VAL(false);
                break;
            case 1:
                if (!(c >= '0' && c <= '9')) return BOOL_VAL(false);
                break;
            case 2:
                if (!asciiIsSpace(c)) return BOOL_VAL(false);
                break;
            case 3:
                if (c >= 'A' && c <= 'Z') return BOOL_VAL(false);
                if (c >= 'a' && c <= 'z') anyCased = true;
                break;
            case 4:
                if (c >= 'a' && c <= 'z') return BOOL_VAL(false);
                if (c >= 'A' && c <= 'Z') anyCased = true;
                break;
            default:
                return BOOL_VAL(false);
        }
    }
    if ((kind == 3 || kind == 4) && !anyCased) return BOOL_VAL(false);
    return BOOL_VAL(true);
}

/* Grow a bytearray's backing store. The caller keeps the receiver rooted on
 * the VM stack so a GC triggered inside ALLOCATE cannot collect it. */
static void byteArrayEnsureSize(ObjByteArray* ba, int needed) {
    if (needed <= ba->capacity) return;
    int newCap = ba->capacity < 16 ? 16 : ba->capacity;
    while (newCap < needed) {
        if (newCap > 1073741823) { newCap = needed; break; }
        newCap *= 2;
    }
    uint8_t* nb = ALLOCATE(uint8_t, newCap);
    if (ba->count > 0 && ba->bytes != NULL) {
        memcpy(nb, ba->bytes, (size_t)ba->count);
    }
    if (ba->bytes != NULL) FREE_ARRAY(uint8_t, ba->bytes, ba->capacity);
    ba->bytes = nb;
    ba->capacity = newCap;
}

bool callBytesMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    BytesSpan span;
    bytesSpanOf(receiver, &span);
    const char* typeName = IS_BYTEARRAY(receiver) ? "bytearray" : "bytes";

    if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0) {
        *outResult = INT_VAL(span.len);
        return true;
    }
    if (strcmp(methodName, "decode") == 0) {
        const char* codec = "utf-8";
        if (argCount >= 1) {
            if (!IS_STRING(args[0])) {
                runtimeError("%s.decode() codec must be a string.", typeName);
                return false;
            }
            codec = AS_CSTRING(args[0]);
        }
        DecodeErrorMode mode = DECODE_STRICT;
        if (argCount >= 2) {
            char whoBuf[32];
            snprintf(whoBuf, sizeof(whoBuf), "%s.decode()", typeName);
            if (!parseDecodeErrorMode(args[1], &mode, whoBuf)) return false;
        }
        return decodeBytesValue(receiver, codec, mode, outResult);
    }
    if (strcmp(methodName, "hex") == 0) {
        static const char digits[] = "0123456789abcdef";
        char* buffer = (char*)malloc((size_t)span.len * 2 + 1);
        if (buffer == NULL) {
            runtimeError("Out of memory in hex().");
            return false;
        }
        for (int i = 0; i < span.len; i++) {
            buffer[i * 2] = digits[span.data[i] >> 4];
            buffer[i * 2 + 1] = digits[span.data[i] & 0x0F];
        }
        buffer[span.len * 2] = '\0';
        *outResult = OBJ_VAL(copyString(buffer, span.len * 2));
        free(buffer);
        return true;
    }
    if (strcmp(methodName, "split") == 0 || strcmp(methodName, "rsplit") == 0) {
        bool fromRight = methodName[0] == 'r';
        bool whitespace = true;
        BytesSpan sep = {NULL, 0};
        if (argCount >= 1 && !IS_NONE(args[0])) {
            if (!bytesSpanArg(args[0], &sep)) {
                runtimeError("%s.%s() separator must be bytes.", typeName, methodName);
                return false;
            }
            whitespace = false;
        }
        int maxsplit = -1;
        if (argCount >= 2) {
            if (!indexArg(args[1], &maxsplit)) {
                runtimeError("%s.%s() maxsplit must be an integer.", typeName, methodName);
                return false;
            }
        }
        gcProtectTemp(receiver);
        Value result = splitBytesValue(receiver, sep, whitespace, maxsplit, fromRight);
        gcPopTemps(1);
        *outResult = result;
        return !IS_NONE(result);
    }
    if (strcmp(methodName, "strip") == 0 || strcmp(methodName, "lstrip") == 0 ||
        strcmp(methodName, "rstrip") == 0) {
        bool hasChars = argCount >= 1 && !IS_NONE(args[0]);
        BytesSpan chars = {NULL, 0};
        if (hasChars && !bytesSpanArg(args[0], &chars)) {
            runtimeError("%s.%s() characters must be bytes.", typeName, methodName);
            return false;
        }
        bool left = strcmp(methodName, "rstrip") != 0;
        bool right = strcmp(methodName, "lstrip") != 0;
        gcProtectTemp(receiver);
        bool ok = trimBytesValue(receiver, left, right, hasChars, chars, outResult);
        gcPopTemps(1);
        return ok;
    }
    if (strcmp(methodName, "find") == 0 || strcmp(methodName, "rfind") == 0 ||
        strcmp(methodName, "index") == 0 || strcmp(methodName, "rindex") == 0) {
        bool fromRight = methodName[0] == 'r';
        bool mustFind = strstr(methodName, "index") != NULL;
        if (argCount < 1) {
            runtimeError("%s.%s() requires a substring.", typeName, methodName);
            return false;
        }
        BytesSpan needle;
        if (!bytesSpanArg(args[0], &needle)) {
            runtimeError("%s.%s() substring must be bytes.", typeName, methodName);
            return false;
        }
        int start = 0;
        int end = span.len;
        if (argCount >= 2) {
            if (!indexArg(args[1], &start)) { runtimeError("start must be an integer."); return false; }
        }
        if (argCount >= 3) {
            if (!indexArg(args[2], &end)) { runtimeError("end must be an integer."); return false; }
        }
        normalizeSearchRange(span.len, &start, &end);
        int hit = findInRange(span.data, start, end, needle.data, needle.len, fromRight);
        if (hit < 0 && mustFind) {
            runtimeError("ValueError: subsection not found");
            return false;
        }
        *outResult = INT_VAL(hit);
        return true;
    }
    if (strcmp(methodName, "startswith") == 0 || strcmp(methodName, "endswith") == 0) {
        if (argCount < 1) {
            runtimeError("%s.%s() requires a prefix/suffix.", typeName, methodName);
            return false;
        }
        int start = 0;
        int end = span.len;
        if (argCount >= 2) {
            if (!indexArg(args[1], &start)) { runtimeError("start must be an integer."); return false; }
        }
        if (argCount >= 3) {
            if (!indexArg(args[2], &end)) { runtimeError("end must be an integer."); return false; }
        }
        normalizeSearchRange(span.len, &start, &end);
        bool wantsEnd = strcmp(methodName, "endswith") == 0;
        *outResult = BOOL_VAL(startsWithValue(span.data, span.len, args[0], start, end, wantsEnd));
        return true;
    }
    if (strcmp(methodName, "replace") == 0) {
        if (argCount < 2) {
            runtimeError("%s.replace() requires old and new byte strings.", typeName);
            return false;
        }
        BytesSpan oldSpan;
        BytesSpan newSpan;
        if (!bytesSpanArg(args[0], &oldSpan) || !bytesSpanArg(args[1], &newSpan)) {
            runtimeError("%s.replace() arguments must be byte strings.", typeName);
            return false;
        }
        int count = -1;
        if (argCount >= 3) {
            if (!indexArg(args[2], &count)) { runtimeError("replace() count must be an integer."); return false; }
        }
        gcProtectTemp(receiver);
        Value result = replaceBytesValue(receiver, oldSpan, newSpan, count);
        gcPopTemps(1);
        *outResult = result;
        return !IS_NONE(result);
    }
    if (strcmp(methodName, "count") == 0) {
        if (argCount < 1) {
            runtimeError("%s.count() requires a substring.", typeName);
            return false;
        }
        BytesSpan needle;
        if (!bytesSpanArg(args[0], &needle)) {
            runtimeError("%s.count() substring must be bytes.", typeName);
            return false;
        }
        int start = 0;
        int end = span.len;
        if (argCount >= 2 && !indexArg(args[1], &start)) { runtimeError("start must be an integer."); return false; }
        if (argCount >= 3 && !indexArg(args[2], &end)) { runtimeError("end must be an integer."); return false; }
        normalizeSearchRange(span.len, &start, &end);
        int64_t count = 0;
        if (needle.len == 0) {
            count = start <= end ? (end - start + 1) : 0;
        } else {
            int pos = start;
            while (pos <= end - needle.len) {
                int hit = findInRange(span.data, pos, end, needle.data, needle.len, false);
                if (hit < 0) break;
                count++;
                pos = hit + needle.len;
            }
        }
        *outResult = INT_VAL(count);
        return true;
    }
    if (strcmp(methodName, "join") == 0) {
        if (argCount != 1) {
            runtimeError("%s.join() requires 1 iterable argument.", typeName);
            return false;
        }
        gcProtectTemp(receiver);
        Value result = joinBytesValue(receiver, args[0]);
        gcPopTemps(1);
        *outResult = result;
        return !IS_NONE(result);
    }
    if (strcmp(methodName, "partition") == 0 || strcmp(methodName, "rpartition") == 0) {
        if (argCount != 1) {
            runtimeError("%s.%s() requires 1 separator.", typeName, methodName);
            return false;
        }
        BytesSpan sep;
        if (!bytesSpanArg(args[0], &sep)) {
            runtimeError("%s.%s() separator must be bytes.", typeName, methodName);
            return false;
        }
        gcProtectTemp(receiver);
        Value result = partitionBytesValue(receiver, sep, methodName[0] == 'r');
        gcPopTemps(1);
        *outResult = result;
        return !IS_NONE(result);
    }
    if (strcmp(methodName, "upper") == 0 || strcmp(methodName, "lower") == 0) {
        uint8_t* buffer = (uint8_t*)malloc(span.len > 0 ? (size_t)span.len : 1);
        if (buffer == NULL) {
            runtimeError("Out of memory in %s().", methodName);
            return false;
        }
        bool upper = strcmp(methodName, "upper") == 0;
        for (int i = 0; i < span.len; i++) {
            uint8_t c = span.data[i];
            if (upper && c >= 'a' && c <= 'z') c = (uint8_t)(c - 32);
            if (!upper && c >= 'A' && c <= 'Z') c = (uint8_t)(c + 32);
            buffer[i] = c;
        }
        *outResult = bytesResultOf(receiver, buffer, span.len);
        free(buffer);
        return true;
    }
    if (strcmp(methodName, "isalpha") == 0 || strcmp(methodName, "isdigit") == 0 ||
        strcmp(methodName, "isspace") == 0 || strcmp(methodName, "islower") == 0 ||
        strcmp(methodName, "isupper") == 0) {
        int kind = 0;
        if (strcmp(methodName, "isdigit") == 0) kind = 1;
        else if (strcmp(methodName, "isspace") == 0) kind = 2;
        else if (strcmp(methodName, "islower") == 0) kind = 3;
        else if (strcmp(methodName, "isupper") == 0) kind = 4;
        *outResult = bytesIsCheck(span.data, span.len, kind);
        return true;
    }

    /* mutable-only methods */
    if (IS_BYTEARRAY(receiver)) {
        ObjByteArray* ba = AS_BYTEARRAY(receiver);
        if (strcmp(methodName, "to_bytes") == 0 || strcmp(methodName, "copy") == 0) {
            *outResult = OBJ_VAL(allocateBytes(ba->bytes, ba->count));
            return true;
        }
        if (strcmp(methodName, "clear") == 0) {
            ba->count = 0;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "append") == 0) {
            if (argCount != 1 || !IS_NUMBER(args[0])) {
                runtimeError("bytearray.append() takes 1 integer argument.");
                return false;
            }
            int64_t n = IS_INT(args[0]) ? AS_INT(args[0]) : (int64_t)AS_NUMBER(args[0]);
            if (n < 0 || n > 255) {
                runtimeError("bytearray.append() item must be in range(0, 256).");
                return false;
            }
            byteArrayEnsureSize(ba, ba->count + 1);
            ba->bytes[ba->count++] = (uint8_t)n;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "extend") == 0) {
            if (argCount != 1) {
                runtimeError("bytearray.extend() takes 1 argument.");
                return false;
            }
            Value src = args[0];
            BytesSpan srcSpan;
            if (bytesSpanArg(src, &srcSpan)) {
                if (srcSpan.len > 0) {
                    byteArrayEnsureSize(ba, ba->count + srcSpan.len);
                    memcpy(ba->bytes + ba->count, srcSpan.data, (size_t)srcSpan.len);
                    ba->count += srcSpan.len;
                }
                *outResult = NONE_VAL;
                return true;
            }
            if (IS_LIST(src)) {
                ObjList* list = AS_LIST(src);
                byteArrayEnsureSize(ba, ba->count + list->items.count);
                for (int i = 0; i < list->items.count; i++) {
                    Value v = list->items.values[i];
                    int64_t n = IS_NUMBER(v) ? (IS_INT(v) ? AS_INT(v) : (int64_t)AS_NUMBER(v)) : 0;
                    if (n < 0) n = 0;
                    if (n > 255) n = 255;
                    ba->bytes[ba->count++] = (uint8_t)n;
                }
                *outResult = NONE_VAL;
                return true;
            }
            runtimeError("bytearray.extend() expects bytes, bytearray, string or list.");
            return false;
        }
    }

    return false;
}

/* === type-level constructors (int.from_bytes, bytes.fromhex, ...) ========== */

static bool parseHexPairs(Value source, uint8_t** outData, int* outLen) {
    BytesSpan span;
    if (IS_STRING(source)) {
        ObjString* s = AS_STRING(source);
        span.data = (const uint8_t*)objStringChars(s);
        span.len = s->length;
    } else if (!bytesSpanOf(source, &span)) {
        return false;
    }
    uint8_t* buffer = (uint8_t*)malloc((size_t)(span.len / 2 + 1));
    if (buffer == NULL) return false;
    int used = 0;
    int hi = -1;
    for (int i = 0; i < span.len; i++) {
        uint8_t c = span.data[i];
        if (asciiIsSpace(c)) continue;
        int nibble;
        if (c >= '0' && c <= '9') nibble = c - '0';
        else if (c >= 'a' && c <= 'f') nibble = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') nibble = c - 'A' + 10;
        else { free(buffer); return false; }
        if (hi < 0) {
            hi = nibble;
        } else {
            buffer[used++] = (uint8_t)((hi << 4) | nibble);
            hi = -1;
        }
    }
    if (hi >= 0) {
        free(buffer);
        return false;
    }
    *outData = buffer;
    *outLen = used;
    return true;
}

bool callBuiltinTypeMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    const char* typeName = objStringChars(AS_NATIVE(receiver)->name);

    if (strcmp(typeName, "int") == 0 && strcmp(methodName, "from_bytes") == 0) {
        if (argCount < 2) {
            runtimeError("int.from_bytes() requires (bytes, byteorder[, signed]).");
            return false;
        }
        BytesSpan span;
        if (!bytesSpanArg(args[0], &span)) {
            runtimeError("int.from_bytes() argument 1 must be bytes, bytearray or string.");
            return false;
        }
        if (!IS_STRING(args[1])) {
            runtimeError("int.from_bytes() byteorder must be 'little' or 'big'.");
            return false;
        }
        const char* order = objStringChars(AS_STRING(args[1]));
        bool little;
        if (strcmp(order, "little") == 0) little = true;
        else if (strcmp(order, "big") == 0) little = false;
        else {
            runtimeError("int.from_bytes() byteorder must be 'little' or 'big'.");
            return false;
        }
        bool signedValue = false;
        if (argCount >= 3) {
            if (IS_BOOL(args[2])) signedValue = AS_BOOL(args[2]);
            else if (IS_INT(args[2])) signedValue = AS_INT(args[2]) != 0;
        }
        if (span.len > 8) {
            /* Arbitrary precision: accumulate value = value*256 + byte using
               the existing BigInt arithmetic, then canonicalize (small results
               come back as plain ints, like CPython). */
            ObjBigInt* acc = bigIntFromInt64(0);
            push(OBJ_VAL(acc));
            for (int i = 0; i < span.len; i++) {
                /* Walk from the most significant byte to the least so the
                   accumulator is value = value*256 + byte. */
                uint8_t byte = span.data[little ? (span.len - 1 - i) : i];
                ObjBigInt* shifted = bigIntShiftLeft(acc, 8);
                push(OBJ_VAL(shifted));
                ObjBigInt* addend = bigIntFromInt64((int64_t)byte);
                push(OBJ_VAL(addend));
                ObjBigInt* next = bigIntAdd(shifted, addend);
                pop(); /* addend */
                pop(); /* shifted */
                acc = next;
                vm.stackTop[-1] = OBJ_VAL(acc);
            }
            if (signedValue) {
                uint8_t top = span.data[little ? (span.len - 1) : 0];
                if (top & 0x80) {
                    ObjBigInt* one = bigIntFromInt64(1);
                    push(OBJ_VAL(one));
                    ObjBigInt* pow2 = bigIntShiftLeft(one, (int64_t)span.len * 8);
                    pop(); /* one */
                    push(OBJ_VAL(pow2));
                    ObjBigInt* negative = bigIntSub(acc, pow2);
                    pop(); /* pow2 */
                    acc = negative;
                    vm.stackTop[-1] = OBJ_VAL(acc);
                }
            }
            Value canonical = bigIntToCanonicalValue(acc);
            pop(); /* acc */
            *outResult = canonical;
            return true;
        }
        uint64_t value = 0;
        for (int i = 0; i < span.len; i++) {
            uint64_t byte = span.data[little ? i : (span.len - 1 - i)];
            value |= byte << (i * 8);
        }
        if (signedValue && span.len > 0) {
            uint64_t signBit = 1ULL << (span.len * 8 - 1);
            if (value & signBit) {
                uint64_t mask = (span.len == 8) ? 0 : (~0ULL << (span.len * 8));
                value |= mask;
            }
        }
        *outResult = INT_VAL((int64_t)value);
        return true;
    }

    if ((strcmp(typeName, "bytes") == 0 || strcmp(typeName, "bytearray") == 0) &&
        strcmp(methodName, "fromhex") == 0) {
        if (argCount != 1) {
            runtimeError("%s.fromhex() requires 1 argument.", typeName);
            return false;
        }
        uint8_t* data = NULL;
        int len = 0;
        if (!parseHexPairs(args[0], &data, &len)) {
            runtimeError("ValueError: non-hexadecimal number found in fromhex() argument.");
            return false;
        }
        /* The receiver here is the type object, not an instance, so build the
           requested flavour explicitly. */
        if (strcmp(typeName, "bytearray") == 0) {
            ObjByteArray* ba = allocateByteArray(len);
            ba->count = len;
            if (len > 0) memcpy(ba->bytes, data, (size_t)len);
            *outResult = OBJ_VAL(ba);
        } else {
            *outResult = OBJ_VAL(allocateBytes(data, len));
        }
        free(data);
        return true;
    }

    if (strcmp(typeName, "dict") == 0 && strcmp(methodName, "fromkeys") == 0) {
        if (argCount < 1) {
            runtimeError("dict.fromkeys() requires an iterable of keys.");
            return false;
        }
        Value value = (argCount >= 2) ? args[1] : NONE_VAL;
        ObjDict* out = newDict();
        push(OBJ_VAL(out));
        Value source = args[0];
        if (IS_LIST(source)) {
            ObjList* list = AS_LIST(source);
            for (int i = 0; i < list->items.count; i++) dictSet(out, list->items.values[i], value);
        } else if (IS_TUPLE(source)) {
            ObjTuple* tuple = AS_TUPLE(source);
            for (int i = 0; i < tuple->items.count; i++) dictSet(out, tuple->items.values[i], value);
        } else if (IS_SET(source)) {
            ObjSet* set = AS_SET(source);
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    dictSet(out, set->entries[i].key, value);
                }
            }
        } else if (IS_DICT(source)) {
            ObjDict* dict = AS_DICT(source);
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                    dictSet(out, dict->entries[i].key, value);
                }
            }
        } else if (IS_STRING(source)) {
            ObjString* s = AS_STRING(source);
            const char* chars = objStringChars(s);
            int i = 0;
            while (i < s->length) {
                int span = rudyUtf8Span(chars + i, s->length - i);
                if (span < 1) span = 1;
                dictSet(out, OBJ_VAL(copyString(chars + i, span)), value);
                i += span;
            }
        } else if (IS_BYTES(source) || IS_BYTEARRAY(source)) {
            const uint8_t* data = IS_BYTES(source) ? AS_BYTES(source)->bytes : AS_BYTEARRAY(source)->bytes;
            int len = IS_BYTES(source) ? AS_BYTES(source)->length : AS_BYTEARRAY(source)->count;
            for (int i = 0; i < len; i++) dictSet(out, INT_VAL((int64_t)data[i]), value);
        } else {
            pop();
            runtimeError("TypeError: dict.fromkeys() argument must be iterable.");
            return false;
        }
        pop();
        *outResult = OBJ_VAL(out);
        return true;
    }

    return false;
}
