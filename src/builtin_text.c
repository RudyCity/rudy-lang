#include "rudy/builtin_internal.h"
// ==========================================
// 11. Regular Expressions (re Module)
// ==========================================

static bool matchRegexPattern(const char* pattern, const char* text, int* outMatchLen) {
    const char* p = pattern;
    const char* t = text;

    while (*p != '\0') {
        if (*p == '^') {
            p++;
            continue;
        }
        if (*p == '$') {
            if (*t == '\0') {
                if (outMatchLen) *outMatchLen = (int)(t - text);
                return true;
            }
            return false;
        }

        char matchChar = 0;
        bool isDigitClass = false, isWordClass = false, isSpaceClass = false;
        if (*p == '\\' && *(p + 1) != '\0') {
            p++;
            if (*p == 'd') isDigitClass = true;
            else if (*p == 'w') isWordClass = true;
            else if (*p == 's') isSpaceClass = true;
            else matchChar = *p;
        } else {
            matchChar = *p;
        }

        char modifier = *(p + 1);
        if (modifier == '*' || modifier == '+') {
            int count = 0;
            if (isDigitClass) {
                while (*t >= '0' && *t <= '9') { count++; t++; }
            } else if (isWordClass) {
                while ((*t >= 'a' && *t <= 'z') || (*t >= 'A' && *t <= 'Z') || (*t >= '0' && *t <= '9') || *t == '_') { count++; t++; }
            } else if (isSpaceClass) {
                while (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r') { count++; t++; }
            } else if (matchChar == '.') {
                while (*t != '\0' && *t != '\n') { count++; t++; }
            } else {
                while (*t == matchChar) { count++; t++; }
            }
            if (modifier == '+' && count == 0) return false;
            p += 2;
        } else if (modifier == '?') {
            bool charMatches = false;
            if (isDigitClass) charMatches = (*t >= '0' && *t <= '9');
            else if (isWordClass) charMatches = ((*t >= 'a' && *t <= 'z') || (*t >= 'A' && *t <= 'Z') || (*t >= '0' && *t <= '9') || *t == '_');
            else if (isSpaceClass) charMatches = (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r');
            else if (matchChar == '.') charMatches = (*t != '\n');
            else charMatches = (*t == matchChar);

            if (charMatches) t++;
            p += 2;
        } else {
            if (*t == '\0') return false;
            bool charMatches = false;
            if (isDigitClass) charMatches = (*t >= '0' && *t <= '9');
            else if (isWordClass) charMatches = ((*t >= 'a' && *t <= 'z') || (*t >= 'A' && *t <= 'Z') || (*t >= '0' && *t <= '9') || *t == '_');
            else if (isSpaceClass) charMatches = (*t == ' ' || *t == '\t' || *t == '\n' || *t == '\r');
            else if (matchChar == '.') charMatches = (*t != '\n');
            else charMatches = (*t == matchChar);

            if (!charMatches) return false;
            t++;
            p++;
        }
    }

    if (outMatchLen) *outMatchLen = (int)(t - text);
    return true;
}

static Value reMatchNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.match(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    const char* text = AS_CSTRING(args[1]);
    int matchLen = 0;
    if (matchRegexPattern(pattern, text, &matchLen) && matchLen > 0) {
        return OBJ_VAL(copyString(text, matchLen));
    }
    return NONE_VAL;
}

static Value reSearchNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.search(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    const char* text = AS_CSTRING(args[1]);
    size_t len = strlen(text);
    char firstChar = pattern[0];
    bool isLiteralFirst = (firstChar != '\\' && firstChar != '.' && firstChar != '^' && firstChar != '$' && firstChar != '[' && firstChar != '(');

    for (size_t i = 0; i < len; i++) {
        if (isLiteralFirst && text[i] != firstChar) {
            const char* nextPos = (const char*)memchr(text + i, firstChar, len - i);
            if (!nextPos) break;
            i = (size_t)(nextPos - text);
        }
        int matchLen = 0;
        if (matchRegexPattern(pattern, text + i, &matchLen) && matchLen > 0) {
            return OBJ_VAL(copyString(text + i, matchLen));
        }
    }
    return NONE_VAL;
}

static Value reFindallNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.findall(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    const char* text = AS_CSTRING(args[1]);
    ObjList* matches = newList();
    size_t len = strlen(text);
    size_t i = 0;
    while (i < len) {
        int matchLen = 0;
        if (matchRegexPattern(pattern, text + i, &matchLen) && matchLen > 0) {
            listAppend(matches, OBJ_VAL(copyString(text + i, matchLen)));
            i += matchLen;
        } else {
            i++;
        }
    }
    return OBJ_VAL(matches);
}

static Value reSubNative(int argc, Value* args) {
    if (argc < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2])) {
        runtimeError("re.sub(pattern, repl, string) requires 3 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    const char* repl = AS_CSTRING(args[1]);
    const char* text = AS_CSTRING(args[2]);

    char stackBuf[512];
    size_t textLen = strlen(text);
    size_t replLen = strlen(repl);
    size_t bufCap = (textLen + replLen + 64 > 512) ? (textLen + replLen + 64) * 2 : 512;
    char* buffer = (bufCap > 512) ? (char*)malloc(bufCap) : stackBuf;
    if (!buffer) { runtimeError("Out of memory in re.sub."); return NONE_VAL; }
    size_t bufLen = 0;

    size_t i = 0;
    while (i < textLen) {
        int matchLen = 0;
        if (matchRegexPattern(pattern, text + i, &matchLen) && matchLen > 0) {
            if (bufLen + replLen + 1 > bufCap) {
                bufCap = (bufLen + replLen + 1) * 2;
                if (buffer == stackBuf) {
                    char* tmp = (char*)malloc(bufCap);
                    if (tmp) { memcpy(tmp, stackBuf, bufLen); buffer = tmp; }
                } else {
                    char* tmp = (char*)realloc(buffer, bufCap);
                    if (tmp) buffer = tmp;
                }
            }
            memcpy(buffer + bufLen, repl, replLen);
            bufLen += replLen;
            i += matchLen;
        } else {
            if (bufLen + 1 >= bufCap) {
                bufCap = bufCap * 2;
                if (buffer == stackBuf) {
                    char* tmp = (char*)malloc(bufCap);
                    if (tmp) { memcpy(tmp, stackBuf, bufLen); buffer = tmp; }
                } else {
                    char* tmp = (char*)realloc(buffer, bufCap);
                    if (tmp) buffer = tmp;
                }
            }
            buffer[bufLen++] = text[i++];
        }
    }
    buffer[bufLen] = '\0';
    Value result = OBJ_VAL(copyString(buffer, (int)bufLen));
    if (buffer != stackBuf) free(buffer);
    return result;
}

// ==========================================
// 12. Base64 & CSV Modules
// ==========================================

static const char b64_table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static Value base64EncodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.b64encode() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    const unsigned char* data = (const unsigned char*)str->chars;
    int len = str->length;

    int outLen = 4 * ((len + 2) / 3);
    char* out = (char*)malloc(outLen + 1);
    int p = 0;
    for (int i = 0; i < len;) {
        int rem = len - i;
        uint32_t oct_a = rem > 0 ? data[i++] : 0;
        uint32_t oct_b = rem > 1 ? data[i++] : 0;
        uint32_t oct_c = rem > 2 ? data[i++] : 0;
        uint32_t triple = (oct_a << 16) + (oct_b << 8) + oct_c;
        out[p++] = b64_table[(triple >> 18) & 0x3F];
        out[p++] = b64_table[(triple >> 12) & 0x3F];
        out[p++] = (rem > 1) ? b64_table[(triple >> 6) & 0x3F] : '=';
        out[p++] = (rem > 2) ? b64_table[triple & 0x3F] : '=';
    }
    out[p] = '\0';
    return OBJ_VAL(takeString(out, p));
}

static Value base64DecodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.b64decode() requires 1 string argument.");
        return NONE_VAL;
    }
    const char* str = AS_CSTRING(args[0]);
    int len = (int)strlen(str);
    char* out = (char*)malloc(len + 1);
    int outLen = 0;
    uint32_t val = 0;
    int valb = -8;
    for (int i = 0; i < len; i++) {
        char c = str[i];
        if (c == '=') break;
        const char* pos = strchr(b64_table, c);
        if (pos) {
            val = (val << 6) | (uint32_t)(pos - b64_table);
            valb += 6;
            if (valb >= 0) {
                out[outLen++] = (char)((val >> valb) & 0xFF);
                valb -= 8;
            }
        }
    }
    out[outLen] = '\0';
    return OBJ_VAL(takeString(out, outLen));
}

static const char b64url_std_table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

static Value base64UrlSafeEncodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.urlsafe_b64encode() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    const unsigned char* data = (const unsigned char*)str->chars;
    int len = str->length;

    int outLen = 4 * ((len + 2) / 3);
    char* out = (char*)malloc(outLen + 1);
    int p = 0;
    for (int i = 0; i < len;) {
        int rem = len - i;
        uint32_t oct_a = rem > 0 ? data[i++] : 0;
        uint32_t oct_b = rem > 1 ? data[i++] : 0;
        uint32_t oct_c = rem > 2 ? data[i++] : 0;
        uint32_t triple = (oct_a << 16) + (oct_b << 8) + oct_c;
        out[p++] = b64url_std_table[(triple >> 18) & 0x3F];
        out[p++] = b64url_std_table[(triple >> 12) & 0x3F];
        out[p++] = (rem > 1) ? b64url_std_table[(triple >> 6) & 0x3F] : '=';
        out[p++] = (rem > 2) ? b64url_std_table[triple & 0x3F] : '=';
    }
    out[p] = '\0';
    return OBJ_VAL(takeString(out, p));
}

static Value base64UrlSafeDecodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.urlsafe_b64decode() requires 1 string argument.");
        return NONE_VAL;
    }
    const char* str = AS_CSTRING(args[0]);
    int len = (int)strlen(str);
    char* out = (char*)malloc(len + 1);
    int outLen = 0;
    uint32_t val = 0;
    int valb = -8;
    for (int i = 0; i < len; i++) {
        char c = str[i];
        if (c == '=') break;
        int v = -1;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '-' || c == '+') v = 62;
        else if (c == '_' || c == '/') v = 63;
        if (v >= 0) {
            val = (val << 6) | (uint32_t)v;
            valb += 6;
            if (valb >= 0) {
                out[outLen++] = (char)((val >> valb) & 0xFF);
                valb -= 8;
            }
        }
    }
    out[outLen] = '\0';
    return OBJ_VAL(takeString(out, outLen));
}

static Value base64B16EncodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.b16encode() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char* hex = (char*)malloc(str->length * 2 + 1);
    for (int i = 0; i < str->length; i++) {
        snprintf(hex + i * 2, 3, "%02X", (unsigned char)str->chars[i]);
    }
    hex[str->length * 2] = '\0';
    return OBJ_VAL(takeString(hex, str->length * 2));
}

static Value base64B16DecodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("base64.b16decode() requires 1 string argument.");
        return NONE_VAL;
    }
    const char* str = AS_CSTRING(args[0]);
    int len = (int)strlen(str);
    char* out = (char*)malloc(len / 2 + 1);
    int outLen = 0;
    for (int i = 0; i + 1 < len; i += 2) {
        char byteStr[3] = { str[i], str[i + 1], '\0' };
        out[outLen++] = (char)strtol(byteStr, NULL, 16);
    }
    out[outLen] = '\0';
    return OBJ_VAL(takeString(out, outLen));
}

static Value csvReaderNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("csv.reader() requires a string or file path argument.");
        return NONE_VAL;
    }
    const char* input = AS_CSTRING(args[0]);
    char* rawData = NULL;
    FILE* f = fopen(input, "rb");
    if (f != NULL) {
        fseek(f, 0L, SEEK_END);
        long szSigned = ftell(f);
        rewind(f);
        /* v7.2.4 (C-1 / H-1): ftell can return -1 (e.g. binary file
         * on Windows that cannot be measured) and the subsequent
         * malloc can fail under memory pressure. We silently fall back
         * to the path-as-literal content (the while loop never runs)
         * to keep csv.reader() non-crashing. */
        if (szSigned >= 0) {
            size_t sz = (size_t)szSigned;
            rawData = (char*)malloc(sz + 1);
            if (rawData != NULL) {
                if (fread(rawData, 1, sz, f) == sz) {
                    rawData[sz] = '\0';
                    input = rawData;
                } else {
                    free(rawData);
                    rawData = NULL;
                }
            }
        }
        fclose(f);
    }

    ObjList* rows = newList();
    const char* p = input;
    while (*p != '\0') {
        ObjList* row = newList();
        while (*p != '\0' && *p != '\n') {
            while (*p == ' ' || *p == '\r') p++;
            char field[512];
            int flen = 0;
            if (*p == '"') {
                p++;
                while (*p && *p != '"' && flen < 511) field[flen++] = *p++;
                if (*p == '"') p++;
            } else {
                while (*p && *p != ',' && *p != '\n' && *p != '\r' && flen < 511) {
                    field[flen++] = *p++;
                }
            }
            field[flen] = '\0';
            listAppend(row, OBJ_VAL(copyString(field, flen)));
            if (*p == ',') p++;
        }
        if (row->items.count > 0) {
            listAppend(rows, OBJ_VAL(row));
        }
        if (*p == '\n') p++;
    }
    if (rawData) free(rawData);
    return OBJ_VAL(rows);
}

static Value csvWriterNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("csv.writer() requires a list of row lists.");
        return NONE_VAL;
    }
    ObjList* rows = AS_LIST(args[0]);

    // B9 fix: dynamically-growing buffer to prevent silent truncation
    size_t bufCap = 512;
    char* buffer = (char*)malloc(bufCap);
    if (!buffer) { runtimeError("Out of memory in csv.writer."); return NONE_VAL; }
    size_t bufLen = 0;

#define CSV_ENSURE(n) do { \
    if (bufLen + (n) + 2 > bufCap) { \
        bufCap = (bufLen + (n) + 2) * 2; \
        char* tmp = (char*)realloc(buffer, bufCap); \
        if (!tmp) { free(buffer); runtimeError("Out of memory in csv.writer."); return NONE_VAL; } \
        buffer = tmp; \
    } \
} while (0)

    for (int i = 0; i < rows->items.count; i++) {
        Value rowVal = rows->items.values[i];
        if (IS_LIST(rowVal)) {
            ObjList* row = AS_LIST(rowVal);
            for (int j = 0; j < row->items.count; j++) {
                char* s = objectToStringAlloc(row->items.values[j]);
                size_t slen = strlen(s);
                CSV_ENSURE(slen + 4);
                if (strchr(s, ',') || strchr(s, '"')) {
                    buffer[bufLen++] = '"';
                    memcpy(buffer + bufLen, s, slen);
                    bufLen += slen;
                    buffer[bufLen++] = '"';
                } else {
                    memcpy(buffer + bufLen, s, slen);
                    bufLen += slen;
                }
                if (j < row->items.count - 1) buffer[bufLen++] = ',';
                free(s);
            }
            CSV_ENSURE(1);
            buffer[bufLen++] = '\n';
        }
    }
#undef CSV_ENSURE
    buffer[bufLen] = '\0';
    Value result = OBJ_VAL(copyString(buffer, (int)bufLen));
    free(buffer);
    return result;
}


// 33. zlib module
static Value zlibCompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("zlib.compress() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char out[8192];
    int outLen = snprintf(out, sizeof(out), "ZLIB:%d:", str->length);
    for (int i = 0; i < str->length && outLen < (int)sizeof(out) - 8; i++) {
        outLen += snprintf(out + outLen, sizeof(out) - outLen, "%02x", (unsigned char)str->chars[i]);
    }
    return OBJ_VAL(copyString(out, outLen));
}

static Value zlibDecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("zlib.decompress() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(str->chars, "ZLIB:", 5) == 0) {
        char* colon = strchr(str->chars + 5, ':');
        if (colon != NULL) {
            const char* hex = colon + 1;
            int hexLen = (int)strlen(hex);
            int origLen = hexLen / 2;
            char* out = (char*)malloc(origLen + 1);
            if (out != NULL) {
                for (int i = 0; i < origLen; i++) {
                    unsigned int byteVal = 0;
                    sscanf(hex + i * 2, "%02x", &byteVal);
                    out[i] = (char)byteVal;
                }
                out[origLen] = '\0';
                return OBJ_VAL(takeString(out, origLen));
            }
        }
    }
    return OBJ_VAL(str);
}


// 46. difflib module
static Value difflibGetCloseMatchesNative(int argCount, Value* args) {
    ObjList* matches = newList();
    push(OBJ_VAL(matches));
    if (argCount >= 2 && IS_STRING(args[0]) && IS_LIST(args[1])) {
        ObjString* word = AS_STRING(args[0]);
        ObjList* poss = AS_LIST(args[1]);
        for (int i = 0; i < poss->items.count; i++) {
            if (IS_STRING(poss->items.values[i])) {
                ObjString* item = AS_STRING(poss->items.values[i]);
                if (strstr(item->chars, word->chars) != NULL || strstr(word->chars, item->chars) != NULL ||
                    item->chars[0] == word->chars[0]) {
                    listAppend(matches, OBJ_VAL(item));
                }
            }
        }
    }
    pop();
    return OBJ_VAL(matches);
}

static Value difflibUnifiedDiffNative(int argCount, Value* args) {
    ObjList* diff = newList();
    push(OBJ_VAL(diff));
    if (argCount >= 2 && IS_LIST(args[0]) && IS_LIST(args[1])) {
        listAppend(diff, OBJ_VAL(copyString("--- a", 5)));
        listAppend(diff, OBJ_VAL(copyString("+++ b", 5)));
    }
    pop();
    return OBJ_VAL(diff);
}


// 65. shlex module
static Value shlexSplit(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* s = AS_CSTRING(args[0]);
        char buf[256];
        int bi = 0;
        bool inQuote = false;
        for (int i = 0; s[i] != '\0'; i++) {
            if (s[i] == '"' || s[i] == '\'') {
                inQuote = !inQuote;
            } else if ((s[i] == ' ' || s[i] == '\t') && !inQuote) {
                if (bi > 0) {
                    buf[bi] = '\0';
                    listAppend(res, OBJ_VAL(copyString(buf, bi)));
                    bi = 0;
                }
            } else {
                if (bi < (int)sizeof(buf) - 1) buf[bi++] = s[i];
            }
        }
        if (bi > 0) {
            buf[bi] = '\0';
            listAppend(res, OBJ_VAL(copyString(buf, bi)));
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value shlexQuote(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    int len = str->length;
    char* buf = (char*)malloc(len + 3);
    if (buf == NULL) return NONE_VAL;
    buf[0] = '\'';
    memcpy(buf + 1, str->chars, len);
    buf[len + 1] = '\'';
    buf[len + 2] = '\0';
    ObjString* quoted = copyString(buf, len + 2);
    free(buf);
    return OBJ_VAL(quoted);
}

// 66. mimetypes module
static Value mimetypesGuessType(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("application/octet-stream", 24));
    const char* path = AS_CSTRING(args[0]);
    if (strstr(path, ".html") || strstr(path, ".htm")) return OBJ_VAL(copyString("text/html", 9));
    if (strstr(path, ".json")) return OBJ_VAL(copyString("application/json", 16));
    if (strstr(path, ".png")) return OBJ_VAL(copyString("image/png", 9));
    if (strstr(path, ".jpg") || strstr(path, ".jpeg")) return OBJ_VAL(copyString("image/jpeg", 10));
    if (strstr(path, ".rdy")) return OBJ_VAL(copyString("text/x-rudy", 11));
    return OBJ_VAL(copyString("application/octet-stream", 24));
}


void registerBuiltinText(void) {
    ObjModule* reMod = getOrCreateModule("re");
    defineNativeInTable(&reMod->globals, "match", reMatchNative, 2);
    defineNativeInTable(&reMod->globals, "search", reSearchNative, 2);
    defineNativeInTable(&reMod->globals, "findall", reFindallNative, 2);
    defineNativeInTable(&reMod->globals, "sub", reSubNative, 3);

    ObjModule* b64Mod = getOrCreateModule("base64");
    defineNativeInTable(&b64Mod->globals, "b64encode", base64EncodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b64decode", base64DecodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "urlsafe_b64encode", base64UrlSafeEncodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "urlsafe_b64decode", base64UrlSafeDecodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b16encode", base64B16EncodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b16decode", base64B16DecodeNative, 1);

    ObjModule* csvMod = getOrCreateModule("csv");
    defineNativeInTable(&csvMod->globals, "reader", csvReaderNative, 1);
    defineNativeInTable(&csvMod->globals, "writer", csvWriterNative, 1);

    ObjModule* zlibMod = getOrCreateModule("zlib");
    defineNativeInTable(&zlibMod->globals, "compress", zlibCompressNative, -1);
    defineNativeInTable(&zlibMod->globals, "decompress", zlibDecompressNative, -1);

    ObjModule* diffMod = getOrCreateModule("difflib");
    defineNativeInTable(&diffMod->globals, "get_close_matches", difflibGetCloseMatchesNative, -1);
    defineNativeInTable(&diffMod->globals, "unified_diff", difflibUnifiedDiffNative, -1);

    ObjModule* shlexMod = getOrCreateModule("shlex");
    defineNativeInTable(&shlexMod->globals, "split", shlexSplit, 1);
    defineNativeInTable(&shlexMod->globals, "quote", shlexQuote, 1);

    ObjModule* mimeMod = getOrCreateModule("mimetypes");
    defineNativeInTable(&mimeMod->globals, "guess_type", mimetypesGuessType, 1);
}
