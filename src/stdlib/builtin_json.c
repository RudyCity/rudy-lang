#include "rudy/stdlib/builtin_internal.h"
// ==========================================
// 3. Standard JSON Module
// ==========================================

typedef struct {
    char* data;
    size_t len;
    size_t cap;
    char localBuf[512];
} FastJsonBuffer;

static inline void fastJsonInit(FastJsonBuffer* b, size_t initialCap) {
    if (initialCap <= sizeof(b->localBuf)) {
        b->data = b->localBuf;
        b->cap = sizeof(b->localBuf);
    } else {
        b->data = (char*)malloc(initialCap);
        b->cap = initialCap;
    }
    b->len = 0;
}

static inline void fastJsonFree(FastJsonBuffer* b) {
    if (b->data && b->data != b->localBuf) {
        free(b->data);
    }
}

static inline void fastJsonAppend(FastJsonBuffer* b, const char* str, size_t len) {
    if (b->len + len + 1 > b->cap) {
        b->cap = (b->len + len + 1) * 2 + 128;
        if (b->data == b->localBuf) {
            char* tmp = (char*)malloc(b->cap);
            if (tmp) {
                memcpy(tmp, b->localBuf, b->len);
                b->data = tmp;
            }
        } else {
            char* tmp = (char*)realloc(b->data, b->cap);
            if (tmp) b->data = tmp;
        }
    }
    if (b->data) {
        memcpy(b->data + b->len, str, len);
        b->len += len;
    }
}

static inline void fastJsonAppendChar(FastJsonBuffer* b, char c) {
    if (b->len + 1 >= b->cap) {
        b->cap = b->cap * 2 + 128;
        if (b->data == b->localBuf) {
            char* tmp = (char*)malloc(b->cap);
            if (tmp) {
                memcpy(tmp, b->localBuf, b->len);
                b->data = tmp;
            }
        } else {
            char* tmp = (char*)realloc(b->data, b->cap);
            if (tmp) b->data = tmp;
        }
    }
    if (b->data) {
        b->data[b->len++] = c;
    }
}

#define MAX_JSON_DEPTH 64

static void jsonStringifyRecursive(FastJsonBuffer* b, Value val, int depth) {
    if (depth > MAX_JSON_DEPTH) {
        fastJsonAppend(b, "\"[Truncated]\"", 13);
        return;
    }
    if (IS_NONE(val)) {
        fastJsonAppend(b, "null", 4);
    } else if (IS_BOOL(val)) {
        if (AS_BOOL(val)) fastJsonAppend(b, "true", 4);
        else fastJsonAppend(b, "false", 5);
    } else if (IS_INT(val)) {
        char buf[32];
        int len = snprintf(buf, sizeof(buf), "%lld", (long long)AS_INT(val));
        fastJsonAppend(b, buf, (size_t)len);
    } else if (IS_FLOAT(val)) {
        char buf[32];
        int len = sprintf(buf, "%.14g", AS_FLOAT(val));
        fastJsonAppend(b, buf, len);
    } else if (IS_STRING(val)) {
        ObjString* s = AS_STRING(val);
        fastJsonAppendChar(b, '"');
        int chunkStart = 0;
        for (int i = 0; i < s->length; i++) {
            char c = objStringChars(s)[i];
            if (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t') {
                if (i > chunkStart) {
                    fastJsonAppend(b, objStringChars(s) + chunkStart, (size_t)(i - chunkStart));
                }
                if (c == '"') fastJsonAppend(b, "\\\"", 2);
                else if (c == '\\') fastJsonAppend(b, "\\\\", 2);
                else if (c == '\n') fastJsonAppend(b, "\\n", 2);
                else if (c == '\r') fastJsonAppend(b, "\\r", 2);
                else if (c == '\t') fastJsonAppend(b, "\\t", 2);
                chunkStart = i + 1;
            }
        }
        if (s->length > chunkStart) {
            fastJsonAppend(b, objStringChars(s) + chunkStart, (size_t)(s->length - chunkStart));
        }
        fastJsonAppendChar(b, '"');
    } else if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        fastJsonAppendChar(b, '[');
        for (int i = 0; i < list->items.count; i++) {
            if (i > 0) fastJsonAppend(b, ", ", 2);
            jsonStringifyRecursive(b, list->items.values[i], depth + 1);
        }
        fastJsonAppendChar(b, ']');
    } else if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        fastJsonAppendChar(b, '{');
        int printed = 0;
        for (int i = 0; i < dict->capacity; i++) {
            if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                if (printed > 0) fastJsonAppend(b, ", ", 2);
                Value k = dict->entries[i].key;
                if (IS_STRING(k)) {
                    jsonStringifyRecursive(b, k, depth + 1);
                } else {
                    fastJsonAppendChar(b, '"');
                    char* kStr = valueToStringAlloc(k);
                    if (kStr) {
                        fastJsonAppend(b, kStr, strlen(kStr));
                        free(kStr);
                    }
                    fastJsonAppendChar(b, '"');
                }
                fastJsonAppend(b, ": ", 2);
                jsonStringifyRecursive(b, dict->entries[i].value, depth + 1);
                printed++;
            }
        }
        fastJsonAppendChar(b, '}');
    } else {
        fastJsonAppend(b, "null", 4);
    }
}


static void jsonStringifyRecursiveIndent(FastJsonBuffer* b, Value val, int depth, int indent) {
    if (depth > MAX_JSON_DEPTH) {
        fastJsonAppend(b, "\"[Truncated]\"", 13);
        return;
    }
    if (IS_NONE(val)) {
        fastJsonAppend(b, "null", 4);
    } else if (IS_BOOL(val)) {
        if (AS_BOOL(val)) fastJsonAppend(b, "true", 4);
        else fastJsonAppend(b, "false", 5);
    } else if (IS_INT(val)) {
        char buf[32];
        int len = sprintf(buf, "%lld", (long long)AS_INT(val));
        fastJsonAppend(b, buf, len);
    } else if (IS_FLOAT(val)) {
        char buf[32];
        int len = sprintf(buf, "%.14g", AS_FLOAT(val));
        fastJsonAppend(b, buf, len);
    } else if (IS_STRING(val)) {
        ObjString* s = AS_STRING(val);
        fastJsonAppendChar(b, '"');
        for (int i = 0; i < s->length; i++) {
            if (objStringChars(s)[i] == '"' || objStringChars(s)[i] == '\\') fastJsonAppendChar(b, '\\');
            fastJsonAppendChar(b, objStringChars(s)[i]);
        }
        fastJsonAppendChar(b, '"');
    } else if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        if (list->items.count == 0) {
            fastJsonAppend(b, "[]", 2);
            return;
        }
        fastJsonAppend(b, "[\n", 2);
        for (int i = 0; i < list->items.count; i++) {
            for (int k = 0; k < (depth + 1) * indent; k++) fastJsonAppendChar(b, ' ');
            jsonStringifyRecursiveIndent(b, list->items.values[i], depth + 1, indent);
            if (i < list->items.count - 1) fastJsonAppendChar(b, ',');
            fastJsonAppendChar(b, '\n');
        }
        for (int k = 0; k < depth * indent; k++) fastJsonAppendChar(b, ' ');
        fastJsonAppendChar(b, ']');
    } else if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        if (dict->count == 0) {
            fastJsonAppend(b, "{}", 2);
            return;
        }
        fastJsonAppend(b, "{\n", 2);
        int printed = 0;
        for (int i = 0; i < dict->capacity; i++) {
            if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                if (printed > 0) fastJsonAppend(b, ",\n", 2);
                for (int k = 0; k < (depth + 1) * indent; k++) fastJsonAppendChar(b, ' ');
                Value k = dict->entries[i].key;
                if (IS_STRING(k)) {
                    jsonStringifyRecursiveIndent(b, k, depth + 1, indent);
                } else {
                    fastJsonAppendChar(b, '"');
                    char* kStr = valueToStringAlloc(k);
                    if (kStr) { fastJsonAppend(b, kStr, strlen(kStr)); free(kStr); }
                    fastJsonAppendChar(b, '"');
                }
                fastJsonAppend(b, ": ", 2);
                jsonStringifyRecursiveIndent(b, dict->entries[i].value, depth + 1, indent);
                printed++;
            }
        }
        fastJsonAppendChar(b, '\n');
        for (int k = 0; k < depth * indent; k++) fastJsonAppendChar(b, ' ');
        fastJsonAppendChar(b, '}');
    } else {
        fastJsonAppend(b, "null", 4);
    }
}

char* jsonStringifyValueAlloc(Value val) {
    FastJsonBuffer b;
    fastJsonInit(&b, 512);
    jsonStringifyRecursive(&b, val, 0);
    if (b.data == NULL) {
        char* out = (char*)malloc(5);
        if (out) memcpy(out, "null", 5);
        return out;
    }
    b.data[b.len] = '\0';
    if (b.data == b.localBuf) {
        char* out = (char*)malloc(b.len + 1);
        if (out) memcpy(out, b.data, b.len + 1);
        return out;
    }
    return b.data; /* heap buffer: ownership transfers to the caller */
}

static Value jsonDumps(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    FastJsonBuffer b;
    fastJsonInit(&b, 512);
    int indent = (argc >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    if (indent > 0) {
        jsonStringifyRecursiveIndent(&b, args[0], 0, indent);
    } else {
        jsonStringifyRecursive(&b, args[0], 0);
    }
    if (b.data == NULL) {
        return OBJ_VAL(copyString("null", 4));
    }
    b.data[b.len] = '\0';
    ObjString* res = copyString(b.data, (int)b.len);
    fastJsonFree(&b);
    return OBJ_VAL(res);
}

static Value jsonDumpFile(int argc, Value* args) {
    if (argc < 2) return BOOL_VAL(false);
    Value jsonStr = jsonDumps(1, &args[0]);
    if (!IS_STRING(jsonStr)) return BOOL_VAL(false);
    ObjString* s = AS_STRING(jsonStr);

    if (IS_FILE(args[1])) {
        ObjFile* file = AS_FILE(args[1]);
        if (!file->isOpen || !file->handle) return BOOL_VAL(false);
        fwrite(objStringChars(s), 1, s->length, file->handle);
        fflush(file->handle);
        return BOOL_VAL(true);
    } else if (IS_STRING(args[1])) {
        FILE* f = fopen(AS_CSTRING(args[1]), "w");
        if (!f) return BOOL_VAL(false);
        fwrite(objStringChars(s), 1, s->length, f);
        fclose(f);
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

// Simple recursive-descent JSON parser
typedef struct {
    const char* src;
    int pos;
    int len;
} JsonParser;

static inline void jsonSkipWhitespace(JsonParser* p) {
    while (p->pos < p->len && (unsigned char)p->src[p->pos] <= ' ') p->pos++;
}

static Value jsonParseValue(JsonParser* p);

static Value jsonParseString(JsonParser* p) {
    char quote = p->src[p->pos];
    p->pos++; // skip opening quote
    int start = p->pos;
    bool hasEscape = false;
    while (p->pos < p->len && p->src[p->pos] != quote) {
        if (p->src[p->pos] == '\\' && p->pos + 1 < p->len) {
            hasEscape = true;
            p->pos++;
        }
        p->pos++;
    }
    int strLen = p->pos - start;
    if (!hasEscape) {
        if (p->pos < p->len && p->src[p->pos] == quote) p->pos++; // skip closing quote
        return OBJ_VAL(copyString(p->src + start, strLen));
    }
    char* buf = (char*)malloc(strLen + 1);
    if (!buf) {
        if (p->pos < p->len && p->src[p->pos] == quote) p->pos++;
        return OBJ_VAL(copyString(p->src + start, strLen));
    }
    int outIdx = 0;
    for (int i = start; i < p->pos; i++) {
        if (p->src[i] == '\\' && i + 1 < p->pos) {
            i++;
            switch (p->src[i]) {
                case '"': buf[outIdx++] = '"'; break;
                case '\\': buf[outIdx++] = '\\'; break;
                case '/': buf[outIdx++] = '/'; break;
                case 'b': buf[outIdx++] = '\b'; break;
                case 'f': buf[outIdx++] = '\f'; break;
                case 'n': buf[outIdx++] = '\n'; break;
                case 'r': buf[outIdx++] = '\r'; break;
                case 't': buf[outIdx++] = '\t'; break;
                default: buf[outIdx++] = p->src[i]; break;
            }
        } else {
            buf[outIdx++] = p->src[i];
        }
    }
    if (p->pos < p->len && p->src[p->pos] == quote) p->pos++;
    Value res = OBJ_VAL(copyString(buf, outIdx));
    free(buf);
    return res;
}

static Value jsonParseNumber(JsonParser* p) {
    int start = p->pos;
    bool isFloat = false;
    if (p->pos < p->len && (p->src[p->pos] == '-' || p->src[p->pos] == '+')) p->pos++;
    while (p->pos < p->len) {
        char ch = p->src[p->pos];
        if (isdigit((unsigned char)ch)) {
            p->pos++;
        } else if (ch == '.') {
            isFloat = true;
            p->pos++;
        } else if (ch == 'e' || ch == 'E') {
            isFloat = true;
            p->pos++;
            if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) {
                p->pos++;
            }
        } else {
            break;
        }
    }
    int len = p->pos - start;
    if (!isFloat && len < 18) {
        int64_t val = 0;
        int i = start;
        bool neg = false;
        if (p->src[i] == '-') { neg = true; i++; }
        else if (p->src[i] == '+') { i++; }
        for (; i < p->pos; i++) {
            val = val * 10 + (p->src[i] - '0');
        }
        return INT_VAL(neg ? -val : val);
    }
    char buf[128];
    char* b = buf;
    if (len >= 127) {
        b = (char*)malloc(len + 1);
        if (!b) return FLOAT_VAL(0.0);
    }
    memcpy(b, p->src + start, len);
    b[len] = '\0';
    Value res;
    if (isFloat) res = FLOAT_VAL(strtod(b, NULL));
    else res = INT_VAL(strtoll(b, NULL, 10));
    if (b != buf) free(b);
    return res;
}

static Value jsonParseList(JsonParser* p) {
    p->pos++; // skip '['
    ObjList* list = newList();
    push(OBJ_VAL(list));

    jsonSkipWhitespace(p);
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        pop();
        return OBJ_VAL(list);
    }

    for (;;) {
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
            break;
        }
        Value val = jsonParseValue(p);
        push(val);
        listAppend(list, val);
        pop();
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
        } else if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
            break;
        } else {
            break;
        }
    }
    pop();
    return OBJ_VAL(list);
}

static Value jsonParseDict(JsonParser* p) {
    p->pos++; // skip '{'
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    jsonSkipWhitespace(p);
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        pop();
        return OBJ_VAL(dict);
    }

    for (;;) {
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            break;
        }
        if (p->pos >= p->len || (p->src[p->pos] != '"' && p->src[p->pos] != '\'')) break;
        Value key = jsonParseString(p);
        push(key);
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == ':') p->pos++;
        jsonSkipWhitespace(p);
        Value val = jsonParseValue(p);
        push(val);
        dictSet(dict, key, val);
        pop();
        pop();
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == ',') {
            p->pos++;
        } else if (p->pos < p->len && p->src[p->pos] == '}') {
            p->pos++;
            break;
        } else {
            break;
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value jsonParseValue(JsonParser* p) {
    jsonSkipWhitespace(p);
    if (p->pos >= p->len) return NONE_VAL;
    char c = p->src[p->pos];
    if (c == '"' || c == '\'') return jsonParseString(p);
    if (c == '[') return jsonParseList(p);
    if (c == '{') return jsonParseDict(p);
    if (isdigit((unsigned char)c) || c == '-' || c == '+') return jsonParseNumber(p);
    if (strncmp(p->src + p->pos, "true", 4) == 0 || strncmp(p->src + p->pos, "True", 4) == 0) { p->pos += 4; return BOOL_VAL(true); }
    if (strncmp(p->src + p->pos, "false", 5) == 0 || strncmp(p->src + p->pos, "False", 5) == 0) { p->pos += 5; return BOOL_VAL(false); }
    if (strncmp(p->src + p->pos, "null", 4) == 0 || strncmp(p->src + p->pos, "None", 4) == 0) { p->pos += 4; return NONE_VAL; }
    return NONE_VAL;
}

Value jsonLoads(int argc, Value* args) {
    if (argc < 1 || (!IS_STRING(args[0]) && !IS_BYTES(args[0]) && !IS_BYTEARRAY(args[0]))) {
        runtimeError("json.loads() requires 1 string/bytes argument.");
        return NONE_VAL;
    }
    /* CPython accepts bytes-like input. The parser uses strncmp() lookahead, so
       copy the buffer into a NUL-terminated scratch string rather than pointing
       it at a bytes object (whose backing store has no terminator). */
    JsonParser parser;
    char* scratch = NULL;
    if (IS_STRING(args[0])) {
        ObjString* str = AS_STRING(args[0]);
        parser.src = objStringChars(str);
        parser.pos = 0;
        parser.len = str->length;
    } else {
        const uint8_t* raw = NULL;
        int rawLen = 0;
        if (IS_BYTES(args[0])) {
            ObjBytes* b = AS_BYTES(args[0]);
            raw = b->bytes;
            rawLen = b->length;
        } else {
            ObjByteArray* b = AS_BYTEARRAY(args[0]);
            raw = b->bytes;
            rawLen = b->count;
        }
        scratch = (char*)malloc((size_t)rawLen + 1);
        if (scratch == NULL) {
            runtimeError("json.loads() cannot allocate a parse buffer.");
            return NONE_VAL;
        }
        if (rawLen > 0) memcpy(scratch, raw, (size_t)rawLen);
        scratch[rawLen] = '\0';
        parser.src = scratch;
        parser.pos = 0;
        parser.len = rawLen;
    }
    Value result = jsonParseValue(&parser);
    free(scratch);
    return result;
}


static Value jsonLoadFile(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    char* buf = NULL;
    size_t readBytes = 0;

    if (IS_FILE(args[0])) {
        ObjFile* file = AS_FILE(args[0]);
        if (!file->isOpen || !file->handle) return NONE_VAL;
        long cur = ftell(file->handle);
        fseek(file->handle, 0, SEEK_END);
        long size = ftell(file->handle) - cur;
        fseek(file->handle, cur, SEEK_SET);
        if (size <= 0) return NONE_VAL;
        buf = (char*)malloc(size + 1);
        if (!buf) return NONE_VAL;
        readBytes = fread(buf, 1, size, file->handle);
        buf[readBytes] = '\0';
    } else if (IS_STRING(args[0])) {
        FILE* f = fopen(AS_CSTRING(args[0]), "rb");
        if (!f) return NONE_VAL;
        fseek(f, 0, SEEK_END);
        long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (size <= 0) { fclose(f); return NONE_VAL; }
        buf = (char*)malloc(size + 1);
        if (!buf) { fclose(f); return NONE_VAL; }
        readBytes = fread(buf, 1, size, f);
        buf[readBytes] = '\0';
        fclose(f);
    } else {
        return NONE_VAL;
    }

    JsonParser parser = { .src = buf, .pos = 0, .len = (int)readBytes };
    Value res = jsonParseValue(&parser);
    free(buf);
    return res;
}


extern Value builtinBytes(int argCount, Value* args);
static Value pickleDumps(int argCount, Value* args) {
    Value jsonStr = jsonDumps(argCount, args);
    if (!IS_STRING(jsonStr)) return NONE_VAL;
    Value bytesArgs[1] = { jsonStr };
    return builtinBytes(1, bytesArgs);
}

static Value pickleLoads(int argCount, Value* args) {
    if (argCount < 1 || !IS_BYTES(args[0])) {
        runtimeError("pickle.loads() requires bytes argument.");
        return NONE_VAL;
    }
    ObjBytes* b = AS_BYTES(args[0]);
    ObjString* str = copyString((const char*)b->bytes, b->length);
    push(OBJ_VAL(str));
    Value jsonArgs[1] = { OBJ_VAL(str) };
    Value res = jsonLoads(1, jsonArgs);
    pop();
    return res;
}

void registerBuiltinJson(void) {
    ObjModule* jsonMod = getOrCreateModule("json");
    defineNativeInTable(&jsonMod->globals, "dumps", jsonDumps, -1);
    defineNativeInTable(&jsonMod->globals, "loads", jsonLoads, 1);

    ObjModule* pickleMod = getOrCreateModule("pickle");
    defineNativeInTable(&pickleMod->globals, "dumps", pickleDumps, -1);
    defineNativeInTable(&pickleMod->globals, "loads", pickleLoads, -1);

    defineNativeInTable(&jsonMod->globals, "dump", jsonDumpFile, 2);
    defineNativeInTable(&jsonMod->globals, "load", jsonLoadFile, 1);
}
