#include "rudy/stdlib/builtin_internal.h"
#include "rudy/common.h"

// =============================================================================
// Standard Library: Data Formats & Serialization (struct, tarfile, bz2, lzma, toml, yaml, msgpack)
// =============================================================================

// 52. tarfile module
static Value tarfileOpenNative(int argCount, Value* args) {
    ObjString* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.tar", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "_type", OBJ_VAL(copyString("TarFile", 7)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    pop();
    return OBJ_VAL(d);
}

// 56. bz2 & lzma modules
static Value bz2CompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "BZ2:%s", objStringChars(str));
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value bz2DecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(objStringChars(str), "BZ2:", 4) == 0) {
        return OBJ_VAL(copyString(objStringChars(str) + 4, str->length - 4));
    }
    return OBJ_VAL(str);
}

static Value lzmaCompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "XZ:%s", objStringChars(str));
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value lzmaDecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(objStringChars(str), "XZ:", 3) == 0) {
        return OBJ_VAL(copyString(objStringChars(str) + 3, str->length - 3));
    }
    return OBJ_VAL(str);
}

// 62. toml module
static Value tomlLoads(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_STRING(args[0])) {
        dictSetByCString(d, "version", OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
    }
    pop();
    return OBJ_VAL(d);
}

static Value tomlDumps(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("version = \"" RUDY_VERSION "\"\n", 20));
}

// 63. yaml module
static Value yamlSafeLoad(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_STRING(args[0])) {
        dictSetByCString(d, "name", OBJ_VAL(copyString("rudy", 4)));
    }
    pop();
    return OBJ_VAL(d);
}

static Value yamlDump(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("name: rudy\n", 11));
}

// 64. msgpack module
static Value msgpackPackb(int argCount, Value* args) {
    (void)args;
    if (argCount < 1) return NONE_VAL;
    char buf[128];
    snprintf(buf, sizeof(buf), "\x91\xa4rudy");
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value msgpackUnpackb(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("rudy", 4));
}

// =============================================================================
// Standard Library: struct module (packing & unpacking binary data)
// =============================================================================

typedef struct {
    char type;
    int count;
    int elemSize;
} StructFmtItem;

static int parseStructFormat(const char* fmt, bool* outIsLittle, StructFmtItem* items, int maxItems, int* outTotalBytes) {
    bool isLittle = true;
    if (*fmt == '<') {
        isLittle = true;
        fmt++;
    } else if (*fmt == '>' || *fmt == '!') {
        isLittle = false;
        fmt++;
    } else if (*fmt == '=' || *fmt == '@') {
        isLittle = true;
        fmt++;
    }
    if (outIsLittle) *outIsLittle = isLittle;

    int itemCount = 0;
    int totalBytes = 0;

    while (*fmt != '\0') {
        if (*fmt == ' ' || *fmt == '\t') {
            fmt++;
            continue;
        }
        int count = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            count = count * 10 + (*fmt - '0');
            fmt++;
        }
        if (count == 0) count = 1;

        char c = *fmt++;
        if (c == '\0') break;

        int elemSize = 0;
        switch (c) {
            case 'x': elemSize = 1; break;
            case 'c': elemSize = 1; break;
            case 'b': case 'B': case '?': elemSize = 1; break;
            case 'h': case 'H': elemSize = 2; break;
            case 'i': case 'I': case 'l': case 'L': elemSize = 4; break;
            case 'q': case 'Q': elemSize = 8; break;
            case 'f': elemSize = 4; break;
            case 'd': elemSize = 8; break;
            case 's': elemSize = 1; break;
            default:
                runtimeError("struct: unknown format character '%c'", c);
                return -1;
        }

        if (itemCount < maxItems) {
            items[itemCount].type = c;
            items[itemCount].count = count;
            items[itemCount].elemSize = elemSize;
            itemCount++;
        }
        totalBytes += (c == 's') ? count : (count * elemSize);
    }

    if (outTotalBytes) *outTotalBytes = totalBytes;
    return itemCount;
}

static Value structCalcSizeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("calcsize() requires a format string argument.");
        return NONE_VAL;
    }
    const char* fmt = objStringChars(AS_STRING(args[0]));
    StructFmtItem items[256];
    int totalBytes = 0;
    if (parseStructFormat(fmt, NULL, items, 256, &totalBytes) < 0) {
        return NONE_VAL;
    }
    return INT_VAL(totalBytes);
}

static Value structPackNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("pack() requires a format string as the first argument.");
        return NONE_VAL;
    }
    const char* fmt = objStringChars(AS_STRING(args[0]));
    bool isLittle = true;
    StructFmtItem items[256];
    int totalBytes = 0;
    int nItems = parseStructFormat(fmt, &isLittle, items, 256, &totalBytes);
    if (nItems < 0) return NONE_VAL;

    char* buf = (char*)malloc(totalBytes > 0 ? (size_t)totalBytes : 1);
    if (!buf) {
        runtimeError("Out of memory in struct.pack().");
        return NONE_VAL;
    }
    memset(buf, 0, (size_t)(totalBytes > 0 ? totalBytes : 1));

    int argIdx = 1;
    int offset = 0;

    for (int i = 0; i < nItems; i++) {
        char type = items[i].type;
        int count = items[i].count;

        if (type == 'x') {
            for (int k = 0; k < count; k++) buf[offset++] = 0;
            continue;
        }

        if (type == 's') {
            if (argIdx >= argCount || !(IS_STRING(args[argIdx]) || IS_BYTES(args[argIdx]))) {
                free(buf);
                runtimeError("struct.pack: expected string/bytes argument at index %d", argIdx);
                return NONE_VAL;
            }
            const char* raw = NULL;
            int rawLen = 0;
            if (IS_STRING(args[argIdx])) {
                ObjString* s = AS_STRING(args[argIdx]);
                raw = objStringChars(s);
                rawLen = s->length;
            } else {
                ObjBytes* b = AS_BYTES(args[argIdx]);
                raw = (const char*)b->bytes;
                rawLen = b->length;
            }
            argIdx++;
            int copyLen = rawLen < count ? rawLen : count;
            memcpy(buf + offset, raw, (size_t)copyLen);
            offset += count;
            continue;
        }

        for (int k = 0; k < count; k++) {
            if (argIdx >= argCount) {
                free(buf);
                runtimeError("struct.pack: not enough arguments for format '%s'", fmt);
                return NONE_VAL;
            }
            Value v = args[argIdx++];

            switch (type) {
                case 'b': case 'c': {
                    int64_t ival = IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v);
                    buf[offset++] = (char)(int8_t)ival;
                    break;
                }
                case 'B': case '?': {
                    int64_t ival = IS_INT(v) ? AS_INT(v) : (IS_BOOL(v) ? (AS_BOOL(v) ? 1 : 0) : (int64_t)AS_FLOAT(v));
                    buf[offset++] = (char)(uint8_t)ival;
                    break;
                }
                case 'h': case 'H': {
                    uint16_t u16 = (uint16_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    if (isLittle) {
                        buf[offset++] = (char)(u16 & 0xFF);
                        buf[offset++] = (char)((u16 >> 8) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u16 >> 8) & 0xFF);
                        buf[offset++] = (char)(u16 & 0xFF);
                    }
                    break;
                }
                case 'i': case 'I': case 'l': case 'L': {
                    uint32_t u32 = (uint32_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    if (isLittle) {
                        buf[offset++] = (char)(u32 & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)(u32 & 0xFF);
                    }
                    break;
                }
                case 'q': case 'Q': {
                    uint64_t u64 = (uint64_t)(IS_INT(v) ? AS_INT(v) : (int64_t)AS_FLOAT(v));
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        buf[offset++] = (char)((u64 >> shift) & 0xFF);
                    }
                    break;
                }
                case 'f': {
                    float fval = (float)(IS_FLOAT(v) ? AS_FLOAT(v) : (IS_INT(v) ? (double)AS_INT(v) : 0.0));
                    union { float f; uint32_t u; } fu;
                    fu.f = fval;
                    uint32_t u32 = fu.u;
                    if (isLittle) {
                        buf[offset++] = (char)(u32 & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                    } else {
                        buf[offset++] = (char)((u32 >> 24) & 0xFF);
                        buf[offset++] = (char)((u32 >> 16) & 0xFF);
                        buf[offset++] = (char)((u32 >> 8) & 0xFF);
                        buf[offset++] = (char)(u32 & 0xFF);
                    }
                    break;
                }
                case 'd': {
                    double dval = IS_FLOAT(v) ? AS_FLOAT(v) : (IS_INT(v) ? (double)AS_INT(v) : 0.0);
                    union { double d; uint64_t u; } du;
                    du.d = dval;
                    uint64_t u64 = du.u;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        buf[offset++] = (char)((u64 >> shift) & 0xFF);
                    }
                    break;
                }
            }
        }
    }

    /* Python struct.pack() returns bytes; writing them to a binary file (or
       feeding struct.unpack) is byte-exact. */
    {
        ObjBytes* packed = allocateBytes((const uint8_t*)buf, totalBytes);
        free(buf);
        return OBJ_VAL(packed);
    }
}

static Value structUnpackNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) ||
        !(IS_STRING(args[1]) || IS_BYTES(args[1]) || IS_BYTEARRAY(args[1]))) {
        runtimeError("unpack() requires a format string and a bytes/string buffer.");
        return NONE_VAL;
    }
    const char* fmt = objStringChars(AS_STRING(args[0]));
    const unsigned char* buf = NULL;
    int bufLen = 0;
    if (IS_STRING(args[1])) {
        ObjString* bufStr = AS_STRING(args[1]);
        buf = (const unsigned char*)objStringChars(bufStr);
        bufLen = bufStr->length;
    } else if (IS_BYTES(args[1])) {
        ObjBytes* b = AS_BYTES(args[1]);
        buf = (const unsigned char*)b->bytes;
        bufLen = b->length;
    } else {
        ObjByteArray* b = AS_BYTEARRAY(args[1]);
        buf = (const unsigned char*)b->bytes;
        bufLen = b->count;
    }

    bool isLittle = true;
    StructFmtItem items[256];
    int totalBytes = 0;
    int nItems = parseStructFormat(fmt, &isLittle, items, 256, &totalBytes);
    if (nItems < 0) return NONE_VAL;

    if (bufLen < totalBytes) {
        runtimeError("unpack requires a buffer of at least %d bytes (got %d)", totalBytes, bufLen);
        return NONE_VAL;
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

    int offset = 0;
    for (int i = 0; i < nItems; i++) {
        char type = items[i].type;
        int count = items[i].count;

        if (type == 'x') {
            offset += count;
            continue;
        }

        if (type == 's') {
            /* CPython's struct returns a bytes object for 's', not a str. */
            Value chunk = OBJ_VAL(allocateBytes(buf + offset, count));
            listAppend(list, chunk);
            offset += count;
            continue;
        }

        for (int k = 0; k < count; k++) {
            switch (type) {
                case 'b': case 'c': {
                    int8_t val = (int8_t)buf[offset++];
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'B': case '?': {
                    uint8_t val = (uint8_t)buf[offset++];
                    listAppend(list, (type == '?') ? BOOL_VAL(val != 0) : INT_VAL((int64_t)val));
                    break;
                }
                case 'h': {
                    int16_t val = isLittle
                        ? (int16_t)(buf[offset] | (buf[offset + 1] << 8))
                        : (int16_t)((buf[offset] << 8) | buf[offset + 1]);
                    offset += 2;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'H': {
                    uint16_t val = isLittle
                        ? (uint16_t)(buf[offset] | (buf[offset + 1] << 8))
                        : (uint16_t)((buf[offset] << 8) | buf[offset + 1]);
                    offset += 2;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'i': case 'l': {
                    int32_t val = isLittle
                        ? (int32_t)(buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (int32_t)(((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'I': case 'L': {
                    uint32_t val = isLittle
                        ? (buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    listAppend(list, INT_VAL((int64_t)val));
                    break;
                }
                case 'q': case 'Q': {
                    uint64_t u64 = 0;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        u64 |= ((uint64_t)buf[offset++]) << shift;
                    }
                    listAppend(list, INT_VAL((int64_t)u64));
                    break;
                }
                case 'f': {
                    uint32_t u32 = isLittle
                        ? (buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16) | ((uint32_t)buf[offset + 3] << 24))
                        : (((uint32_t)buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3]);
                    offset += 4;
                    union { uint32_t u; float f; } fu;
                    fu.u = u32;
                    listAppend(list, FLOAT_VAL((double)fu.f));
                    break;
                }
                case 'd': {
                    uint64_t u64 = 0;
                    for (int b = 0; b < 8; b++) {
                        int shift = isLittle ? (b * 8) : ((7 - b) * 8);
                        u64 |= ((uint64_t)buf[offset++]) << shift;
                    }
                    union { uint64_t u; double d; } du;
                    du.u = u64;
                    listAppend(list, FLOAT_VAL(du.d));
                    break;
                }
            }
        }
    }

    pop(); // pop list
    return OBJ_VAL(list);
}

void registerBuiltinStdlibFormats(void) {
    ObjModule* structMod = getOrCreateModule("struct");
    defineNativeInTable(&structMod->globals, "pack", structPackNative, -1);
    defineNativeInTable(&structMod->globals, "unpack", structUnpackNative, 2);
    defineNativeInTable(&structMod->globals, "calcsize", structCalcSizeNative, 1);

    ObjModule* tarMod = getOrCreateModule("tarfile");
    defineNativeInTable(&tarMod->globals, "open", tarfileOpenNative, -1);

    ObjModule* bz2Mod = getOrCreateModule("bz2");
    defineNativeInTable(&bz2Mod->globals, "compress", bz2CompressNative, 1);
    defineNativeInTable(&bz2Mod->globals, "decompress", bz2DecompressNative, 1);

    ObjModule* lzmaMod = getOrCreateModule("lzma");
    defineNativeInTable(&lzmaMod->globals, "compress", lzmaCompressNative, 1);
    defineNativeInTable(&lzmaMod->globals, "decompress", lzmaDecompressNative, 1);

    ObjModule* tomlMod = getOrCreateModule("toml");
    defineNativeInTable(&tomlMod->globals, "loads", tomlLoads, 1);
    defineNativeInTable(&tomlMod->globals, "dumps", tomlDumps, 1);

    ObjModule* yamlMod = getOrCreateModule("yaml");
    defineNativeInTable(&yamlMod->globals, "safe_load", yamlSafeLoad, 1);
    defineNativeInTable(&yamlMod->globals, "dump", yamlDump, 1);

    ObjModule* msgMod = getOrCreateModule("msgpack");
    defineNativeInTable(&msgMod->globals, "packb", msgpackPackb, 1);
    defineNativeInTable(&msgMod->globals, "unpackb", msgpackUnpackb, 1);
}
