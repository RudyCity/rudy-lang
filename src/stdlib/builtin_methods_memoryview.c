#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"

/* Python 3 `memoryview` over bytes/bytearray.
 *
 * Formats are the native-endian scalar types: B/b/?/c (1 byte), H/h (2),
 * I/i/L/l/f (4, `long` is C `long`), Q/q/d (8). A view is a live window:
 * slicing (including steps) returns another view over the same source, item
 * assignment writes through to a bytearray source, and `cast()` reinterprets
 * the same bytes with another format. Wider formats are read/written with
 * memcpy so alignment is never assumed. */

static int64_t memoryFormatSize(char format) {
    switch (format) {
        case 'H': case 'h': return 2;
        case 'I': case 'i': case 'f': return 4;
        case 'L': case 'l': return (int64_t)sizeof(long);
        case 'Q': case 'q': case 'd': return 8;
        default: return 1;
    }
}

static bool memoryFormatSupported(char format) {
    switch (format) {
        case 'B': case 'b': case '?': case 'c':
        case 'H': case 'h': case 'I': case 'i':
        case 'L': case 'l': case 'Q': case 'q':
        case 'f': case 'd':
            return true;
        default:
            return false;
    }
}

static int64_t memoryViewCount(ObjMemoryView* mv) {
    return mv->itemsize > 0 ? mv->nbytes / mv->itemsize : 0;
}

/* Raw source buffer and its size. */
static bool memoryViewSource(ObjMemoryView* mv, const uint8_t** base, int64_t* sourceLen) {
    if (mv->released) {
        runtimeError("ValueError: operation forbidden on released memoryview object.");
        return false;
    }
    if (IS_BYTES(mv->source)) {
        ObjBytes* b = AS_BYTES(mv->source);
        *base = b->bytes;
        *sourceLen = b->length;
    } else if (IS_BYTEARRAY(mv->source)) {
        ObjByteArray* b = AS_BYTEARRAY(mv->source);
        *base = b->bytes;
        *sourceLen = b->count;
    } else {
        runtimeError("ValueError: memoryview has an invalid source.");
        return false;
    }
    if (*base == NULL) *base = (const uint8_t*)"";
    return true;
}

/* Validate that every element window lies inside the source. */
static bool memoryViewElementPointer(ObjMemoryView* mv, int64_t index, const uint8_t** ptr,
                                     const uint8_t** baseOut, int64_t* sourceLenOut) {
    const uint8_t* base = NULL;
    int64_t sourceLen = 0;
    if (!memoryViewSource(mv, &base, &sourceLen)) return false;
    int64_t count = memoryViewCount(mv);
    if (index < 0) index += count;
    if (index < 0 || index >= count) {
        runtimeError("IndexError: memoryview index out of range.");
        return false;
    }
    int64_t offset = mv->start + index * mv->stride;
    if (offset < 0 || offset + mv->itemsize > sourceLen) {
        runtimeError("ValueError: memoryview points outside its source.");
        return false;
    }
    *ptr = base + offset;
    if (baseOut != NULL) *baseOut = base;
    if (sourceLenOut != NULL) *sourceLenOut = sourceLen;
    return true;
}

Value memoryViewCreate(Value source) {
    if (IS_MEMORYVIEW(source)) {
        ObjMemoryView* src = AS_MEMORYVIEW(source);
        if (src->released) {
            runtimeError("ValueError: operation forbidden on released memoryview object.");
            return NONE_VAL;
        }
        ObjMemoryView* view = allocateMemoryView(src->source, src->start, src->nbytes, src->format);
        view->stride = src->stride;
        view->readonly = src->readonly;
        return OBJ_VAL(view);
    }
    int64_t len = 0;
    if (IS_BYTES(source)) len = AS_BYTES(source)->length;
    else if (IS_BYTEARRAY(source)) len = AS_BYTEARRAY(source)->count;
    else {
        runtimeError("TypeError: memoryview() requires bytes, bytearray or memoryview.");
        return NONE_VAL;
    }
    return OBJ_VAL(allocateMemoryView(source, 0, len, 'B'));
}

bool memoryViewCopyBytes(Value receiver, uint8_t* dest) {
    ObjMemoryView* mv = AS_MEMORYVIEW(receiver);
    const uint8_t* base = NULL;
    int64_t sourceLen = 0;
    if (!memoryViewSource(mv, &base, &sourceLen)) return false;
    int64_t count = memoryViewCount(mv);
    for (int64_t i = 0; i < count; i++) {
        int64_t offset = mv->start + i * mv->stride;
        if (offset < 0 || offset + mv->itemsize > sourceLen) {
            runtimeError("ValueError: memoryview points outside its source.");
            return false;
        }
        memcpy(dest + i * mv->itemsize, base + offset, (size_t)mv->itemsize);
    }
    return true;
}

bool memoryViewElementRead(Value receiver, int64_t index, Value* out) {
    ObjMemoryView* mv = AS_MEMORYVIEW(receiver);
    const uint8_t* ptr = NULL;
    if (!memoryViewElementPointer(mv, index, &ptr, NULL, NULL)) return false;
    switch (mv->format) {
        case 'b': *out = INT_VAL((int64_t)(int8_t)ptr[0]); return true;
        case '?': *out = BOOL_VAL(ptr[0] != 0); return true;
        case 'c': {
            gcProtectTemp(receiver);
            *out = OBJ_VAL(allocateBytes(ptr, 1));
            gcPopTemps(1);
            return true;
        }
        case 'H': { uint16_t v; memcpy(&v, ptr, 2); *out = INT_VAL((int64_t)v); return true; }
        case 'h': { int16_t v; memcpy(&v, ptr, 2); *out = INT_VAL((int64_t)v); return true; }
        case 'I': { uint32_t v; memcpy(&v, ptr, 4); *out = INT_VAL((int64_t)v); return true; }
        case 'i': { int32_t v; memcpy(&v, ptr, 4); *out = INT_VAL((int64_t)v); return true; }
        case 'L': { unsigned long v; memcpy(&v, ptr, sizeof(long)); *out = INT_VAL((int64_t)v); return true; }
        case 'l': { long v; memcpy(&v, ptr, sizeof(long)); *out = INT_VAL((int64_t)v); return true; }
        case 'Q': {
            uint64_t v; memcpy(&v, ptr, 8);
            ObjBigInt* big = bigIntFromUint64(v, false);
            *out = bigIntToCanonicalValue(big);
            return true;
        }
        case 'q': { int64_t v; memcpy(&v, ptr, 8); *out = INT_VAL(v); return true; }
        case 'f': { float v; memcpy(&v, ptr, 4); *out = FLOAT_VAL((double)v); return true; }
        case 'd': { double v; memcpy(&v, ptr, 8); *out = FLOAT_VAL(v); return true; }
        default: *out = INT_VAL((int64_t)ptr[0]); return true;
    }
}

bool memoryViewElementWrite(Value receiver, int64_t index, Value value) {
    ObjMemoryView* mv = AS_MEMORYVIEW(receiver);
    if (mv->released) {
        runtimeError("ValueError: operation forbidden on released memoryview object.");
        return false;
    }
    if (mv->readonly) {
        runtimeError("TypeError: cannot modify read-only memoryview.");
        return false;
    }
    const uint8_t* cptr = NULL;
    if (!memoryViewElementPointer(mv, index, &cptr, NULL, NULL)) return false;
    uint8_t* ptr = (uint8_t*)cptr;

    if (mv->format == 'c') {
        if (!IS_BYTES(value) || AS_BYTES(value)->length != 1) {
            runtimeError("TypeError: memoryview 'c' item must be a 1-byte bytes object.");
            return false;
        }
        ptr[0] = AS_BYTES(value)->bytes[0];
        return true;
    }
    if (mv->format == 'f' || mv->format == 'd') {
        if (!IS_NUMBER(value)) {
            runtimeError("TypeError: memoryview float item must be a number.");
            return false;
        }
        double d = IS_FLOAT(value) ? AS_FLOAT(value) : (double)(IS_INT(value) ? AS_INT(value) : (int64_t)AS_NUMBER(value));
        if (mv->format == 'f') { float f = (float)d; memcpy(ptr, &f, 4); }
        else { memcpy(ptr, &d, 8); }
        return true;
    }
    if (!IS_INT(value) && !IS_BOOL(value)) {
        runtimeError("TypeError: memoryview integer item must be an integer.");
        return false;
    }
    int64_t v = IS_BOOL(value) ? (AS_BOOL(value) ? 1 : 0) : AS_INT(value);
    switch (mv->format) {
        case 'B': case '?':
            if (v < 0 || v > 255) { runtimeError("ValueError: byte must be in range(0, 256)."); return false; }
            ptr[0] = (uint8_t)v;
            return true;
        case 'b':
            if (v < -128 || v > 127) { runtimeError("ValueError: byte must be in range(-128, 128)."); return false; }
            ptr[0] = (uint8_t)(int8_t)v;
            return true;
        case 'H': {
            if (v < 0 || v > 0xFFFF) { runtimeError("ValueError: value out of range for 'H'."); return false; }
            uint16_t u = (uint16_t)v; memcpy(ptr, &u, 2); return true;
        }
        case 'h': {
            if (v < -32768 || v > 32767) { runtimeError("ValueError: value out of range for 'h'."); return false; }
            int16_t u = (int16_t)v; memcpy(ptr, &u, 2); return true;
        }
        case 'I': {
            if (v < 0 || v > 0xFFFFFFFFLL) { runtimeError("ValueError: value out of range for 'I'."); return false; }
            uint32_t u = (uint32_t)v; memcpy(ptr, &u, 4); return true;
        }
        case 'i': {
            if (v < INT32_MIN || v > INT32_MAX) { runtimeError("ValueError: value out of range for 'i'."); return false; }
            int32_t u = (int32_t)v; memcpy(ptr, &u, 4); return true;
        }
        case 'L': {
            if (v < 0) { runtimeError("ValueError: value out of range for 'L'."); return false; }
            unsigned long u = (unsigned long)v; memcpy(ptr, &u, sizeof(long)); return true;
        }
        case 'l': { long u = (long)v; memcpy(ptr, &u, sizeof(long)); return true; }
        case 'Q': { uint64_t u = (uint64_t)v; memcpy(ptr, &u, 8); return true; }
        case 'q': { int64_t u = v; memcpy(ptr, &u, 8); return true; }
        default: ptr[0] = (uint8_t)v; return true;
    }
}

static Value memoryViewList(Value receiver, ObjMemoryView* mv) {
    int64_t count = memoryViewCount(mv);
    gcProtectTemp(receiver);
    ObjList* list = newList();
    push(OBJ_VAL(list));
    for (int64_t i = 0; i < count; i++) {
        Value item = NONE_VAL;
        if (!memoryViewElementRead(receiver, i, &item)) { pop(); gcPopTemps(1); return NONE_VAL; }
        listAppend(list, item);
    }
    pop();
    gcPopTemps(1);
    return OBJ_VAL(list);
}

bool callMemoryViewMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjMemoryView* mv = AS_MEMORYVIEW(receiver);

    if (strcmp(methodName, "release") == 0) {
        mv->released = true;
        *outResult = NONE_VAL;
        return true;
    }
    if (mv->released) {
        runtimeError("ValueError: operation forbidden on released memoryview object.");
        return false;
    }
    if (strcmp(methodName, "len") == 0 || strcmp(methodName, "length") == 0 ||
        strcmp(methodName, "__len__") == 0) {
        *outResult = INT_VAL(memoryViewCount(mv));
        return true;
    }
    if (strcmp(methodName, "format") == 0) {
        char fmt[2] = { mv->format, '\0' };
        *outResult = OBJ_VAL(copyString(fmt, 1));
        return true;
    }
    if (strcmp(methodName, "itemsize") == 0) {
        *outResult = INT_VAL(mv->itemsize);
        return true;
    }
    if (strcmp(methodName, "nbytes") == 0) {
        *outResult = INT_VAL(mv->nbytes);
        return true;
    }
    if (strcmp(methodName, "readonly") == 0) {
        *outResult = BOOL_VAL(mv->readonly);
        return true;
    }
    if (strcmp(methodName, "contiguous") == 0) {
        *outResult = BOOL_VAL(mv->stride == mv->itemsize);
        return true;
    }
    if (strcmp(methodName, "tobytes") == 0) {
        int64_t len = mv->nbytes;
        gcProtectTemp(receiver);
        uint8_t* buffer = (uint8_t*)malloc((size_t)(len > 0 ? len : 1));
        if (buffer == NULL) {
            gcPopTemps(1);
            runtimeError("Out of memory in memoryview.tobytes().");
            return false;
        }
        if (!memoryViewCopyBytes(receiver, buffer)) { free(buffer); gcPopTemps(1); return false; }
        Value result = OBJ_VAL(allocateBytes(buffer, (int)len));
        free(buffer);
        gcPopTemps(1);
        *outResult = result;
        return true;
    }
    if (strcmp(methodName, "tolist") == 0) {
        Value list = memoryViewList(receiver, mv);
        if (IS_NONE(list)) return false;
        *outResult = list;
        return true;
    }
    if (strcmp(methodName, "hex") == 0) {
        int64_t len = mv->nbytes;
        gcProtectTemp(receiver);
        uint8_t* buffer = (uint8_t*)malloc((size_t)(len > 0 ? len : 1));
        if (buffer == NULL) { gcPopTemps(1); runtimeError("Out of memory in memoryview.hex()."); return false; }
        if (!memoryViewCopyBytes(receiver, buffer)) { free(buffer); gcPopTemps(1); return false; }
        char* hex = (char*)malloc((size_t)len * 2 + 1);
        if (hex == NULL) { free(buffer); gcPopTemps(1); runtimeError("Out of memory in memoryview.hex()."); return false; }
        static const char digits[] = "0123456789abcdef";
        for (int64_t i = 0; i < len; i++) {
            hex[i * 2] = digits[buffer[i] >> 4];
            hex[i * 2 + 1] = digits[buffer[i] & 0x0F];
        }
        hex[len * 2] = '\0';
        *outResult = OBJ_VAL(copyString(hex, (int)(len * 2)));
        free(hex);
        free(buffer);
        gcPopTemps(1);
        return true;
    }
    if (strcmp(methodName, "toreadonly") == 0) {
        gcProtectTemp(receiver);
        ObjMemoryView* view = allocateMemoryView(mv->source, mv->start, mv->nbytes, mv->format);
        view->stride = mv->stride;
        view->readonly = true;
        gcPopTemps(1);
        *outResult = OBJ_VAL(view);
        return true;
    }
    if (strcmp(methodName, "cast") == 0) {
        if (argCount < 1 || !IS_STRING(args[0])) {
            runtimeError("TypeError: memoryview.cast() requires a format string.");
            return false;
        }
        ObjString* fmt = AS_STRING(args[0]);
        if (fmt->length != 1 || !memoryFormatSupported(objStringChars(fmt)[0])) {
            runtimeError("NotImplementedError: memoryview.cast() supports only single-character "
                         "formats (B b ? c H h I i L l Q q f d).");
            return false;
        }
        if (mv->stride != mv->itemsize) {
            runtimeError("NotImplementedError: memoryview.cast() requires a contiguous view.");
            return false;
        }
        char format = objStringChars(fmt)[0];
        int64_t newItem = memoryFormatSize(format);
        if ((mv->nbytes % newItem) != 0) {
            runtimeError("ValueError: memoryview length is not a multiple of the new itemsize.");
            return false;
        }
        gcProtectTemp(receiver);
        ObjMemoryView* view = allocateMemoryView(mv->source, mv->start, mv->nbytes, format);
        view->readonly = mv->readonly;
        gcPopTemps(1);
        *outResult = OBJ_VAL(view);
        return true;
    }
    if (strcmp(methodName, "__enter__") == 0) {
        *outResult = receiver;
        return true;
    }
    if (strcmp(methodName, "__exit__") == 0) {
        mv->released = true;
        *outResult = NONE_VAL;
        return true;
    }
    return false;
}
