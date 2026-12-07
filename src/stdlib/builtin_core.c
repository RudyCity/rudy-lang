#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/bigint.h"
#include "rudy/core/utf8.h"
static bool rudySortKeyCompare(Value a, Value b, int* cmp);
#include "rudy/runtime/vm_internal.h"
#include "rudy/frontend/compiler.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/core/exceptions.h"
static Value builtinPrint(int argCount, Value* args) {
    for (int i = 0; i < argCount; i++) {
        printValue(args[i]);
        if (i < argCount - 1) printf(" ");
    }
    printf("\n");
    return NONE_VAL;
}

static Value builtinInput(int argCount, Value* args) {
    if (argCount > 0) {
        printValue(args[0]);
        fflush(stdout);
    }

    char buffer[4096];
    if (fgets(buffer, sizeof(buffer), stdin) == NULL) {
        return OBJ_VAL(copyString("", 0));
    }

    size_t len = strlen(buffer);
    while (len > 0 && (buffer[len - 1] == '\r' || buffer[len - 1] == '\n')) {
        buffer[--len] = '\0';
    }

    return OBJ_VAL(copyString(buffer, (int)len));
}

static Value builtinLen(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("len() takes exactly 1 argument (%d given).", argCount); return NONE_VAL; }
    Value val = args[0];
    if (IS_STRING(val)) { ObjString* s = AS_STRING(val); return INT_VAL(rudyUtf8Count(objStringChars(s), s->length)); }
    if (IS_BYTES(val)) return INT_VAL(AS_BYTES(val)->length);
    if (IS_BYTEARRAY(val)) return INT_VAL(AS_BYTEARRAY(val)->count);
    if (IS_MEMORYVIEW(val)) {
        ObjMemoryView* mv = AS_MEMORYVIEW(val);
        if (mv->released) { runtimeError("ValueError: operation forbidden on released memoryview object."); return NONE_VAL; }
        return INT_VAL(mv->nbytes / mv->itemsize);
    }
    if (IS_LIST(val)) return INT_VAL(AS_LIST(val)->items.count);
    if (IS_TUPLE(val)) return INT_VAL(AS_TUPLE(val)->items.count);
    if (IS_SET(val)) return INT_VAL(AS_SET(val)->count);
    if (IS_DICT(val)) {
        ObjDict* d = AS_DICT(val);
        if (d->isPyHandle) {
            int64_t sz = pythonSizeNative(val);
            if (sz >= 0) return INT_VAL(sz);
        }
        Value typeVal;
        if (dictGetByCString(d, "_type", &typeVal) && IS_STRING(typeVal)) {
            const char* ts = AS_CSTRING(typeVal);
            if (strcmp(ts, "Set") == 0) {
                Value elemVal;
                if (dictGetByCString(d, "elements", &elemVal) && IS_DICT(elemVal)) return INT_VAL(AS_DICT(elemVal)->count);
            } else if (strcmp(ts, "deque") == 0) {
                Value rbVal;
                if (dictGetByCString(d, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) return INT_VAL(AS_RING_BUFFER(rbVal)->count);
            }
        }
        return INT_VAL(d->count);
    }
    if (IS_TENSOR(val)) return INT_VAL(AS_TENSOR(val)->shape[0]);
    if (IS_RECORD(val)) return INT_VAL(AS_RECORD(val)->def->fieldCount);
    if (IS_INSTANCE(val)) {
        Value lenRes;
        if (vmInvokeDunder0(val, "__len__", &lenRes)) return lenRes;
    }

    runtimeError("Object of this type has no len().");
    return NONE_VAL;
}

/* Byte length of the stored buffer, independent of codepoint decoding.
 * `len()` on a str counts codepoints (Python semantics); binary code must use
 * this or the bytes type. */
static Value builtinLenBytes(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("len_bytes() takes exactly 1 argument (%d given).", argCount); return NONE_VAL; }
    Value val = args[0];
    if (IS_STRING(val)) return INT_VAL(AS_STRING(val)->length);
    if (IS_BYTES(val)) return INT_VAL(AS_BYTES(val)->length);
    if (IS_BYTEARRAY(val)) return INT_VAL(AS_BYTEARRAY(val)->count);
    if (IS_MEMORYVIEW(val)) return INT_VAL(AS_MEMORYVIEW(val)->nbytes);
    runtimeError("len_bytes() expects a string, bytes, bytearray or memoryview.");
    return NONE_VAL;
}

/* BigInt-backed Python ints must still satisfy integer-index protocols. */
static bool rangeIndexInt64(Value val, int64_t* out) {
    if (IS_BIGINT(val)) return bigIntToInt64(AS_BIGINT(val), out);
    if (IS_INT(val) || IS_FLOAT(val)) {
        *out = (int64_t)AS_NUMBER(val);
        return true;
    }
    return false;
}

static Value builtinRange(int argCount, Value* args) {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    if (argCount == 1) {
        if (!rangeIndexInt64(args[0], &stop)) {
            runtimeError("range() stop argument must be a supported integer.");
            return NONE_VAL;
        }
    } else if (argCount == 2) {
        if (!rangeIndexInt64(args[0], &start) || !rangeIndexInt64(args[1], &stop)) {
            runtimeError("range() arguments must be supported integers.");
            return NONE_VAL;
        }
    } else if (argCount == 3) {
        if (!rangeIndexInt64(args[0], &start) || !rangeIndexInt64(args[1], &stop) || !rangeIndexInt64(args[2], &step)) {
            runtimeError("range() arguments must be supported integers.");
            return NONE_VAL;
        }
        if (step == 0) {
            runtimeError("range() step must not be zero.");
            return NONE_VAL;
        }
    } else {
        runtimeError("range() expected 1 to 3 arguments, got %d.", argCount);
        return NONE_VAL;
    }

    ObjList* list = newList();
    push(OBJ_VAL(list));

    int64_t numElements = 0;
    if (step > 0 && start < stop) {
        numElements = (stop - start + step - 1) / step;
    } else if (step < 0 && start > stop) {
        numElements = (start - stop - step - 1) / (-step);
    }

    if (numElements > 0) {
        if (numElements > 100000000) numElements = 100000000;
        list->items.capacity = (int)numElements;
        list->items.values = ALLOCATE(Value, list->items.capacity);
        list->items.count = 0;
        if (step > 0) {
            for (int64_t i = start; i < stop; i += step) {
                list->items.values[list->items.count++] = INT_VAL(i);
            }
        } else {
            for (int64_t i = start; i > stop; i += step) {
                list->items.values[list->items.count++] = INT_VAL(i);
            }
        }
    }

    pop();
    return OBJ_VAL(list);
}

static Value builtinMakeTypeAlias(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) ||
        (!IS_CLOSURE(args[1]) && !IS_FUNCTION(args[1]))) {
        runtimeError("TypeError: internal type alias factory requires name and resolver.");
        return NONE_VAL;
    }
    return OBJ_VAL(newTypeAlias(AS_STRING(args[0]), args[1]));
}

static Value builtinSentinel(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("TypeError: sentinel() requires a string name.");
        return NONE_VAL;
    }
    return OBJ_VAL(newSentinel(AS_STRING(args[0])));
}

static Value builtinType(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("type() takes exactly 1 argument.");
        return NONE_VAL;
    }

    Value val = args[0];
    const char* typeName = "unknown";

    switch (val.type) {
        case VAL_NONE:  typeName = "NoneType"; break;
        case VAL_UNBOUND: typeName = "unbound"; break;
        case VAL_BOOL:  typeName = "bool"; break;
        case VAL_INT:   typeName = "int"; break;
        case VAL_FLOAT: typeName = "float"; break;
        case VAL_OBJ: {
            switch (OBJ_TYPE(val)) {
                case OBJ_BIGINT:       typeName = "int"; break;
                case OBJ_SENTINEL:     typeName = "sentinel"; break;
                case OBJ_TYPE_ALIAS:   typeName = "TypeAliasType"; break;
                case OBJ_LAZY_MODULE:  typeName = "module"; break;
                case OBJ_STRING:       typeName = "str"; break;
                case OBJ_LIST:         typeName = "list"; break;
                case OBJ_TUPLE:        typeName = "tuple"; break;
                case OBJ_DICT:         typeName = AS_DICT(val)->isFrozen ? "frozendict" : "dict"; break;
                case OBJ_SET:          typeName = "set"; break;
                case OBJ_FUNCTION:
                case OBJ_CLOSURE:      typeName = "function"; break;
                case OBJ_NATIVE:       typeName = "builtin_function"; break;
                case OBJ_FILE:         typeName = "file"; break;
                case OBJ_CLASS:        typeName = "type"; break;
                case OBJ_INSTANCE:     typeName = objStringChars(AS_INSTANCE(val)->klass->name); break;
                case OBJ_BOUND_METHOD: typeName = "method"; break;
                case OBJ_MODULE:       typeName = "module"; break;
                case OBJ_TENSOR:       typeName = "tensor"; break;
                case OBJ_BYTES:        typeName = "bytes"; break;
                case OBJ_BYTEARRAY:    typeName = "bytearray"; break;
                case OBJ_ITERATOR: {
                    ObjIterator* it = AS_ITERATOR(val);
                    typeName = it->kind == RUDY_ITER_ENUMERATE ? "enumerate" :
                               it->kind == RUDY_ITER_ZIP ? "zip" :
                               it->kind == RUDY_ITER_MAP ? "map" :
                               it->kind == RUDY_ITER_FILTER ? "filter" : "list_iterator";
                    break;
                }
                default:               typeName = "object"; break;
            }
            break;
        }
    }

    return OBJ_VAL(copyString(typeName, (int)strlen(typeName)));
}

static int groupThousandsInPlace(char* out, const char* digits, int len) {
    int o = 0;
    int firstGroup = len % 3;
    if (firstGroup == 0) firstGroup = 3;
    for (int i = 0; i < len; i++) {
        if (i > 0 && (i - firstGroup) % 3 == 0) out[o++] = ',';
        out[o++] = digits[i];
    }
    out[o] = '\0';
    return o;
}

static int groupFloatCore(char* out, const char* core, int len) {
    int split = 0;
    while (split < len && core[split] >= '0' && core[split] <= '9') split++;
    int o = groupThousandsInPlace(out, core, split);
    memcpy(out + o, core + split, (size_t)(len - split));
    o += len - split;
    out[o] = '\0';
    return o;
}

/* CPython-style format(value, spec) for the common scalar/string specs:
 * [[fill]align][sign][#][0][width][.precision][type]. Types: s, d, b, o, x,
 * X, c, f, F, e, E, g, G. Unknown flags are ignored rather than misrendered. */
Value formatValueWithSpec(Value value, const char* spec) {
    char fill = ' ';
    char align = 0;
    bool plus = false;
    bool spaceSign = false;
    bool alternate = false;
    bool zero = false;
    bool grouping = false;
    int width = 0;
    int precision = -1;
    char type = 0;
    const char* p = spec;

    if (p[0] != '\0' && p[1] != '\0' && strchr("<>^=", p[1]) != NULL) {
        fill = p[0];
        align = p[1];
        p += 2;
    } else if (*p != '\0' && strchr("<>^=", *p) != NULL) {
        align = *p++;
    }
    if (*p == '+') { plus = true; p++; }
    else if (*p == '-') { p++; }
    else if (*p == ' ') { spaceSign = true; p++; }
    if (*p == '#') { alternate = true; p++; }
    if (*p == '0') { zero = true; p++; }
    if (*p == ',') { grouping = true; p++; }
    while (*p >= '0' && *p <= '9') { width = width * 10 + (*p - '0'); p++; }
    if (*p == ',') { grouping = true; p++; }
    if (*p == '.') {
        p++;
        precision = 0;
        while (*p >= '0' && *p <= '9') { precision = precision * 10 + (*p - '0'); p++; }
    }
    if (*p != '\0') type = *p;

    bool isNumber = IS_INT(value) || IS_FLOAT(value) || IS_BOOL(value);
    if (type == '\0') type = IS_FLOAT(value) ? 'g' : (isNumber ? 'd' : 's');
    bool isStringType = (type == 's') || (!isNumber && type != 'c');
    if (IS_FLOAT(value) &&
        (type == 'd' || type == 'i' || type == 'u' || type == 'x' || type == 'X' ||
         type == 'o' || type == 'b' || type == 'c')) {
        runtimeError("ValueError: Unknown format code '%c' for object of type 'float'.", type);
        return NONE_VAL;
    }

    char core[512];
    int coreLen = 0;
    char signPrefix[4] = {0, 0, 0, 0};
    int signLen = 0;

    if (isStringType) {
        char* text = valueToStringAlloc(value);
        if (text == NULL) return NONE_VAL;
        int len = (int)strlen(text);
        if (precision >= 0 && len > precision) len = precision;
        if (len > (int)sizeof(core) - 1) len = (int)sizeof(core) - 1;
        memcpy(core, text, (size_t)len);
        core[len] = '\0';
        coreLen = len;
        free(text);
    } else if (type == 'c') {
        if (!IS_INT(value) && !IS_BOOL(value)) {
            runtimeError("ValueError: format() 'c' requires an integer.");
            return NONE_VAL;
        }
        int64_t cp = IS_BOOL(value) ? (AS_BOOL(value) ? 1 : 0) : AS_INT(value);
        if (cp < 0 || cp > 0x10FFFF) {
            runtimeError("OverflowError: %c arg not in range(0x110000)");
            return NONE_VAL;
        }
        if (cp < 0x80) {
            core[0] = (char)cp;
            coreLen = 1;
        } else if (cp < 0x800) {
            core[0] = (char)(0xC0 | (cp >> 6));
            core[1] = (char)(0x80 | (cp & 0x3F));
            coreLen = 2;
        } else if (cp < 0x10000) {
            core[0] = (char)(0xE0 | (cp >> 12));
            core[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            core[2] = (char)(0x80 | (cp & 0x3F));
            coreLen = 3;
        } else {
            core[0] = (char)(0xF0 | (cp >> 18));
            core[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
            core[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
            core[3] = (char)(0x80 | (cp & 0x3F));
            coreLen = 4;
        }
        core[coreLen] = '\0';
    } else if (IS_FLOAT(value) || type == 'f' || type == 'F' || type == 'e' ||
               type == 'E' || type == 'g' || type == 'G') {
        double d = IS_FLOAT(value) ? AS_FLOAT(value)
                                   : (IS_INT(value) ? (double)AS_INT(value) : (AS_BOOL(value) ? 1.0 : 0.0));
        bool negative = d < 0.0 || (d == 0.0 && signbit(d));
        if (negative) d = -d;
        char numericFmt[32];
        int fpos = 0;
        numericFmt[fpos++] = '%';
        if (precision >= 0) {
            numericFmt[fpos++] = '.';
            fpos += snprintf(numericFmt + fpos, sizeof(numericFmt) - (size_t)fpos, "%d", precision);
        }
        char conv = (type == 'f' || type == 'F' || type == 'e' || type == 'E' ||
                     type == 'g' || type == 'G') ? type : 'g';
        numericFmt[fpos++] = conv;
        numericFmt[fpos] = '\0';
        coreLen = snprintf(core, sizeof(core), numericFmt, d);
        if (grouping && coreLen > 0) {
            char grouped[512];
            int glen = groupFloatCore(grouped, core, coreLen);
            if (glen < (int)sizeof(core)) {
                memcpy(core, grouped, (size_t)glen + 1);
                coreLen = glen;
            }
        }
        if (negative) { signPrefix[signLen++] = '-'; }
        else if (plus) { signPrefix[signLen++] = '+'; }
        else if (spaceSign) { signPrefix[signLen++] = ' '; }
    } else {
        int64_t ival = IS_BOOL(value) ? (AS_BOOL(value) ? 1 : 0) : AS_INT(value);
        uint64_t magnitude = ival < 0 ? (uint64_t)(-(ival + 1)) + 1 : (uint64_t)ival;
        char digits[72];
        int dlen = 0;
        char conv = type;
        if (conv == 'i' || conv == 'u' || conv == 'n') conv = 'd';
        if (conv == 'b') {
            for (int bit = 63; bit >= 0; bit--) {
                if (magnitude & ((uint64_t)1 << bit)) {
                    for (; bit >= 0; bit--) digits[dlen++] = (char)('0' + ((magnitude >> bit) & 1));
                    break;
                }
            }
            if (dlen == 0) digits[dlen++] = '0';
            digits[dlen] = '\0';
        } else {
            if (conv == 'X') snprintf(digits, sizeof(digits), "%llX", (unsigned long long)magnitude);
            else if (conv == 'x') snprintf(digits, sizeof(digits), "%llx", (unsigned long long)magnitude);
            else if (conv == 'o') snprintf(digits, sizeof(digits), "%llo", (unsigned long long)magnitude);
            else snprintf(digits, sizeof(digits), "%llu", (unsigned long long)magnitude);
            dlen = (int)strlen(digits);
        }
        if (alternate) {
            if (conv == 'x') { signPrefix[signLen++] = '0'; signPrefix[signLen++] = 'x'; }
            else if (conv == 'X') { signPrefix[signLen++] = '0'; signPrefix[signLen++] = 'X'; }
            else if (conv == 'o') { signPrefix[signLen++] = '0'; signPrefix[signLen++] = 'o'; }
            else if (conv == 'b') { signPrefix[signLen++] = '0'; signPrefix[signLen++] = 'b'; }
        }
        if (ival < 0) {
            /* Sign goes before the base prefix: -0xFF. */
            memmove(signPrefix + 1, signPrefix, (size_t)signLen);
            signPrefix[0] = '-';
            signLen++;
        } else if (plus) {
            memmove(signPrefix + 1, signPrefix, (size_t)signLen);
            signPrefix[0] = '+';
            signLen++;
        } else if (spaceSign) {
            memmove(signPrefix + 1, signPrefix, (size_t)signLen);
            signPrefix[0] = ' ';
            signLen++;
        }
        if (grouping && conv == 'd') {
            char grouped[96];
            int glen = groupThousandsInPlace(grouped, digits, dlen);
            /* Zero padding participates in grouping: pad digits, not the
               already-comma'd string (0,001,234,567). */
            while (zero && width > 0 && signLen + glen < width && dlen < 60) {
                memmove(digits + 1, digits, (size_t)dlen + 1);
                digits[0] = '0';
                dlen++;
                glen = groupThousandsInPlace(grouped, digits, dlen);
            }
            if (glen < (int)sizeof(digits)) {
                memcpy(digits, grouped, (size_t)glen + 1);
                dlen = glen;
            }
        }
        coreLen = dlen;
        memcpy(core, digits, (size_t)dlen);
        core[dlen] = '\0';
    }

    int total = signLen + coreLen;
    int pad = width > total ? width - total : 0;
    bool leftAlign = (align == '<') || (align == 0 && isStringType);
    char padChar = fill;
    if (zero && !leftAlign && align == 0) padChar = '0';

    char* out = (char*)malloc((size_t)(total + pad + 1));
    if (out == NULL) return NONE_VAL;
    int pos = 0;
    if (leftAlign) {
        if (signLen > 0) memcpy(out + pos, signPrefix, (size_t)signLen);
        pos += signLen;
        memcpy(out + pos, core, (size_t)coreLen);
        pos += coreLen;
        for (int i = 0; i < pad; i++) out[pos++] = fill;
    } else {
        if (signLen > 0) memcpy(out + pos, signPrefix, (size_t)signLen);
        pos += signLen;
        for (int i = 0; i < pad; i++) out[pos++] = padChar;
        memcpy(out + pos, core, (size_t)coreLen);
        pos += coreLen;
    }
    out[pos] = '\0';
    Value result = OBJ_VAL(copyString(out, pos));
    free(out);
    return result;
}

/* Escape non-ASCII codepoints the way Python's ascii() does (\xNN, \uNNNN,
 * \UNNNNNNNN); the input is a repr() string. Returns a malloc'ed buffer. */
char* asciiEscapeAlloc(const char* text) {
    if (text == NULL) return NULL;
    size_t len = strlen(text);
    char* out = (char*)malloc(len * 6 + 1);
    if (out == NULL) return NULL;
    const unsigned char* p = (const unsigned char*)text;
    size_t used = 0;
    for (size_t i = 0; i < len;) {
        int span = rudyUtf8Span(text + i, (int)(len - i));
        unsigned int cp = p[i];
        if (span == 2) {
            cp = ((unsigned int)(p[i] & 0x1F) << 6) | (p[i + 1] & 0x3F);
        } else if (span == 3) {
            cp = ((unsigned int)(p[i] & 0x0F) << 12) |
                 ((unsigned int)(p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
        } else if (span == 4) {
            cp = ((unsigned int)(p[i] & 0x07) << 18) |
                 ((unsigned int)(p[i + 1] & 0x3F) << 12) |
                 ((unsigned int)(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
        }
        if (cp < 0x80) {
            out[used++] = (char)cp;
        } else if (cp <= 0xFF) {
            used += (size_t)snprintf(out + used, 5, "\\x%02x", cp);
        } else if (cp <= 0xFFFF) {
            used += (size_t)snprintf(out + used, 7, "\\u%04x", cp);
        } else {
            used += (size_t)snprintf(out + used, 11, "\\U%08x", cp);
        }
        i += (size_t)span;
    }
    out[used] = '\0';
    return out;
}

static Value builtinAscii(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("ascii() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value reprFn;
    if (!tableGet(&vm.globals, copyString("repr", 4), &reprFn) || !IS_NATIVE(reprFn)) {
        runtimeError("ascii() is unavailable.");
        return NONE_VAL;
    }
    Value rep = AS_NATIVE(reprFn)->function(1, args);
    if (!IS_STRING(rep)) return NONE_VAL;
    char* escaped = asciiEscapeAlloc(AS_CSTRING(rep));
    if (escaped == NULL) {
        runtimeError("Out of memory in ascii().");
        return NONE_VAL;
    }
    Value out = OBJ_VAL(copyString(escaped, (int)strlen(escaped)));
    free(escaped);
    return out;
}

static Value builtinFormat(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) {
        runtimeError("format() takes 1 or 2 arguments.");
        return NONE_VAL;
    }
    const char* spec = "";
    if (argCount == 2) {
        if (!IS_STRING(args[1])) {
            runtimeError("format() spec must be a string.");
            return NONE_VAL;
        }
        spec = AS_CSTRING(args[1]);
    }
    return formatValueWithSpec(args[0], spec);
}

static Value builtinStr(int argCount, Value* args) {
    if (argCount == 0) return OBJ_VAL(copyString("", 0));
    if (argCount != 1) {
        runtimeError("str() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value val = args[0];
    if (IS_INT(val)) {
        int64_t num = AS_INT(val);
        if (num >= 0 && num < SMALL_INT_CACHE_MAX) {
            return OBJ_VAL(vm.smallIntStrs[num]);
        }
        char buf[32];
        int len = fastIntToStr(num, buf);
        return OBJ_VAL(copyDynamicString(buf, len));
    }
    if (IS_STRING(val)) {
        return val;
    }
    if (IS_BOOL(val)) {
        return AS_BOOL(val) ? OBJ_VAL(copyString("True", 4)) : OBJ_VAL(copyString("False", 5));
    }
    if (IS_FLOAT(val)) {
        char buf[64];
        int len = snprintf(buf, sizeof(buf), "%g", AS_FLOAT(val));
        return OBJ_VAL(copyDynamicString(buf, len));
    }
    if (IS_NONE(val)) {
        return OBJ_VAL(copyString("None", 4));
    }

    // Check for __str__ dunder method on class instances
    if (IS_INSTANCE(val)) {
        ObjInstance* inst = AS_INSTANCE(val);
        ObjString* strName = copyString("__str__", 7);
        Value method;
        for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
            if (tableGet(&k->methods, strName, &method)) {
                if (IS_NATIVE(method)) {
                    Value selfArg = val;
                    return AS_NATIVE(method)->function(1, &selfArg);
                } else if (IS_CLOSURE(method)) {
                    push(val);
                    if (callValue(method, 0) && run() == INTERPRET_OK) return pop();
                }
                break;
            }
        }
    }

    char* str = valueToStringAlloc(val);
    ObjString* objStr = copyDynamicString(str, (int)strlen(str));
    free(str);
    return OBJ_VAL(objStr);
}

/* Defined below for the pair-iterator API; also needed to preserve
 * CPython identity of freshly created, non-cached Python integer objects. */
static bool builtinStrictPython(void);

static Value pythonIntObjectFromBigInt(ObjBigInt* bi) {
    if (!builtinStrictPython()) return bigIntToCanonicalValue(bi);
    int64_t n;
    /* Pinned CPython 3.15.2 caches singleton integers -5 through
       1024 (confirmed experimentally against the official oracle). Other int(str) allocations remain distinct objects even when
       numerically equal. The BigInt object's value semantics, hash, and
       numeric operators are already implemented for any signed int64. */
    if (bigIntToInt64(bi, &n) && n >= -5 && n <= 1024) return INT_VAL(n);
    return OBJ_VAL(bi);
}

static Value builtinInt(int argCount, Value* args) {
    if (argCount == 0) return INT_VAL(0);
    if (argCount != 1) { runtimeError("int() takes at most 1 argument."); return NONE_VAL; }
    Value val = args[0];
    if (IS_INT(val)) return val;
    if (IS_BIGINT(val)) return val;
    if (IS_FLOAT(val)) {
        int64_t value = (int64_t)AS_FLOAT(val);
        if (!builtinStrictPython() || (value >= -5 && value <= 1024)) return INT_VAL(value);
        return OBJ_VAL(bigIntFromInt64(value));
    }
    if (IS_BOOL(val)) return INT_VAL(AS_BOOL(val) ? 1 : 0);
    if (IS_STRING(val)) {
        ObjBigInt* bi = bigIntFromString(AS_CSTRING(val), -1, 0);
        return pythonIntObjectFromBigInt(bi);
    }
    runtimeError("Cannot convert object to int.");
    return NONE_VAL;
}

static Value builtinFloat(int argCount, Value* args) {
    if (argCount == 0) return FLOAT_VAL(0.0);
    if (argCount != 1) { runtimeError("float() takes at most 1 argument."); return NONE_VAL; }
    Value val = args[0];
    if (IS_FLOAT(val)) return val;
    if (IS_BIGINT(val)) return FLOAT_VAL(bigIntToDouble(AS_BIGINT(val)));
    if (IS_INT(val)) return FLOAT_VAL((double)AS_INT(val));
    if (IS_BOOL(val)) return FLOAT_VAL(AS_BOOL(val) ? 1.0 : 0.0);
    if (IS_STRING(val)) return FLOAT_VAL(strtod(AS_CSTRING(val), NULL));
    runtimeError("Cannot convert object to float.");
    return NONE_VAL;
}

static Value builtinBool(int argCount, Value* args) {
    if (argCount == 0) return BOOL_VAL(false);
    if (argCount != 1) { runtimeError("bool() takes at most 1 argument."); return NONE_VAL; }
    return BOOL_VAL(isTruthy(args[0]));
}

static Value builtinAbs(int argCount, Value* args) {
    if (argCount != 1) { runtimeError("abs() takes exactly 1 argument."); return NONE_VAL; }
    if (IS_BIGINT(args[0])) return bigIntToCanonicalValue(bigIntAbs(AS_BIGINT(args[0])));
    if (IS_INT(args[0])) {
        int64_t n = AS_INT(args[0]);
        if (n == INT64_MIN) return bigIntToCanonicalValue(bigIntAbs(bigIntFromInt64(INT64_MIN)));
        return INT_VAL(n < 0 ? -n : n);
    }
    if (IS_FLOAT(args[0])) return FLOAT_VAL(fabs(AS_FLOAT(args[0])));
    runtimeError("abs() argument must be a number.");
    return NONE_VAL;
}

/* Expression-iterator adapter for the language's built-in collections and
 * suspended generators. Generator callers keep source GC-protected for the
 * lifetime of iteration. An exhausted generator is distinct from yielded None.
 * Container iteration is snapshot-free; callers must not mutate the source. */
/* M5: concrete native collection/zip/enumerate iterator state.
 * It is GC-traced (ObjIterator.sources) and preserves cursor across next().
 * False denotes exhaustion, NOT a yielded None. */
static bool nativeIteratorRead(ObjIterator* iterator, Value* out);

static bool nativeIteratorReadValue(Value value, Value* out) {
    if (IS_ITERATOR(value)) return nativeIteratorRead(AS_ITERATOR(value), out);
    if (IS_GENERATOR(value)) {
        ObjGenerator* gen = AS_GENERATOR(value);
        if (gen->isCompleted) return false;
        Value callArgs[2] = {value, NONE_VAL};
        Value item = builtinNext(2, callArgs);
        if (vm.exceptionRaised || gen->isCompleted) return false;
        *out = item;
        return true;
    }
    /* User instances implementing __next__ are handled by builtinNext
       directly until the user-defined iterator protocol is generalized. */
    return false;
}

static bool nativeIteratorRead(ObjIterator* iterator, Value* out) {
    if (iterator->completed) return false;
    if (iterator->kind == RUDY_ITER_MAP || iterator->kind == RUDY_ITER_FILTER) {
        if (iterator->sources.count != 2) {
            iterator->completed = true;
            return false;
        }
        Value func = iterator->sources.values[0];
        Value source = iterator->sources.values[1];
        for (;;) {
            Value item;
            if (!nativeIteratorReadValue(source, &item)) {
                if (!vm.exceptionRaised) iterator->completed = true;
                return false;
            }
            /* A yielded value may be new and only held in a C local.
             * Keep it live until vmInvokeCallable and result dispatch end. */
            gcProtectTemp(item);
            Value transformed = IS_NONE(func) && iterator->kind == RUDY_ITER_FILTER
                ? item : vmInvokeCallable(func, 1, &item);
            if (vm.exceptionRaised) {
                gcPopTemps(1);
                return false;
            }
            if (iterator->kind == RUDY_ITER_MAP) {
                *out = transformed;
                gcPopTemps(1);
                return true;
            }
            bool keep = isTruthy(transformed);
            gcPopTemps(1);
            if (keep) {
                *out = item;
                return true;
            }
        }
    }
    if (iterator->kind == RUDY_ITER_ENUMERATE) {
        Value item;
        if (!nativeIteratorReadValue(iterator->sources.values[0], &item)) {
            iterator->completed = true;
            return false;
        }
        /* The input may be a freshly yielded object, not rooted outside C. */
        gcProtectTemp(item);
        ObjTuple* pair = newTuple(2);
        push(OBJ_VAL(pair));
        pair->items.values[0] = INT_VAL(iterator->ordinal++);
        pair->items.values[1] = item;
        *out = OBJ_VAL(pair);
        pop();
        gcPopTemps(1);
        return true;
    }
    if (iterator->kind == RUDY_ITER_ZIP) {
        int n = iterator->sources.count;
        if (n == 0) { iterator->completed = true; return false; }
        ObjTuple* row = newTuple(n);
        push(OBJ_VAL(row));
        for (int i = 0; i < n; ++i) {
            Value value;
            if (!nativeIteratorReadValue(iterator->sources.values[i], &value)) {
                if (vm.exceptionRaised) {
                    /* An exception may already have unwound the VM operand
                       stack into the caller's try handler. Do not pop a
                       stale rooted tuple after this point. */
                    return false;
                }
                if (iterator->ordinal != 0) {
                    if (i != 0) {
                        pop();
                        runtimeError("ValueError: zip() argument %d is shorter than argument 1", i + 1);
                        return false;
                    }
                    /* zip(strict=True) tests remaining sources when the
                       first one is exhausted. Detect longer iterables, while
                       propagating errors thrown by any source iterator. */
                    for (int j = 1; j < n; ++j) {
                        Value surplus;
                        if (nativeIteratorReadValue(iterator->sources.values[j], &surplus)) {
                            pop();
                            runtimeError("ValueError: zip() argument %d is longer than argument 1", j + 1);
                            return false;
                        }
                        if (vm.exceptionRaised) {
                            return false;
                        }
                    }
                }
                iterator->completed = true;
                pop();
                return false;
            }
            row->items.values[i] = value;
        }
        *out = OBJ_VAL(row);
        pop();
        return true;
    }
    if (iterator->sources.count != 1) {
        iterator->completed = true; return false;
    }
    Value source = iterator->sources.values[0];
    if (IS_LIST(source)) {
        ObjList* list = AS_LIST(source);
        if (iterator->cursor >= list->items.count) goto exhausted;
        *out = list->items.values[iterator->cursor++];
        return true;
    }
    if (IS_TUPLE(source)) {
        ObjTuple* tuple = AS_TUPLE(source);
        if (iterator->cursor >= tuple->items.count) goto exhausted;
        *out = tuple->items.values[iterator->cursor++];
        return true;
    }
    if (IS_DICT(source)) {
        ObjDict* dict = AS_DICT(source);
        /* CPython dict iterators capture the initial dictionary size. A
           changed size is a RuntimeError, not exhaustion or another key. */
        if ((int64_t)dict->count != iterator->ordinal) {
            runtimeError("RuntimeError: dictionary changed size during iteration");
            return false;
        }
        while (iterator->cursor < dict->capacity) {
            int idx = (int)iterator->cursor++;
            if (dict->entries[idx].isOccupied && !dict->entries[idx].isTombstone) {
                *out = dict->entries[idx].key;
                return true;
            }
        }
        goto exhausted;
    }
    if (IS_SET(source)) {
        ObjSet* set = AS_SET(source);
        if ((int64_t)set->count != iterator->ordinal) {
            runtimeError("RuntimeError: Set changed size during iteration");
            return false;
        }
        while (iterator->cursor < set->capacity) {
            int idx = (int)iterator->cursor++;
            if (set->entries[idx].isOccupied && !set->entries[idx].isTombstone) {
                *out = set->entries[idx].key;
                return true;
            }
        }
        goto exhausted;
    }
    if (IS_STRING(source)) {
        ObjString* str = AS_STRING(source);
        int pos = (int)iterator->cursor;
        if (pos >= str->length) goto exhausted;
        const char* raw = objStringChars(str);
        int length = rudyUtf8Span(raw + pos, str->length - pos);
        *out = OBJ_VAL(copyString(raw + pos, length));
        iterator->cursor += length;
        return true;
    }
exhausted:
    iterator->completed = true;
    return false;
}

typedef struct {
    Value source;
    int cursor;
} RudyExpressionIterator;

static bool expressionIterSupported(Value source) {
    return IS_GENERATOR(source) || IS_ITERATOR(source) || IS_LIST(source) ||
           IS_TUPLE(source) || IS_SET(source) || IS_DICT(source) || IS_STRING(source) ||
           IS_BYTES(source) || IS_BYTEARRAY(source);
}

static bool expressionIterNext(RudyExpressionIterator* it, Value* out) {
    Value source = it->source;
    if (IS_ITERATOR(source)) return nativeIteratorRead(AS_ITERATOR(source), out);
    if (IS_GENERATOR(source)) {
        ObjGenerator* gen = AS_GENERATOR(source);
        if (gen->isCompleted) return false;
        Value nextArgs[2] = {source, NONE_VAL};
        Value item = builtinNext(2, nextArgs);
        if (gen->isCompleted) return false;
        *out = item;
        return true;
    }
    if (IS_LIST(source)) {
        ObjList* list = AS_LIST(source);
        if (it->cursor >= list->items.count) return false;
        *out = list->items.values[it->cursor++];
        return true;
    }
    if (IS_TUPLE(source)) {
        ObjTuple* tuple = AS_TUPLE(source);
        if (it->cursor >= tuple->items.count) return false;
        *out = tuple->items.values[it->cursor++];
        return true;
    }
    if (IS_SET(source)) {
        ObjSet* set = AS_SET(source);
        while (it->cursor < set->capacity) {
            int i = it->cursor++;
            if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                *out = set->entries[i].key;
                return true;
            }
        }
        return false;
    }
    if (IS_DICT(source)) {
        ObjDict* dict = AS_DICT(source);
        while (it->cursor < dict->capacity) {
            int i = it->cursor++;
            if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                *out = dict->entries[i].key;
                return true;
            }
        }
        return false;
    }
    if (IS_STRING(source)) {
        /* Yield codepoints, not bytes: this is the same unit len()/indexing
           use, so a non-ASCII character is one iteration item. */
        ObjString* str = AS_STRING(source);
        const char* chars = objStringChars(str);
        if (it->cursor >= str->length) return false;
        int span = rudyUtf8Span(chars + it->cursor, str->length - it->cursor);
        if (span < 1) span = 1;
        *out = OBJ_VAL(copyString(chars + it->cursor, span));
        it->cursor += span;
        return true;
    }
    if (IS_BYTES(source)) {
        ObjBytes* bytes = AS_BYTES(source);
        if (it->cursor >= bytes->length) return false;
        *out = INT_VAL((int64_t)bytes->bytes[it->cursor++]);
        return true;
    }
    if (IS_BYTEARRAY(source)) {
        ObjByteArray* bytes = AS_BYTEARRAY(source);
        if (it->cursor >= bytes->count) return false;
        *out = INT_VAL((int64_t)bytes->bytes[it->cursor++]);
        return true;
    }
    return false;
}

static Value builtinNumericExtreme(int argCount, Value* args, bool wantMax) {
    if (argCount == 0) {
        runtimeError(wantMax ? "max() requires an argument." :
                               "min() requires an argument.");
        return NONE_VAL;
    }
    Value best = NONE_VAL;
    bool hasBest = false;
    if (argCount == 1 && expressionIterSupported(args[0])) {
        RudyExpressionIterator it = {.source = args[0], .cursor = 0};
        bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
        if (rooted) gcProtectTemp(args[0]);
        Value item;
        while (expressionIterNext(&it, &item)) {
            if (!IS_NUMBER(item)) {
                if (rooted) gcPopTemps(1);
                runtimeError("min/max expects numeric elements.");
                return NONE_VAL;
            }
            if (!hasBest || (wantMax ? AS_NUMBER(item) > AS_NUMBER(best) :
                                       AS_NUMBER(item) < AS_NUMBER(best))) {
                best = item;
                hasBest = true;
            }
        }
        if (rooted) gcPopTemps(1);
        if (!hasBest) {
            runtimeError(wantMax ? "max() arg is an empty sequence." :
                                   "min() arg is an empty sequence.");
            return NONE_VAL;
        }
        return best;
    }
    for (int i = 0; i < argCount; ++i) {
        if (!IS_NUMBER(args[i])) {
            runtimeError("min/max expects numeric arguments or an iterable.");
            return NONE_VAL;
        }
        if (!hasBest || (wantMax ? AS_NUMBER(args[i]) > AS_NUMBER(best) :
                                   AS_NUMBER(args[i]) < AS_NUMBER(best))) {
            best = args[i];
            hasBest = true;
        }
    }
    return best;
}

/* min(iterable, key=..., default=...) / max(...) implementation used by the
 * keyword-call bridge (executeNativeCallKw). */
Value builtinExtremeWithKey(Value iterable, Value keyFn, Value defaultValue, bool wantMax) {
    if (!expressionIterSupported(iterable)) {
        runtimeError(wantMax ? "max() requires an iterable." : "min() requires an iterable.");
        return NONE_VAL;
    }
    ObjList* items = newList();
    push(OBJ_VAL(items));
    RudyExpressionIterator it = {.source = iterable, .cursor = 0};
    bool rooted = IS_GENERATOR(iterable);
    if (rooted) gcProtectTemp(iterable);
    Value item;
    while (expressionIterNext(&it, &item)) listAppend(items, item);
    if (rooted) gcPopTemps(1);
    if (vm.exceptionRaised) { pop(); return NONE_VAL; }
    if (items->items.count == 0) {
        pop();
        if (!IS_NONE(defaultValue)) return defaultValue;
        runtimeError(wantMax ? "max() arg is an empty sequence." : "min() arg is an empty sequence.");
        return NONE_VAL;
    }
    ObjList* keys = newList();
    push(OBJ_VAL(keys));
    for (int i = 0; i < items->items.count; i++) {
        Value itemKey = items->items.values[i];
        if (!IS_NONE(keyFn)) {
            itemKey = callRudyFunction(keyFn, 1, &items->items.values[i]);
            if (vm.exceptionRaised) { pop(); pop(); return NONE_VAL; }
        }
        listAppend(keys, itemKey);
    }
    int bestIdx = 0;
    for (int i = 1; i < keys->items.count; i++) {
        int cmp = 0;
        if (!rudySortKeyCompare(keys->items.values[i], keys->items.values[bestIdx], &cmp)) {
            pop(); pop();
            return NONE_VAL;
        }
        if (wantMax ? cmp > 0 : cmp < 0) bestIdx = i;
    }
    Value result = items->items.values[bestIdx];
    pop(); /* keys */
    pop(); /* items */
    return result;
}

static Value builtinMin(int argCount, Value* args) {
    return builtinNumericExtreme(argCount, args, false);
}
static Value builtinMax(int argCount, Value* args) {
    return builtinNumericExtreme(argCount, args, true);
}

static Value builtinSum(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2 || !expressionIterSupported(args[0])) {
        runtimeError("sum() expects an iterable and an optional numeric start.");
        return NONE_VAL;
    }
    Value start = (argCount == 2) ? args[1] : INT_VAL(0);
    if (!IS_NUMBER(start)) {
        runtimeError("sum() start must be numeric.");
        return NONE_VAL;
    }
    bool isFloat = IS_FLOAT(start);
    double sumFloat = isFloat ? AS_FLOAT(start) : 0.0;
    int64_t sumInt = isFloat ? 0 : AS_INT(start);
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (!IS_NUMBER(item)) {
            if (rooted) gcPopTemps(1);
            runtimeError("sum() requires numeric items.");
            return NONE_VAL;
        }
        if (IS_FLOAT(item)) {
            if (!isFloat) { sumFloat = (double)sumInt; isFloat = true; }
            sumFloat += AS_FLOAT(item);
        } else if (isFloat) {
            sumFloat += (double)AS_INT(item);
        } else {
            /* Integer summation uses explicit 2's-complement wrap, avoiding
             * signed-overflow UB. Future checked-arithmetic is out of scope. */
            sumInt = (int64_t)((uint64_t)sumInt + (uint64_t)AS_INT(item));
        }
    }
    if (rooted) gcPopTemps(1);
    return isFloat ? FLOAT_VAL(sumFloat) : INT_VAL(sumInt);
}

static Value builtinRound(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) { runtimeError("round() takes 1 or 2 arguments."); return NONE_VAL; }
    double val = AS_NUMBER(args[0]);
    int digits = (argCount == 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    if (digits == 0) return INT_VAL((int64_t)round(val));
    double factor = pow(10.0, digits);
    return FLOAT_VAL(round(val * factor) / factor);
}

Value builtinClock(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    static LARGE_INTEGER freq; static int init = 0;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    LARGE_INTEGER count; QueryPerformanceCounter(&count);
    return FLOAT_VAL((double)count.QuadPart / (double)freq.QuadPart);
#elif defined(__APPLE__) || defined(__linux__)
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return FLOAT_VAL((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
#else
    return FLOAT_VAL((double)clock() / CLOCKS_PER_SEC);
#endif
}

Value builtinTime(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u; u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
    return FLOAT_VAL((double)(u.QuadPart - 116444736000000000ULL) / 1e7);
#elif defined(__APPLE__) || defined(__linux__)
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
    return FLOAT_VAL((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
#else
    return FLOAT_VAL((double)time(NULL));
#endif
}

static Value builtinOpen(int argCount, Value* args) {
    if (argCount < 1) { runtimeError("open() requires at least 1 argument."); return NONE_VAL; }
    if (!IS_STRING(args[0])) { runtimeError("open() path must be a string."); return NONE_VAL; }
    const char* path = AS_CSTRING(args[0]);
    const char* mode = "r";
    const char* encoding = NULL;

    if (argCount >= 2 && IS_STRING(args[1])) {
        mode = AS_CSTRING(args[1]);
    }
    if (argCount >= 4 && IS_STRING(args[3])) {
        encoding = AS_CSTRING(args[3]);
    } else if (argCount >= 3 && IS_STRING(args[2])) {
        encoding = AS_CSTRING(args[2]);
    }

    // Validate mode to prevent MSVC CRT invalid parameter crash
    const char* validModes[] = {
        "r", "w", "a", "x",
        "rb", "wb", "ab", "xb",
        "r+", "w+", "a+", "x+",
        "rb+", "wb+", "ab+", "xb+", "r+b", "w+b", "a+b", "x+b",
        "rt", "wt", "at", "xt",
        "rt+", "wt+", "at+", "xt+", "r+t", "w+t", "a+t", "x+t",
        NULL
    };
    bool valid = false;
    for (int i = 0; validModes[i] != NULL; i++) {
        if (strcmp(mode, validModes[i]) == 0) {
            valid = true;
            break;
        }
    }
    if (!valid) {
        runtimeError("ValueError: invalid mode: '%s'", mode);
        return NONE_VAL;
    }

    FILE* file = fopen(path, mode);
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    ObjFile* objFile = newFile(file, path, mode);
    if (encoding != NULL) {
        if (objFile->encoding) free(objFile->encoding);
        objFile->encoding = _strdup(encoding);
    }
    return OBJ_VAL(objFile);
}

static Value builtinReadFile(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("readFile() takes 1 string argument.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        LARGE_INTEGER liSize;
        if (GetFileSizeEx(hFile, &liSize) && liSize.QuadPart >= 0) {
            DWORD size = (DWORD)liSize.QuadPart;
            char* buffer = ALLOCATE(char, size + 1);
            DWORD bytesRead = 0;
            if (ReadFile(hFile, buffer, size, &bytesRead, NULL)) {
                buffer[bytesRead] = '\0';
                CloseHandle(hFile);
                return OBJ_VAL(takeDynamicString(buffer, (int)bytesRead));
            }
            FREE_ARRAY(char, buffer, size + 1);
        }
        CloseHandle(hFile);
    }
#endif

    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    fseek(file, 0L, SEEK_END);
    long sizeSigned = ftell(file);
    rewind(file);
    if (sizeSigned < 0) {
        fclose(file);
        return OBJ_VAL(copyString("", 0));
    }
    size_t size = (size_t)sizeSigned;

    char* buffer = ALLOCATE(char, size + 1);
    size_t bytes = fread(buffer, sizeof(char), size, file);
    buffer[bytes] = '\0';
    fclose(file);
    return OBJ_VAL(takeDynamicString(buffer, (int)bytes));
}

static Value builtinWriteFile(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("writeFile() takes 2 string arguments.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjString* content = AS_STRING(args[1]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        DWORD bytesWritten = 0;
        WriteFile(hFile, objStringChars(content), (DWORD)content->length, &bytesWritten, NULL);
        CloseHandle(hFile);
        return BOOL_VAL(true);
    }
#endif

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        runtimeError("Could not open file '%s' for writing.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    fwrite(objStringChars(content), sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

static Value builtinAppendFile(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("appendFile() takes 2 string arguments.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjString* content = AS_STRING(args[1]);

#ifdef _WIN32
    HANDLE hFile = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ, NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile != INVALID_HANDLE_VALUE) {
        SetFilePointer(hFile, 0, NULL, FILE_END);
        DWORD bytesWritten = 0;
        WriteFile(hFile, objStringChars(content), (DWORD)content->length, &bytesWritten, NULL);
        CloseHandle(hFile);
        return BOOL_VAL(true);
    }
#endif

    FILE* file = fopen(path, "ab");
    if (file == NULL) {
        runtimeError("Could not open file '%s' for appending.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    fwrite(objStringChars(content), sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

/* Byte-exact file I/O.
 *
 * readFile()/writeFile() route text through the codepoint layer, which is
 * right for source code and documents but lossy for arbitrary binary data
 * (a valid UTF-8 byte triple collapses into one codepoint, and non-ASCII
 * bytes are re-encoded on write).  These natives move the bytes untouched so
 * disk images, ELF blobs, archives and firmware can be produced by Rudy
 * itself instead of an external host script. */
static Value builtinReadFileBytes(int argCount, Value* args) {
    if (argCount != 1 || !IS_STRING(args[0])) {
        runtimeError("readFileBytes() takes 1 string argument.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    if (fseek(file, 0L, SEEK_END) != 0) {
        fclose(file);
        runtimeError("Could not seek file '%s'.", path);
        return NONE_VAL;
    }
    long sizeSigned = ftell(file);
    rewind(file);
    if (sizeSigned <= 0) {
        fclose(file);
        return OBJ_VAL(allocateBytes(NULL, 0));
    }
    size_t size = (size_t)sizeSigned;
    /* malloc, not ALLOCATE: this staging buffer is not a GC object and must
     * stay valid across the allocation inside allocateBytes(). */
    uint8_t* buffer = (uint8_t*)malloc(size);
    if (buffer == NULL) {
        fclose(file);
        runtimeError("Out of memory reading '%s'.", path);
        return NONE_VAL;
    }
    size_t got = fread(buffer, 1, size, file);
    fclose(file);
    ObjBytes* out = allocateBytes(buffer, (int)got);
    free(buffer);
    return OBJ_VAL(out);
}

static Value builtinWriteFileBytes(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0])) {
        runtimeError("writeFileBytes() takes a path and a bytes-like value.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    Value src = args[1];
    uint8_t* scratch = NULL;
    int length = 0;
    const uint8_t* data = NULL;

    if (IS_BYTES(src)) {
        ObjBytes* b = AS_BYTES(src);
        data = b->bytes;
        length = b->length;
    } else if (IS_BYTEARRAY(src)) {
        ObjByteArray* b = AS_BYTEARRAY(src);
        data = b->bytes;
        length = b->count;
    } else if (IS_STRING(src)) {
        /* Raw string bytes: a multi-byte codepoint is written as its
         * existing UTF-8 encoding, which is exactly what is stored. */
        ObjString* s = AS_STRING(src);
        data = (const uint8_t*)objStringChars(s);
        length = s->length;
    } else if (IS_LIST(src)) {
        ObjList* list = AS_LIST(src);
        length = list->items.count;
        if (length > 0) {
            scratch = (uint8_t*)malloc((size_t)length);
            if (scratch == NULL) {
                runtimeError("Out of memory building the byte buffer.");
                return NONE_VAL;
            }
            for (int i = 0; i < length; i++) {
                Value v = list->items.values[i];
                int64_t n = IS_INT(v) ? AS_INT(v) : (int64_t)AS_NUMBER(v);
                if (n < 0) n = 0;
                if (n > 255) n = 255;
                scratch[i] = (uint8_t)n;
            }
            data = scratch;
        }
    } else {
        runtimeError("writeFileBytes() expects bytes, bytearray, string or list of ints.");
        return NONE_VAL;
    }

    FILE* file = fopen(path, "wb");
    if (file == NULL) {
        if (scratch != NULL) free(scratch);
        runtimeError("Could not open file '%s' for writing.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    size_t written = (length > 0) ? fwrite(data, 1, (size_t)length, file) : 0;
    fclose(file);
    if (scratch != NULL) free(scratch);
    return INT_VAL((int64_t)written);
}

static Value builtinExit(int argCount, Value* args) {
    int code = 0;
    if (argCount >= 1 && IS_INT(args[0])) code = (int)AS_INT(args[0]);
    exit(code);
#if !defined(_MSC_VER)
    return NONE_VAL;
#endif
}

/* Resume a suspended native generator with the value of the previous
 * yield expression. next() sends None. send(value) supplies value. */
static Value resumeNativeGenerator(ObjGenerator* gen, Value receiver,
                                   Value sendValue, bool hasDefault, Value defaultValue) {
    if (gen->isCompleted) {
        if (hasDefault) return defaultValue;
        runtimeError("StopIteration: generator is exhausted.");
        return NONE_VAL;
    }
    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow while resuming generator.");
        return NONE_VAL;
    }
    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = gen->closure;
    frame->generator = gen;
    frame->ip = gen->closure->function->chunk.code + gen->ipOffset;
    frame->slots = vm.stackTop;
    frame->globals = (gen->closure->module != NULL) ? &gen->closure->module->globals : &vm.globals;
    gcProtectTemp(receiver); /* KI-27 (T33): the generator may live in an unrooted
                               * C local (builtinList loop); OP_YIELD growth
                               * would free frameSlots mid-realloc */
    if (gen->frameSlots != NULL) {
        for (int i = 0; i < gen->slotCount; i++) push(gen->frameSlots[i]);
    } else {
        push(OBJ_VAL(gen));
        for (int i = 1; i < gen->closure->function->arity; i++) push(NONE_VAL);
    }
    if (gen->ipOffset != 0) push(sendValue);
    InterpretResult res = run();
    gcPopTemps(1); /* KI-27 (T33) */
    if (res == INTERPRET_OK) {
        Value yielded = pop();
        if (!gen->isCompleted) return yielded;
        if (hasDefault) return defaultValue;
        runtimeError("StopIteration: generator is exhausted.");
        return NONE_VAL;
    }
    if (hasDefault) return defaultValue;
    return NONE_VAL;
}

Value builtinNext(int argc, Value* args) {
    if (argc < 1 || argc > 2) {
        runtimeError("TypeError: next() takes 1 or 2 arguments.");
        return NONE_VAL;
    }
    if (IS_ITERATOR(args[0])) {
        Value item = NONE_VAL;
        if (nativeIteratorRead(AS_ITERATOR(args[0]), &item)) return item;
        if (vm.exceptionRaised) return NONE_VAL;
        if (argc == 2) return args[1];
        runtimeError("StopIteration: iterator is exhausted.");
        return NONE_VAL;
    }
    if (IS_INSTANCE(args[0])) {
        ObjInstance* inst = AS_INSTANCE(args[0]);
        ObjString* nextName = copyString("__next__", 8);
        Value m = NONE_VAL;
        for (int _i = 0; _i < inst->klass->mroCount; _i++) {
            ObjClass* k = inst->klass->mro[_i];
            if (tableGet(&k->methods, nextName, &m)) {
                Value* before = vm.stackTop;
                int savedHandlers = vm.tryHandlerCount;
                if (vm.tryHandlerCount < TRY_HANDLERS_MAX) {
                    TryHandler* h = &vm.tryHandlers[vm.tryHandlerCount++];
                    h->frameIndex = vm.frameCount;
                    h->catchIp = NULL;
                    h->stackTop = before;
                    h->activeExceptionCount = vm.activeExceptionCount;
                    h->exType = copyString("StopIteration", 13);
                }
                Value res = NONE_VAL;
                bool ok = false;
                if (IS_NATIVE(m)) {
                    ok = vmInvokeDunder0(args[0], "__next__", &res);
                } else {
                    push(args[0]);
                    ok = callValue(m, 0) && run() == INTERPRET_OK;
                    if (ok) res = pop();
                }
                bool exOccurred = (vm.tryHandlerCount == savedHandlers);
                if (vm.tryHandlerCount > savedHandlers) vm.tryHandlerCount = savedHandlers;
                if (ok && !exOccurred) return res;
                while (vm.stackTop > before) pop();
                if (argc >= 2) return args[1];
                runtimeError("StopIteration: iterator is exhausted.");
                return NONE_VAL;
            }
        }
    }
    if (!IS_GENERATOR(args[0])) {
        runtimeError("next() requires a generator or iterator object.");
        return NONE_VAL;
    }
    Value defaultValue = argc == 2 ? args[1] : NONE_VAL;
    return resumeNativeGenerator(AS_GENERATOR(args[0]), args[0], NONE_VAL,
                                 argc == 2, defaultValue);
}

Value builtinGeneratorSend(int argc, Value* args) {
    if (argc != 2 || !IS_GENERATOR(args[0])) {
        runtimeError("TypeError: generator.send() requires a generator and a value.");
        return NONE_VAL;
    }
    ObjGenerator* gen = AS_GENERATOR(args[0]);
    if (gen->ipOffset == 0 && !IS_NONE(args[1]) && !gen->isCompleted) {
        runtimeError("TypeError: can't send non-None value to a just-started generator");
        return NONE_VAL;
    }
    return resumeNativeGenerator(gen, args[0], args[1], false, NONE_VAL);
}

static Value builtinIter(int argc, Value* args) {
    if (argc != 1) {
        runtimeError("TypeError: iter() requires exactly 1 argument.");
        return NONE_VAL;
    }
    Value v = args[0];
    if (IS_GENERATOR(v) || IS_ITERATOR(v)) return v;
    if (IS_INSTANCE(v)) {
        Value it = NONE_VAL;
        if (vmInvokeDunder0(v, "__iter__", &it)) return it;
        if (vm.exceptionRaised) return NONE_VAL;
        runtimeError("TypeError: object is not iterable.");
        return NONE_VAL;
    }
    if (IS_LIST(v) || IS_TUPLE(v) || IS_DICT(v) || IS_SET(v) || IS_STRING(v)) {
        ObjIterator* it = newIterator(RUDY_ITER_COLLECTION);
        push(OBJ_VAL(it));
        writeValueArray(&it->sources, v);
        /* ordinal is only used by RUDY_ITER_ENUMERATE outside collection
           mode, so reuse it to capture the expected collection size. */
        if (IS_DICT(v)) it->ordinal = AS_DICT(v)->count;
        else if (IS_SET(v)) it->ordinal = AS_SET(v)->count;
        pop();
        return OBJ_VAL(it);
    }
    runtimeError("TypeError: object is not iterable.");
    return NONE_VAL;
}

Value builtinBytes(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateBytes(NULL, 0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) { runtimeError("ValueError: negative count"); return NONE_VAL; }
        return OBJ_VAL(allocateBytes(NULL, length));
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        return OBJ_VAL(allocateBytes((const uint8_t*)objStringChars(str), str->length));
    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->length));
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->count));
    } else if (IS_MEMORYVIEW(arg)) {
        ObjMemoryView* mv = AS_MEMORYVIEW(arg);
        int64_t len = mv->nbytes;
        uint8_t* buffer = (uint8_t*)malloc((size_t)(len > 0 ? len : 1));
        if (buffer == NULL) { runtimeError("Out of memory converting memoryview to bytes."); return NONE_VAL; }
        if (!memoryViewCopyBytes(arg, buffer)) { free(buffer); return NONE_VAL; }
        ObjBytes* out = allocateBytes(buffer, (int)len);
        free(buffer);
        return OBJ_VAL(out);
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjBytes* b = allocateBytes(NULL, list->items.count);
        for (int i = 0; i < list->items.count; i++) {
            b->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(b);
    }
    { runtimeError("TypeError: cannot convert argument to bytes"); return NONE_VAL; }
}


Value builtinComplex(int argCount, Value* args) {
    if (argCount == 0) return OBJ_VAL(allocateComplex(0.0, 0.0));
    if (argCount == 1) {
        if (IS_NUMBER(args[0])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), 0.0));
        if (IS_COMPLEX(args[0])) return args[0];
        runtimeError("complex() arg must be a string or a number");
        return NONE_VAL;
    }
    if (argCount == 2) {
        if (IS_NUMBER(args[0]) && IS_NUMBER(args[1])) return OBJ_VAL(allocateComplex(AS_NUMBER(args[0]), AS_NUMBER(args[1])));
        runtimeError("complex() args must be numbers");
        return NONE_VAL;
    }
    runtimeError("complex() takes at most 2 arguments");
    return NONE_VAL;
}

Value builtinByteArray(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(allocateByteArray(0));
    }
    Value arg = args[0];
    if (IS_INT(arg)) {
        int length = (int)AS_NUMBER(arg);
        if (length < 0) { runtimeError("ValueError: negative count"); return NONE_VAL; }
        ObjByteArray* ba = allocateByteArray(length);
        ba->count = length;
        return OBJ_VAL(ba);
    } else if (IS_STRING(arg)) {
        ObjString* str = AS_STRING(arg);
        ObjByteArray* ba = allocateByteArray(str->length);
        ba->count = str->length;
        memcpy(ba->bytes, objStringChars(str), str->length);
        return OBJ_VAL(ba);
    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        ObjByteArray* ba = allocateByteArray(src->length);
        ba->count = src->length;
        if (src->length > 0) memcpy(ba->bytes, src->bytes, src->length);
        return OBJ_VAL(ba);
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        ObjByteArray* ba = allocateByteArray(src->count);
        ba->count = src->count;
        if (src->count > 0) memcpy(ba->bytes, src->bytes, src->count);
        return OBJ_VAL(ba);
    } else if (IS_MEMORYVIEW(arg)) {
        ObjMemoryView* mv = AS_MEMORYVIEW(arg);
        int64_t len = mv->nbytes;
        uint8_t* buffer = (uint8_t*)malloc((size_t)(len > 0 ? len : 1));
        if (buffer == NULL) { runtimeError("Out of memory converting memoryview to bytearray."); return NONE_VAL; }
        if (!memoryViewCopyBytes(arg, buffer)) { free(buffer); return NONE_VAL; }
        ObjByteArray* ba = allocateByteArray((int)len);
        ba->count = (int)len;
        if (len > 0) memcpy(ba->bytes, buffer, (size_t)len);
        free(buffer);
        return OBJ_VAL(ba);
    } else if (IS_LIST(arg)) {
        ObjList* list = AS_LIST(arg);
        ObjByteArray* ba = allocateByteArray(list->items.count);
        ba->count = list->items.count;
        for (int i = 0; i < list->items.count; i++) {
            ba->bytes[i] = (uint8_t)AS_NUMBER(list->items.values[i]);
        }
        return OBJ_VAL(ba);
    }
    { runtimeError("TypeError: cannot convert argument to bytearray"); return NONE_VAL; }
}

Value builtinList(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1) {
        Value v = args[0];
        if (IS_LIST(v)) {
            ObjList* src = AS_LIST(v);
            for (int i = 0; i < src->items.count; i++) listAppend(list, src->items.values[i]);
        } else if (IS_STRING(v)) {
            /* Iterate code points (len(s)/s[i] semantics), not UTF-8 bytes. */
            ObjString* s = AS_STRING(v);
            const char* chars = objStringChars(s);
            int i = 0;
            while (i < s->length) {
                int span = rudyUtf8Span(chars + i, s->length - i);
                if (span < 1) span = 1;
                listAppend(list, OBJ_VAL(copyString(chars + i, span)));
                i += span;
            }
        } else if (IS_DICT(v)) {
            ObjDict* d = AS_DICT(v);
            for (int i = 0; i < d->capacity; i++) {
                if (d->entries[i].isOccupied && !d->entries[i].isTombstone) listAppend(list, d->entries[i].key);
            }
        } else if (IS_SET(v)) {
            /* Set bitwise operators already yield proper sets; list(set)
               must iterate occupied keys instead of returning []. */
            ObjSet* source = AS_SET(v);
            for (int i = 0; i < source->capacity; ++i) {
                if (source->entries[i].isOccupied && !source->entries[i].isTombstone) {
                    listAppend(list, source->entries[i].key);
                }
            }
        } else if (IS_ITERATOR(v)) {
            ObjIterator* it = AS_ITERATOR(v);
            Value item = NONE_VAL;
            while (nativeIteratorRead(it, &item)) {
                gcProtectTemp(item);
                listAppend(list, item);
                gcPopTemps(1);
            }
            if (vm.exceptionRaised) {
                /* The error handler has already restored the operand stack;
                   do not pop the previously rooted output list. */
                return NONE_VAL;
            }
        } else if (IS_GENERATOR(v)) {
            ObjGenerator* gen = AS_GENERATOR(v);
            while (!gen->isCompleted) {
                Value nextArgs[2] = {v, NONE_VAL};
                Value item = builtinNext(2, nextArgs);
                if (!gen->isCompleted) listAppend(list, item);
            }
        } else if (IS_INSTANCE(v)) {
            Value it = builtinIter(1, &v);
            if (IS_GENERATOR(it)) {
                push(it); /* KI-27 (T33): root the iterator across listAppend growths */
                ObjGenerator* gen = AS_GENERATOR(it);
                while (!gen->isCompleted) {
                    Value nextArgs[2] = {it, NONE_VAL};
                    Value item = builtinNext(2, nextArgs);
                    if (!gen->isCompleted) listAppend(list, item);
                }
                pop();
            } else if (IS_LIST(it) && it.as.obj != (Obj*)list) {
                ObjList* src = AS_LIST(it);
                for (int i = 0; i < src->items.count; i++) listAppend(list, src->items.values[i]);
            } else if (IS_INSTANCE(it)) {
                Value sentinel = OBJ_VAL(copyString("__STOP__", 8));
                push(sentinel);
                push(it); /* KI-27 (T33): root the iterator across the loop */
                for (;;) {
                    Value callArgs[2] = { it, sentinel };
                    Value item = builtinNext(2, callArgs);
                    if (valuesEqual(item, sentinel)) break;
                    listAppend(list, item);
                }
                pop();
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(list);
}

static Value builtinDict(int argCount, Value* args);
static Value builtinFrozendict(int argCount, Value* args) {
    if (argCount > 1) {
        runtimeError("TypeError: frozendict() accepts at most one positional argument.");
        return NONE_VAL;
    }
    if (argCount == 1 && !IS_DICT(args[0]) && !IS_LIST(args[0]) && !IS_TUPLE(args[0])) {
        runtimeError("TypeError: frozendict() expects a mapping or sequence of pairs.");
        return NONE_VAL;
    }
    Value result = builtinDict(argCount, args);
    if (vm.exceptionRaised || !IS_DICT(result)) return NONE_VAL;
    push(result);
    AS_DICT(result)->isFrozen = true;
    pop();
    return result;
}

static Value builtinDict(int argCount, Value* args) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    if (argCount >= 1) {
        Value v = args[0];
        if (IS_DICT(v)) {
            ObjDict* src = AS_DICT(v);
            for (int i = 0; i < src->capacity; i++) {
                if (src->entries[i].isOccupied && !src->entries[i].isTombstone) dictSet(dict, src->entries[i].key, src->entries[i].value);
            }
        } else if (IS_LIST(v) || IS_TUPLE(v) || IS_GENERATOR(v)) {
            if (IS_GENERATOR(v)) gcProtectTemp(v);
            ObjList* src = IS_LIST(v) ? AS_LIST(v) : NULL;
            ObjTuple* tup = IS_TUPLE(v) ? AS_TUPLE(v) : NULL;
            int index = 0;
            for (;;) {
                Value item;
                if (src || tup) {
                    ValueArray* items = src ? &src->items : &tup->items;
                    if (index >= items->count) break;
                    item = items->values[index++];
                } else {
                    if (AS_GENERATOR(v)->isCompleted) break;
                    Value nextArgs[2] = {v, NONE_VAL};
                    item = builtinNext(2, nextArgs);
                    if (AS_GENERATOR(v)->isCompleted) break;
                }
                if (IS_LIST(item)) {
                    ObjList* pair = AS_LIST(item);
                    if (pair->items.count >= 2) dictSet(dict, pair->items.values[0], pair->items.values[1]);
                } else if (IS_TUPLE(item)) {
                    ObjTuple* pair = AS_TUPLE(item);
                    if (pair->items.count >= 2) dictSet(dict, pair->items.values[0], pair->items.values[1]);
                }
            }
            if (IS_GENERATOR(v)) gcPopTemps(1);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value builtinTuple(int argCount, Value* args) {
    if (argCount == 0) {
        return OBJ_VAL(newTuple(0));
    }
    if (argCount == 1) {
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            ObjTuple* tuple = newTuple(list->items.count);
            for (int i = 0; i < list->items.count; i++) {
                tuple->items.values[i] = list->items.values[i];
            }
            return OBJ_VAL(tuple);
        }
        if (IS_TUPLE(args[0])) {
            return args[0];
        }
        if (IS_SET(args[0])) {
            ObjSet* set = AS_SET(args[0]);
            ObjTuple* tuple = newTuple(set->count);
            int idx = 0;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    tuple->items.values[idx++] = set->entries[i].key;
                }
            }
            return OBJ_VAL(tuple);
        }
        if (IS_STRING(args[0])) {
            ObjString* str = AS_STRING(args[0]);
            const char* chars = objStringChars(str);
            int64_t count = rudyUtf8Count(chars, str->length);
            ObjTuple* tuple = newTuple((int)count);
            int i = 0;
            int idx = 0;
            while (i < str->length) {
                int span = rudyUtf8Span(chars + i, str->length - i);
                if (span < 1) span = 1;
                tuple->items.values[idx++] = OBJ_VAL(copyString(chars + i, span));
                i += span;
            }
            return OBJ_VAL(tuple);
        }
    }
    return OBJ_VAL(newTuple(0));
}

static Value builtinSet(int argCount, Value* args) {
    ObjSet* set = newSet();
    push(OBJ_VAL(set));

    if (argCount >= 1) {
        if (IS_LIST(args[0])) {
            ObjList* list = AS_LIST(args[0]);
            for (int i = 0; i < list->items.count; i++) setSet(set, list->items.values[i]);
        } else if (IS_TUPLE(args[0])) {
            ObjTuple* tuple = AS_TUPLE(args[0]);
            for (int i = 0; i < tuple->items.count; i++) setSet(set, tuple->items.values[i]);
        } else if (IS_GENERATOR(args[0])) {
            Value genVal = args[0];
            ObjGenerator* gen = AS_GENERATOR(genVal);
            gcProtectTemp(genVal);
            while (!gen->isCompleted) {
                Value nextArgs[2] = {genVal, NONE_VAL};
                Value item = builtinNext(2, nextArgs);
                if (!gen->isCompleted) setSet(set, item);
            }
            gcPopTemps(1);
        } else if (IS_SET(args[0])) {
            ObjSet* src = AS_SET(args[0]);
            for (int i = 0; i < src->capacity; i++) {
                if (src->entries[i].isOccupied && !src->entries[i].isTombstone) {
                    setSet(set, src->entries[i].key);
                }
            }
        } else if (IS_STRING(args[0])) {
            ObjString* str = AS_STRING(args[0]);
            const char* chars = objStringChars(str);
            int i = 0;
            while (i < str->length) {
                int span = rudyUtf8Span(chars + i, str->length - i);
                if (span < 1) span = 1;
                setSet(set, OBJ_VAL(copyString(chars + i, span)));
                i += span;
            }
        }
    }
    pop(); // set
    return OBJ_VAL(set);
}

/* Preserve the public Rudy .rdy API: historically enumerate/zip produce
 * lists of list rows. Strict Python (.py/--python) gets a stateful iterator. */
static bool builtinStrictPython(void) {
    return vm.frameCount > 0 && vm.frames[vm.frameCount - 1].closure != NULL &&
           vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
}

static Value legacyPairIteratorToList(Value iteratorValue) {
    gcProtectTemp(iteratorValue);
    ObjList* result = newList();
    push(OBJ_VAL(result));
    Value element;
    while (nativeIteratorRead(AS_ITERATOR(iteratorValue), &element)) {
        gcProtectTemp(element);
        ObjTuple* tuple = AS_TUPLE(element);
        ObjList* row = newList();
        push(OBJ_VAL(row));
        for (int i = 0; i < tuple->items.count; ++i) {
            listAppend(row, tuple->items.values[i]);
        }
        listAppend(result, OBJ_VAL(row));
        pop();
        gcPopTemps(1);
    }
    pop();
    gcPopTemps(1);
    return vm.exceptionRaised ? NONE_VAL : OBJ_VAL(result);
}

static Value builtinEnumerate(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2 ||
        (argCount == 2 && !IS_INT(args[1]))) {
        runtimeError("TypeError: enumerate() requires iterable and optional integer start.");
        return NONE_VAL;
    }
    Value source = builtinIter(1, args);
    if (vm.exceptionRaised) return NONE_VAL;
    gcProtectTemp(source);
    ObjIterator* result = newIterator(RUDY_ITER_ENUMERATE);
    push(OBJ_VAL(result));
    writeValueArray(&result->sources, source);
    result->ordinal = argCount == 2 ? AS_INT(args[1]) : 0;
    pop();
    gcPopTemps(1);
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static bool pendingZipStrict = false;
void builtinZipSetStrictNext(bool strict) { pendingZipStrict = strict; }

static Value builtinZip(int argCount, Value* args) {
    if (argCount > 32) {
        runtimeError("TypeError: zip() supports up to 32 iterables.");
        return NONE_VAL;
    }
    bool strict = pendingZipStrict;
    pendingZipStrict = false;
    ObjIterator* result = newIterator(RUDY_ITER_ZIP);
    push(OBJ_VAL(result));
    if (strict) result->ordinal = 1;
    for (int i = 0; i < argCount; ++i) {
        Value source = builtinIter(1, &args[i]);
        if (vm.exceptionRaised) {
            pop();
            return NONE_VAL;
        }
        writeValueArray(&result->sources, source);
    }
    pop();
    Value value = OBJ_VAL(result);
    return builtinStrictPython() ? value : legacyPairIteratorToList(value);
}

static Value builtinAny(int argCount, Value* args) {
    if (argCount != 1 || !expressionIterSupported(args[0])) {
        runtimeError("any() expects one iterable.");
        return NONE_VAL;
    }
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (isTruthy(item)) {
            if (rooted) gcPopTemps(1);
            return BOOL_VAL(true);
        }
    }
    if (rooted) gcPopTemps(1);
    return BOOL_VAL(false);
}

static Value builtinAll(int argCount, Value* args) {
    if (argCount != 1 || !expressionIterSupported(args[0])) {
        runtimeError("all() expects one iterable.");
        return NONE_VAL;
    }
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]) || IS_STRING(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) {
        if (!isTruthy(item)) {
            if (rooted) gcPopTemps(1);
            return BOOL_VAL(false);
        }
    }
    if (rooted) gcPopTemps(1);
    return BOOL_VAL(true);
}

static bool checkIsInstance(Value val, Value typeVal) {
    // Handle tuple-as-type-union: isinstance(x, (int, str)) where typeVal is OBJ_TUPLE
    if (IS_TUPLE(typeVal)) {
        ObjTuple* typeTup = AS_TUPLE(typeVal);
        for (int i = 0; i < typeTup->items.count; i++) {
            if (checkIsInstance(val, typeTup->items.values[i])) {
                return true;
            }
        }
        return false;
    }
    if (IS_LIST(typeVal)) {
        ObjList* typeList = AS_LIST(typeVal);
        // Direct candidate match (list / union of types)
        for (int i = 0; i < typeList->items.count; i++) {
            if (checkIsInstance(val, typeList->items.values[i])) {
                return true;
            }
        }
        // If val is a list or tuple, check element type specification (e.g. [int], [[int]])
        ObjList* valItems = NULL;
        if (IS_LIST(val)) valItems = AS_LIST(val);
        else if (IS_TUPLE(val)) valItems = (ObjList*)AS_TUPLE(val); // ObjTuple has items first
        if (valItems != NULL && typeList->items.count > 0) {
            bool allMatch = true;
            for (int j = 0; j < valItems->items.count; j++) {
                bool itemMatch = false;
                for (int i = 0; i < typeList->items.count; i++) {
                    if (checkIsInstance(valItems->items.values[j], typeList->items.values[i])) {
                        itemMatch = true;
                        break;
                    }
                }
                if (!itemMatch) {
                    allMatch = false;
                    break;
                }
            }
            if (allMatch) return true;
        }
        return false;
    }

    if (IS_STRING(typeVal)) {
        const char* t = AS_CSTRING(typeVal);
        if (strcmp(t, "int") == 0) return IS_INT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(t, "float") == 0) return IS_FLOAT(val);
        if (strcmp(t, "number") == 0) return IS_INT(val) || IS_FLOAT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(t, "str") == 0 || strcmp(t, "string") == 0) return IS_STRING(val);
        if (strcmp(t, "bool") == 0) return IS_BOOL(val);
        if (strcmp(t, "list") == 0 || strcmp(t, "List") == 0 || strncmp(t, "List[", 5) == 0) return IS_LIST(val);
        if (strcmp(t, "tuple") == 0 || strcmp(t, "Tuple") == 0 || strncmp(t, "Tuple[", 6) == 0) return IS_TUPLE(val) || IS_LIST(val);
        if (strcmp(t, "dict") == 0 || strcmp(t, "Dict") == 0 || strncmp(t, "Dict[", 5) == 0) return IS_DICT(val);
        if (strcmp(t, "set") == 0 || strcmp(t, "Set") == 0) return IS_SET(val);
        if (strcmp(t, "tensor") == 0) return IS_TENSOR(val);
        if (strcmp(t, "none") == 0 || strcmp(t, "NoneType") == 0) return IS_NONE(val);
        if (strcmp(t, "function") == 0) return IS_CLOSURE(val) || IS_NATIVE(val) || IS_FUNCTION(val);
        if (strcmp(t, "object") == 0) return IS_INSTANCE(val);
        return false;
    }

    if (IS_NATIVE(typeVal)) {
        ObjNative* nat = AS_NATIVE(typeVal);
        const char* name = nat->name ? objStringChars(nat->name) : "";
        if (strcmp(name, "int") == 0) return IS_INT(val) || IS_BOOL(val) || IS_BIGINT(val);
        if (strcmp(name, "float") == 0) return IS_FLOAT(val);
        if (strcmp(name, "str") == 0) return IS_STRING(val);
        if (strcmp(name, "bool") == 0) return IS_BOOL(val);
        if (strcmp(name, "list") == 0 || strcmp(name, "List") == 0) return IS_LIST(val);
        if (strcmp(name, "tuple") == 0 || strcmp(name, "Tuple") == 0) return IS_TUPLE(val) || IS_LIST(val);
        if (strcmp(name, "dict") == 0 || strcmp(name, "Dict") == 0) return IS_DICT(val);
        if (strcmp(name, "set") == 0 || strcmp(name, "Set") == 0) return IS_SET(val);
        if (strcmp(name, "Any") == 0) return true;
        if (strcmp(name, "tensor") == 0) return IS_TENSOR(val);
        return false;
    }

    if (IS_CLASS(typeVal) && IS_INSTANCE(val)) {
        ObjClass* targetClass = AS_CLASS(typeVal);
        ObjClass* _kstart = AS_INSTANCE(val)->klass;
        for (int _i = 0; _i < _kstart->mroCount; _i++) {
            ObjClass* k = _kstart->mro[_i];
            if (k == targetClass) return true;
        }
        return false;
    }

    return false;
}

static Value builtinIsinstance(int argCount, Value* args) {
    if (argCount < 2) return BOOL_VAL(false);
    return BOOL_VAL(checkIsInstance(args[0], args[1]));
}

/* Stable O(n log n) sort shared by sorted() and list.sort().
 * Decorate once so key() is never rerun during comparisons; keep all key
 * objects anchored in a Rudy list while the VM garbage collector can run. */
typedef struct {
    Value item;
    Value key;
} RudySortEntry;

static bool rudySortKeyCompare(Value a, Value b, int* cmp) {
    if ((IS_NUMBER(a) || IS_BOOL(a)) && (IS_NUMBER(b) || IS_BOOL(b))) {
        double x=IS_BOOL(a)?(AS_BOOL(a)?1.0:0.0):AS_NUMBER(a);
        double y=IS_BOOL(b)?(AS_BOOL(b)?1.0:0.0):AS_NUMBER(b);
        *cmp=(x>y)-(x<y);
        return true;
    }
    if (IS_STRING(a) && IS_STRING(b)) {
        ObjString* x=AS_STRING(a);
        ObjString* y=AS_STRING(b);
        size_t limit=(size_t)(x->length<y->length?x->length:y->length);
        int result=memcmp(x->chars,y->chars,limit);
        if (result==0) result=(x->length>y->length)-(x->length<y->length);
        *cmp=(result>0)-(result<0);
        return true;
    }
    runtimeError("TypeError: sort keys are not mutually comparable.");
    return false;
}

static bool rudyStableMergeSort(RudySortEntry* data, RudySortEntry* tmp, int lo, int hi, bool reverse) {
    if (hi-lo<2) return true;
    int mid=lo+(hi-lo)/2;
    if (!rudyStableMergeSort(data,tmp,lo,mid,reverse) ||
        !rudyStableMergeSort(data,tmp,mid,hi,reverse)) return false;
    int left=lo,right=mid;
    for (int out=lo;out<hi;out++) {
        if (left==mid) tmp[out]=data[right++];
        else if (right==hi) tmp[out]=data[left++];
        else {
            int cmp=0;
            if (!rudySortKeyCompare(data[left].key,data[right].key,&cmp)) return false;
            if (reverse) cmp=-cmp;
            tmp[out]=(cmp<=0)?data[left++]:data[right++];
        }
    }
    memcpy(data+lo,tmp+lo,(size_t)(hi-lo)*sizeof(RudySortEntry));
    return true;
}

bool rudySortList(ObjList* list, Value keyFn, bool reverse) {
    int n=list->items.count;
    if (!IS_NONE(keyFn) && !IS_NATIVE(keyFn) && !IS_CLOSURE(keyFn) && !IS_FUNCTION(keyFn)) {
        runtimeError("TypeError: sort key must be callable or None.");
        return false;
    }
    if (n<1) return true;
    RudySortEntry* items=(RudySortEntry*)malloc((size_t)n*sizeof(RudySortEntry));
    RudySortEntry* scratch=(RudySortEntry*)malloc((size_t)n*sizeof(RudySortEntry));
    if (!items || !scratch) {
        free(items);free(scratch);
        runtimeError("MemoryError: could not allocate sort scratch space.");
        return false;
    }
    ObjList* keys=newList();
    push(OBJ_VAL(keys));
    bool ok=true;
    for(int i=0;i<n;i++) {
        Value item=list->items.values[i];
        Value sortKey=item;
        if (!IS_NONE(keyFn)) {
            sortKey=callRudyFunction(keyFn,1,&item);
            if (vm.exceptionRaised) {ok=false;break;}
        }
        items[i].item=item;
        items[i].key=sortKey;
        listAppend(keys,sortKey);
    }
    if (ok && list->items.count!=n) {
        runtimeError("ValueError: list modified during sort key evaluation.");
        ok=false;
    }
    if (ok) ok=rudyStableMergeSort(items,scratch,0,n,reverse);
    if (ok) {
        for (int i=0;i<n;i++) list->items.values[i]=items[i].item;
    }
    pop();
    free(items);
    free(scratch);
    return ok;
}

static Value builtinSorted(int argCount, Value* args) {
    if (argCount<1 || argCount>3 || !expressionIterSupported(args[0])) {
        runtimeError("TypeError: sorted() requires an iterable and optional key/reverse.");
        return NONE_VAL;
    }
    Value key=NONE_VAL;
    bool reverse=false;
    if (argCount>=2) {
        if (IS_BOOL(args[1])) reverse=AS_BOOL(args[1]); /* Rudy legacy API */
        else key=args[1];
    }
    if (argCount==3) {
        if (!IS_BOOL(args[2])) {
            runtimeError("TypeError: sorted() reverse must be bool.");
            return NONE_VAL;
        }
        reverse=AS_BOOL(args[2]);
    }
    /* Materialize any supported iterable (list, tuple, set, dict keys, str,
       bytes, generator, iterator) and sort the copy, like CPython. */
    ObjList* result=newList();
    push(OBJ_VAL(result));
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) listAppend(result, item);
    if (rooted) gcPopTemps(1);
    if (!rudySortList(result,key,reverse)) {pop();return NONE_VAL;}
    pop();
    return OBJ_VAL(result);
}

static Value builtinReversed(int argCount, Value* args) {
    if (argCount != 1 || !expressionIterSupported(args[0])) {
        runtimeError("TypeError: reversed() requires an iterable.");
        return NONE_VAL;
    }
    ObjList* res = newList();
    push(OBJ_VAL(res));
    RudyExpressionIterator it = {.source = args[0], .cursor = 0};
    bool rooted = IS_GENERATOR(args[0]);
    if (rooted) gcProtectTemp(args[0]);
    Value item;
    while (expressionIterNext(&it, &item)) listAppend(res, item);
    if (rooted) gcPopTemps(1);
    for (int i = 0, j = res->items.count - 1; i < j; i++, j--) {
        Value tmp = res->items.values[i];
        res->items.values[i] = res->items.values[j];
        res->items.values[j] = tmp;
    }
    pop();
    return OBJ_VAL(res);
}

static Value nativeMapFilter(int argc, Value* args, RudyIteratorKind kind) {
    if (argc != 2 || (kind == RUDY_ITER_MAP && IS_NONE(args[0]))) {
        runtimeError("TypeError: map/filter expects a callable and an iterable.");
        return NONE_VAL;
    }
    Value source = builtinIter(1, &args[1]);
    if (vm.exceptionRaised) return NONE_VAL;
    gcProtectTemp(source);
    ObjIterator* iterator = newIterator(kind);
    push(OBJ_VAL(iterator));
    writeValueArray(&iterator->sources, args[0]);
    writeValueArray(&iterator->sources, source);
    pop();
    gcPopTemps(1);
    Value value = OBJ_VAL(iterator);
    if (builtinStrictPython()) return value;
    gcProtectTemp(value);
    Value materialized = builtinList(1, &value);
    gcPopTemps(1);
    return materialized;
}

static Value builtinMap(int argCount, Value* args) {
    return nativeMapFilter(argCount, args, RUDY_ITER_MAP);
}

static Value builtinFilter(int argCount, Value* args) {
    return nativeMapFilter(argCount, args, RUDY_ITER_FILTER);
}
static Value builtinUnwrapOr(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            return args[1];
        }
    }
    return args[0];
}

static Value builtinUnwrapOrElse(int argCount, Value* args) {
    if (argCount != 2) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0 || strcmp(varStr, "None") == 0) {
            Value fn = args[1];
            if (IS_NATIVE(fn)) {
                return AS_NATIVE(fn)->function(0, NULL);
            } else {
                push(fn);
                if (callValue(fn, 0) && run() == INTERPRET_OK) {
                    return pop();
                } else {
                    return NONE_VAL;
                }
            }
        }
    }
    return args[0];
}

static Value builtinPanic(int argCount, Value* args) {
    if (argCount > 0 && IS_STRING(args[0])) {
        runtimeError("panic: %s", AS_CSTRING(args[0]));
    } else {
        runtimeError("panic: explicit panic called");
    }
    return NONE_VAL;
}


static Value builtinOk(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Ok", 2)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_ok", TRUE_VAL);
    dictSetByCString(d, "is_err", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinErr(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Err", 3)));
    dictSetByCString(d, "error", args[0]);
    dictSetByCString(d, "is_ok", FALSE_VAL);
    dictSetByCString(d, "is_err", TRUE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinSome(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSetByCString(d, "__variant__", OBJ_VAL(copyString("Some", 4)));
    dictSetByCString(d, "value", args[0]);
    dictSetByCString(d, "is_some", TRUE_VAL);
    dictSetByCString(d, "is_none", FALSE_VAL);
    pop();
    return OBJ_VAL(d);
}

static Value builtinUnwrap(int argCount, Value* args) {
    if (argCount != 1) return NONE_VAL;
    if (!IS_DICT(args[0])) return args[0];
    ObjDict* d = AS_DICT(args[0]);
    Value variant;
    if (dictGetByCString(d, "__variant__", &variant) && IS_STRING(variant)) {
        const char* varStr = AS_CSTRING(variant);
        if (strcmp(varStr, "Ok") == 0 || strcmp(varStr, "Some") == 0) {
            Value val;
            if (dictGetByCString(d, "value", &val)) return val;
        }
        if (strcmp(varStr, "Err") == 0) {
            Value errVal;
            if (dictGetByCString(d, "error", &errVal) && IS_STRING(errVal)) {
                runtimeError("unwrap() called on Err: %s", AS_CSTRING(errVal));
            } else {
                runtimeError("unwrap() called on Err value.");
            }
            return NONE_VAL;
        }
    }
    return args[0];
}


Value builtinEval(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval() requires a string argument.");
        return NONE_VAL;
    }
    const char* source = AS_CSTRING(args[0]);
    
    ObjFunction* function = compileExpression(source);
    if (function == NULL) {
        runtimeError("eval() failed to compile expression.");
        return NONE_VAL;
    }
    
    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop(); // function
    
    push(OBJ_VAL(closure));
    if (!vmCall(closure, 0)) {
        return NONE_VAL;
    }
    
    // We expect run() to return exactly when targetFrameCount is reached.
    if (run() != INTERPRET_OK) {
        return NONE_VAL;
    }
    
    // The result is left on the stack at slots[0].
    return pop();
}

static Value builtinExec(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("exec() requires a string argument.");
        return NONE_VAL;
    }
    const char* source = AS_CSTRING(args[0]);
    
    ObjFunction* function = compile(source);
    if (function == NULL) {
        runtimeError("exec() failed to compile source.");
        return NONE_VAL;
    }
    
    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop(); // function
    
    push(OBJ_VAL(closure));
    if (!vmCall(closure, 0)) {
        return NONE_VAL;
    }
    
    if (run() != INTERPRET_OK) {
        return NONE_VAL;
    }
    
    // Discard the script's implicit NONE_VAL return.
    pop();
    return NONE_VAL;
}


// --- NEW BUILT-INS (divmod, help, compile, frozenset, memoryview) ---
#include "rudy/frontend/compiler.h"

static Value builtinDivmod(int argCount, Value* args) {
    if (argCount != 2) { runtimeError("divmod() takes exactly 2 arguments"); return NONE_VAL; }
    Value v0 = args[0], v1 = args[1];
    if ((!IS_NUMBER(v0) && !IS_BOOL(v0) && !IS_BIGINT(v0)) ||
        (!IS_NUMBER(v1) && !IS_BOOL(v1) && !IS_BIGINT(v1))) {
        runtimeError("TypeError: divmod() requires numeric arguments");
        return NONE_VAL;
    }
    if ((IS_BIGINT(v0) || IS_INT(v0) || IS_BOOL(v0)) && (IS_BIGINT(v1) || IS_INT(v1) || IS_BOOL(v1))) {
        if (!IS_BIGINT(v0) && !IS_BIGINT(v1)) {
            int64_t a = IS_INT(v0) ? AS_INT(v0) : (int64_t)(AS_BOOL(v0) ? 1 : 0);
            int64_t b = IS_INT(v1) ? AS_INT(v1) : (int64_t)(AS_BOOL(v1) ? 1 : 0);
            if (b == 0) {
                runtimeError("ZeroDivisionError: integer division or modulo by zero");
                return NONE_VAL;
            }
            if (!(a == INT64_MIN && b == -1)) {
                int64_t q = a / b;
                int64_t r = a % b;
                if ((r != 0) && ((r < 0) != (b < 0))) {
                    q--;
                    r += b;
                }
                ObjTuple* tuple = newTuple(2);
                push(OBJ_VAL(tuple));
                tuple->items.values[0] = INT_VAL(q);
                tuple->items.values[1] = INT_VAL(r);
                pop();
                return OBJ_VAL(tuple);
            }
        }
        ObjBigInt* bia = IS_BIGINT(v0) ? AS_BIGINT(v0) : bigIntFromInt64(IS_INT(v0) ? AS_INT(v0) : (AS_BOOL(v0) ? 1 : 0));
        push(OBJ_VAL(bia));
        ObjBigInt* bib = IS_BIGINT(v1) ? AS_BIGINT(v1) : bigIntFromInt64(IS_INT(v1) ? AS_INT(v1) : (AS_BOOL(v1) ? 1 : 0));
        push(OBJ_VAL(bib));
        if (bib->size == 0) {
            pop(); pop();
            runtimeError("ZeroDivisionError: integer division or modulo by zero");
            return NONE_VAL;
        }
        ObjBigInt* qBi = bigIntFloorDiv(bia, bib);
        push(OBJ_VAL(qBi));
        ObjBigInt* rBi = bigIntMod(bia, bib);
        push(OBJ_VAL(rBi));
        ObjTuple* tuple = newTuple(2);
        push(OBJ_VAL(tuple));
        tuple->items.values[0] = bigIntToCanonicalValue(qBi);
        tuple->items.values[1] = bigIntToCanonicalValue(rBi);
        pop(); pop(); pop(); pop(); pop();
        return OBJ_VAL(tuple);
    } else {
        double a = IS_BIGINT(v0) ? bigIntToDouble(AS_BIGINT(v0)) : (IS_BOOL(v0) ? (AS_BOOL(v0) ? 1.0 : 0.0) : AS_NUMBER(v0));
        double b = IS_BIGINT(v1) ? bigIntToDouble(AS_BIGINT(v1)) : (IS_BOOL(v1) ? (AS_BOOL(v1) ? 1.0 : 0.0) : AS_NUMBER(v1));
        if (b == 0.0) {
            runtimeError("ZeroDivisionError: float divmod()");
            return NONE_VAL;
        }
        double q = floor(a / b);
        double r = a - q * b;
        ObjTuple* tuple = newTuple(2);
        push(OBJ_VAL(tuple));
        tuple->items.values[0] = NUMBER_VAL(q);
        tuple->items.values[1] = NUMBER_VAL(r);
        pop();
        return OBJ_VAL(tuple);
    }
}

static Value builtinCompile(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) { runtimeError("compile() requires source string"); return NONE_VAL; }
    ObjString* source = AS_STRING(args[0]);
    ObjString* mode = (argCount >= 3 && IS_STRING(args[2])) ? AS_STRING(args[2]) : copyString("exec", 4);
    if (strcmp(objStringChars(mode), "eval") == 0) {
        ObjFunction* fn = compileExpression(objStringChars(source));
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    } else {
        ObjFunction* fn = compile(objStringChars(source));
        return fn ? OBJ_VAL(fn) : NONE_VAL;
    }
}

static Value builtinHelp(int argCount, Value* args) {
    if (argCount == 0) {
        printf("Welcome to Rudy interactive help utility!\n");
        return NONE_VAL;
    }
    Value target = args[0];
    if (IS_CLASS(target)) {
        printf("Help on class %s:\n", objStringChars(AS_CLASS(target)->name));
    } else if (IS_FUNCTION(target)) {
        printf("Help on function %s:\n", objStringChars(AS_FUNCTION(target)->name));
    } else if (IS_NATIVE(target)) {
        printf("Help on built-in function %s:\n", objStringChars(AS_NATIVE(target)->name));
    } else {
        Value typeVal = builtinType(1, &target);
        printf("Help on object of type %s\n", AS_CSTRING(typeVal));
    }
    return NONE_VAL;
}

static Value builtinFrozenset(int argCount, Value* args) {
    Value setVal = builtinSet(argCount, args);
    return setVal;
}

static Value builtinMemoryview(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("memoryview() takes exactly 1 argument.");
        return NONE_VAL;
    }
    return memoryViewCreate(args[0]);
}

void registerBuiltinCore(void) {
    /* Stable root class required for Python MRO and explicit inheritance.
       Keep it in globals so GC traces it through the VM lifetime.
       Rudy .rdy subclasses retain their historical default behavior. */
    ObjString* rootName = copyString("object", 6);
    push(OBJ_VAL(rootName));
    ObjClass* root = newClass(rootName);
    push(OBJ_VAL(root));
    tableSet(&vm.globals, rootName, OBJ_VAL(root));
    pop();
    pop();
    defineNativeInTable(&vm.globals, "print", builtinPrint, -1);
    defineNativeInTable(&vm.globals, "input", builtinInput, -1);
    defineNativeInTable(&vm.globals, "len", builtinLen, 1);
    defineNativeInTable(&vm.globals, "len_bytes", builtinLenBytes, 1);
    defineNativeInTable(&vm.globals, "byte_len", builtinLenBytes, 1);
    defineNativeInTable(&vm.globals, "range", builtinRange, -1);
    defineNativeInTable(&vm.globals, "type", builtinType, 1);
    defineNativeInTable(&vm.globals, "sentinel", builtinSentinel, 1);
    defineNativeInTable(&vm.globals, "__rudy_make_type_alias__", builtinMakeTypeAlias, 2);
    defineNativeInTable(&vm.globals, "str", builtinStr, 1);
    defineNativeInTable(&vm.globals, "format", builtinFormat, -1);
    defineNativeInTable(&vm.globals, "ascii", builtinAscii, 1);
    defineNativeInTable(&vm.globals, "int", builtinInt, 1);
    defineNativeInTable(&vm.globals, "float", builtinFloat, 1);
    defineNativeInTable(&vm.globals, "bool", builtinBool, 1);
    defineNativeInTable(&vm.globals, "abs", builtinAbs, 1);
    defineNativeInTable(&vm.globals, "min", builtinMin, -1);
    defineNativeInTable(&vm.globals, "max", builtinMax, -1);
    defineNativeInTable(&vm.globals, "sum", builtinSum, -1);
    defineNativeInTable(&vm.globals, "round", builtinRound, -1);
    defineNativeInTable(&vm.globals, "clock", builtinClock, 0);
    defineNativeInTable(&vm.globals, "time", builtinTime, 0);
    defineNativeInTable(&vm.globals, "open", builtinOpen, -1);
    defineNativeInTable(&vm.globals, "readFile", builtinReadFile, 1);
    defineNativeInTable(&vm.globals, "writeFile", builtinWriteFile, 2);
    defineNativeInTable(&vm.globals, "appendFile", builtinAppendFile, 2);
    defineNativeInTable(&vm.globals, "readFileBytes", builtinReadFileBytes, 1);
    defineNativeInTable(&vm.globals, "writeFileBytes", builtinWriteFileBytes, 2);
    defineNativeInTable(&vm.globals, "next", builtinNext, -1);
    defineNativeInTable(&vm.globals, "exit", builtinExit, -1);
    defineNativeInTable(&vm.globals, "list", builtinList, -1);
    defineNativeInTable(&vm.globals, "bytes", builtinBytes, -1);
    defineNativeInTable(&vm.globals, "bytearray", builtinByteArray, -1);
    defineNativeInTable(&vm.globals, "complex", builtinComplex, -1);
    defineNativeInTable(&vm.globals, "tuple", builtinTuple, -1);
    defineNativeInTable(&vm.globals, "iter", builtinIter, -1);
    defineNativeInTable(&vm.globals, "dict", builtinDict, -1);
    defineNativeInTable(&vm.globals, "frozendict", builtinFrozendict, -1);
    defineNativeInTable(&vm.globals, "set", builtinSet, -1);
    defineNativeInTable(&vm.globals, "enumerate", builtinEnumerate, -1);
    defineNativeInTable(&vm.globals, "zip", builtinZip, -1);
    defineNativeInTable(&vm.globals, "any", builtinAny, 1);
    defineNativeInTable(&vm.globals, "all", builtinAll, 1);
    defineNativeInTable(&vm.globals, "isinstance", builtinIsinstance, 2);
    defineNativeInTable(&vm.globals, "sorted", builtinSorted, -1);
    defineNativeInTable(&vm.globals, "reversed", builtinReversed, 1);
    defineNativeInTable(&vm.globals, "map", builtinMap, -1);
    defineNativeInTable(&vm.globals, "filter", builtinFilter, -1);
    defineNativeInTable(&vm.globals, "Ok", builtinOk, 1);
    defineNativeInTable(&vm.globals, "Err", builtinErr, 1);
    defineNativeInTable(&vm.globals, "Some", builtinSome, 1);
    defineNativeInTable(&vm.globals, "unwrap", builtinUnwrap, 1);
    defineNativeInTable(&vm.globals, "unwrap_or", builtinUnwrapOr, 2);
    defineNativeInTable(&vm.globals, "unwrap_or_else", builtinUnwrapOrElse, 2);
    defineNativeInTable(&vm.globals, "panic", builtinPanic, 1);
    defineNativeInTable(&vm.globals, "eval", builtinEval, -1);
    defineNativeInTable(&vm.globals, "exec", builtinExec, -1);
    defineNativeInTable(&vm.globals, "divmod", builtinDivmod, 2);
    defineNativeInTable(&vm.globals, "help", builtinHelp, -1);
    defineNativeInTable(&vm.globals, "compile", builtinCompile, -1);
    defineNativeInTable(&vm.globals, "frozenset", builtinFrozenset, -1);
    defineNativeInTable(&vm.globals, "memoryview", builtinMemoryview, 1);

}




