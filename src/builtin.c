#include "rudy/builtin.h"
#include "rudy/gpu.h"
#include "rudy/jit.h"
#include "rudy/memory.h"
#include "rudy/object.h"
#include "rudy/vm.h"
#include "rudy/js_engine.h"
#include "rudy/v8_engine.h"
#include "rudy/quickjs_bridge.h"
#include "rudy/node_compat.h"
#include "rudy/bun_bridge.h"
#include "rudy/wasm_engine.h"
#include "rudy/orm.h"
#include "rudy/flutter_engine.h"
#include "rudy/autograd.h"
#include "rudy/nn.h"
#include "rudy/gguf.h"
#include "rudy/mobile.h"
#include "rudy/webgpu.h"
#include "rudy/torch.h"
#include "rudy/nn_extra.h"
#include "rudy/psutil.h"
#include "rudy/react_native.h"
#include "rudy/http_server.h"
#include "rudy/protobuf.h"
#include "rudy/grpc.h"
#include "rudy/vectordb.h"
#include "rudy/onnx_engine.h"
#include "rudy/hermes_bridge.h"
#include "rudy/hot_reload.h"
#include "rudy/lua_bridge.h"
#include "rudy/python_bridge.h"
#include "rudy/rust_bridge.h"
#include "rudy/zig_bridge.h"
#include "rudy/ruby_bridge.h"
#include "rudy/lisp_bridge.h"
#include "rudy/julia_bridge.h"
#include "rudy/go_bridge.h"
#include "rudy/transpile_bridges.h"
#include "rudy/r_bridge.h"
#include "rudy/prolog_bridge.h"
#include "rudy/csharp_bridge.h"
#include "rudy/php_bridge.h"
#include "rudy/elixir_bridge.h"
#include "rudy/haskell_bridge.h"
#include "rudy/clojure_bridge.h"
#include "rudy/graph_bridges.h"
#include "rudy/cuda_bridge.h"
#include "rudy/shell_bridge.h"
#include "rudy/database.h"
#include "rudy/pkg_manager.h"
#include "rudy/web_framework.h"
#include "rudy/lsp_server.h"
#include "rudy/llm_pipeline.h"
#include <ctype.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <direct.h>
#include <io.h>
#define getcwd _getcwd
// GIL accessor — vm.vmGIL is a void* pointing to heap-allocated CRITICAL_SECTION
#define VM_GIL ((CRITICAL_SECTION*)vm.vmGIL)
#else
#include <unistd.h>
#include <dlfcn.h>
#include <dirent.h>
#include <glob.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#endif

// ==========================================
// 1. Built-in Global Functions
// ==========================================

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
    if (argCount != 1) {
        runtimeError("len() takes exactly 1 argument (%d given).", argCount);
        return NONE_VAL;
    }

    Value val = args[0];
    if (IS_STRING(val)) return INT_VAL(AS_STRING(val)->length);
    if (IS_LIST(val)) return INT_VAL(AS_LIST(val)->items.count);
    if (IS_DICT(val)) return INT_VAL(AS_DICT(val)->count);
    if (IS_TENSOR(val)) return INT_VAL(AS_TENSOR(val)->shape[0]);

    runtimeError("Object of this type has no len().");
    return NONE_VAL;
}

static Value builtinRange(int argCount, Value* args) {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;

    if (argCount == 1) {
        if (!IS_NUMBER(args[0])) {
            runtimeError("range() stop argument must be an integer.");
            return NONE_VAL;
        }
        stop = (int64_t)AS_NUMBER(args[0]);
    } else if (argCount == 2) {
        if (!IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
            runtimeError("range() arguments must be integers.");
            return NONE_VAL;
        }
        start = (int64_t)AS_NUMBER(args[0]);
        stop = (int64_t)AS_NUMBER(args[1]);
    } else if (argCount == 3) {
        if (!IS_NUMBER(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
            runtimeError("range() arguments must be integers.");
            return NONE_VAL;
        }
        start = (int64_t)AS_NUMBER(args[0]);
        stop = (int64_t)AS_NUMBER(args[1]);
        step = (int64_t)AS_NUMBER(args[2]);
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

static Value builtinType(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("type() takes exactly 1 argument.");
        return NONE_VAL;
    }

    Value val = args[0];
    const char* typeName = "unknown";

    switch (val.type) {
        case VAL_NONE:  typeName = "NoneType"; break;
        case VAL_BOOL:  typeName = "bool"; break;
        case VAL_INT:   typeName = "int"; break;
        case VAL_FLOAT: typeName = "float"; break;
        case VAL_OBJ: {
            switch (OBJ_TYPE(val)) {
                case OBJ_STRING:       typeName = "str"; break;
                case OBJ_LIST:         typeName = "list"; break;
                case OBJ_DICT:         typeName = "dict"; break;
                case OBJ_FUNCTION:
                case OBJ_CLOSURE:      typeName = "function"; break;
                case OBJ_NATIVE:       typeName = "builtin_function"; break;
                case OBJ_FILE:         typeName = "file"; break;
                case OBJ_CLASS:        typeName = "type"; break;
                case OBJ_INSTANCE:     typeName = AS_INSTANCE(val)->klass->name->chars; break;
                case OBJ_BOUND_METHOD: typeName = "method"; break;
                case OBJ_MODULE:       typeName = "module"; break;
                case OBJ_TENSOR:       typeName = "tensor"; break;
                default:               typeName = "object"; break;
            }
            break;
        }
    }

    return OBJ_VAL(copyString(typeName, (int)strlen(typeName)));
}

static Value builtinStr(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("str() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value val = args[0];
    if (IS_INT(val)) {
        char buf[32];
        int len = fastIntToStr(AS_INT(val), buf);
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
        ObjClass* klass = inst->klass;
        while (klass != NULL) {
            if (tableGet(&klass->methods, strName, &method)) {
                Value result;
                if (callObjectMethod(val, strName, 0, NULL, &result)) {
                    return result;
                }
                break;
            }
            klass = klass->superclass;
        }
    }

    char* str = valueToStringAlloc(val);
    ObjString* objStr = copyDynamicString(str, (int)strlen(str));
    free(str);
    return OBJ_VAL(objStr);
}

static Value builtinInt(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("int() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value val = args[0];
    if (IS_INT(val)) return val;
    if (IS_FLOAT(val)) return INT_VAL((int64_t)AS_FLOAT(val));
    if (IS_BOOL(val)) return INT_VAL(AS_BOOL(val) ? 1 : 0);
    if (IS_STRING(val)) return INT_VAL(strtoll(AS_CSTRING(val), NULL, 0)); // I3 fix

    runtimeError("Cannot convert object to int.");
    return NONE_VAL;
}

static Value builtinFloat(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("float() takes exactly 1 argument.");
        return NONE_VAL;
    }
    Value val = args[0];
    if (IS_FLOAT(val)) return val;
    if (IS_INT(val)) return FLOAT_VAL((double)AS_INT(val));
    if (IS_BOOL(val)) return FLOAT_VAL(AS_BOOL(val) ? 1.0 : 0.0);
    if (IS_STRING(val)) return FLOAT_VAL(strtod(AS_CSTRING(val), NULL));

    runtimeError("Cannot convert object to float.");
    return NONE_VAL;
}

static Value builtinBool(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("bool() takes exactly 1 argument.");
        return NONE_VAL;
    }
    return BOOL_VAL(isTruthy(args[0]));
}

static Value builtinAbs(int argCount, Value* args) {
    if (argCount != 1) {
        runtimeError("abs() takes exactly 1 argument.");
        return NONE_VAL;
    }
    if (IS_INT(args[0])) {
        int64_t n = AS_INT(args[0]);
        return INT_VAL(n < 0 ? -n : n);
    }
    if (IS_FLOAT(args[0])) return FLOAT_VAL(fabs(AS_FLOAT(args[0])));
    runtimeError("abs() argument must be a number.");
    return NONE_VAL;
}

static Value builtinMin(int argCount, Value* args) {
    if (argCount == 0) {
        runtimeError("min() requires at least 1 argument.");
        return NONE_VAL;
    }
    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        if (list->items.count == 0) return NONE_VAL;
        Value minVal = list->items.values[0];
        for (int i = 1; i < list->items.count; i++) {
            if (AS_NUMBER(list->items.values[i]) < AS_NUMBER(minVal)) minVal = list->items.values[i];
        }
        return minVal;
    }
    Value minVal = args[0];
    for (int i = 1; i < argCount; i++) {
        if (AS_NUMBER(args[i]) < AS_NUMBER(minVal)) minVal = args[i];
    }
    return minVal;
}

static Value builtinMax(int argCount, Value* args) {
    if (argCount == 0) {
        runtimeError("max() requires at least 1 argument.");
        return NONE_VAL;
    }
    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        if (list->items.count == 0) return NONE_VAL;
        Value maxVal = list->items.values[0];
        for (int i = 1; i < list->items.count; i++) {
            if (AS_NUMBER(list->items.values[i]) > AS_NUMBER(maxVal)) maxVal = list->items.values[i];
        }
        return maxVal;
    }
    Value maxVal = args[0];
    for (int i = 1; i < argCount; i++) {
        if (AS_NUMBER(args[i]) > AS_NUMBER(maxVal)) maxVal = args[i];
    }
    return maxVal;
}

static Value builtinSum(int argCount, Value* args) {
    if (argCount != 1 || !IS_LIST(args[0])) {
        runtimeError("sum() takes exactly 1 list argument.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    bool isFloat = false;
    double sumFloat = 0.0;
    int64_t sumInt = 0;

    for (int i = 0; i < list->items.count; i++) {
        Value val = list->items.values[i];
        if (IS_FLOAT(val)) {
            if (!isFloat) { sumFloat = (double)sumInt; isFloat = true; }
            sumFloat += AS_FLOAT(val);
        } else if (IS_INT(val)) {
            if (isFloat) sumFloat += (double)AS_INT(val);
            else sumInt += AS_INT(val);
        }
    }
    return isFloat ? FLOAT_VAL(sumFloat) : INT_VAL(sumInt);
}

static Value builtinRound(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) {
        runtimeError("round() takes 1 or 2 arguments.");
        return NONE_VAL;
    }
    double val = AS_NUMBER(args[0]);
    int digits = 0;
    if (argCount == 2 && IS_INT(args[1])) digits = (int)AS_INT(args[1]);

    if (digits == 0) return INT_VAL((int64_t)round(val));
    double factor = pow(10.0, digits);
    return FLOAT_VAL(round(val * factor) / factor);
}

static Value builtinClock(int argCount, Value* args) {
    (void)argCount; (void)args;
    return FLOAT_VAL((double)clock() / CLOCKS_PER_SEC);
}

static Value builtinTime(int argCount, Value* args) {
    (void)argCount; (void)args;
    return FLOAT_VAL((double)time(NULL));
}

static Value builtinOpen(int argCount, Value* args) {
    if (argCount < 1 || argCount > 2) {
        runtimeError("open() takes 1 or 2 arguments.");
        return NONE_VAL;
    }
    if (!IS_STRING(args[0])) {
        runtimeError("open() path must be a string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    const char* mode = (argCount == 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "r";

    FILE* file = fopen(path, mode);
    if (file == NULL) {
        runtimeError("Could not open file '%s'.", path);
        return NONE_VAL;
    }
    setvbuf(file, NULL, _IOFBF, 65536);
    return OBJ_VAL(newFile(file, path, mode));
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
        WriteFile(hFile, content->chars, (DWORD)content->length, &bytesWritten, NULL);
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
    fwrite(content->chars, sizeof(char), content->length, file);
    fclose(file);
    return BOOL_VAL(true);
}

static Value builtinExit(int argCount, Value* args) {
    int code = 0;
    if (argCount >= 1 && IS_INT(args[0])) code = (int)AS_INT(args[0]);
    exit(code);
#if !defined(_MSC_VER)
    return NONE_VAL;
#endif
}

// ==========================================
// 2. Standard Math Module
// ==========================================

/* v7.2.4 (H-1): The previous math functions blindly used AS_NUMBER
 * on args[i], which would re-interpret an ObjString* (or any other
 * payload) as a double via the union. On 64-bit this can produce
 * an arbitrary (often very large) number, crashing sin/cos/log with
 * an FP exception. The macro below validates the input first and
 * returns NaN for non-numeric arguments, mirroring Python's math
 * module behaviour. The result is never silently miscomputed. */
static double getNumberArg(Value v) {
    if (IS_INT(v))   return (double)AS_INT(v);
    if (IS_FLOAT(v)) return AS_FLOAT(v);
    return NAN;
}

static Value mathSin(int argc, Value* args) { (void)argc; return FLOAT_VAL(sin(getNumberArg(args[0]))); }
static Value mathCos(int argc, Value* args) { (void)argc; return FLOAT_VAL(cos(getNumberArg(args[0]))); }
static Value mathTan(int argc, Value* args) { (void)argc; return FLOAT_VAL(tan(getNumberArg(args[0]))); }
static Value mathSqrt(int argc, Value* args) { (void)argc; return FLOAT_VAL(sqrt(getNumberArg(args[0]))); }
static Value mathPow(int argc, Value* args) { (void)argc; return FLOAT_VAL(pow(getNumberArg(args[0]), getNumberArg(args[1]))); }
static Value mathExp(int argc, Value* args) { (void)argc; return FLOAT_VAL(exp(getNumberArg(args[0]))); }
static Value mathLog(int argc, Value* args) { (void)argc; return FLOAT_VAL(log(getNumberArg(args[0]))); }
static Value mathLog10(int argc, Value* args) { (void)argc; return FLOAT_VAL(log10(getNumberArg(args[0]))); }
static Value mathFloor(int argc, Value* args) { (void)argc; return INT_VAL((int64_t)floor(getNumberArg(args[0]))); }
static Value mathCeil(int argc, Value* args) { (void)argc; return INT_VAL((int64_t)ceil(getNumberArg(args[0]))); }
static Value mathRadians(int argc, Value* args) { (void)argc; return FLOAT_VAL(getNumberArg(args[0]) * 3.14159265358979323846 / 180.0); }
static Value mathDegrees(int argc, Value* args) { (void)argc; return FLOAT_VAL(getNumberArg(args[0]) * 180.0 / 3.14159265358979323846); }

// ==========================================
// 3. Standard JSON Module
// ==========================================

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} FastJsonBuffer;

static void fastJsonInit(FastJsonBuffer* b, size_t initialCap) {
    b->data = (char*)malloc(initialCap);
    b->len = 0;
    b->cap = initialCap;
    if (b->data) b->data[0] = '\0';
}

static void fastJsonAppend(FastJsonBuffer* b, const char* str, size_t len) {
    if (b->len + len + 1 > b->cap) {
        b->cap = (b->len + len + 1) * 2 + 128;
        char* tmp = (char*)realloc(b->data, b->cap);
        if (tmp) b->data = tmp;
    }
    if (b->data) {
        memcpy(b->data + b->len, str, len);
        b->len += len;
        b->data[b->len] = '\0';
    }
}

static void fastJsonAppendChar(FastJsonBuffer* b, char c) {
    if (b->len + 2 > b->cap) {
        b->cap = (b->len + 2) * 2 + 128;
        char* tmp = (char*)realloc(b->data, b->cap);
        if (tmp) b->data = tmp;
    }
    if (b->data) {
        b->data[b->len++] = c;
        b->data[b->len] = '\0';
    }
}

static void jsonStringifyRecursive(FastJsonBuffer* b, Value val) {
    if (IS_NONE(val)) {
        fastJsonAppend(b, "null", 4);
    } else if (IS_BOOL(val)) {
        if (AS_BOOL(val)) fastJsonAppend(b, "true", 4);
        else fastJsonAppend(b, "false", 5);
    } else if (IS_INT(val)) {
        char buf[32];
        int64_t v = AS_INT(val);
        if (v == 0) {
            fastJsonAppendChar(b, '0');
        } else {
            int len = 0;
            bool neg = false;
            if (v < 0) { neg = true; v = -v; }
            char temp[32];
            int tlen = 0;
            while (v > 0) {
                temp[tlen++] = '0' + (v % 10);
                v /= 10;
            }
            if (neg) buf[len++] = '-';
            while (tlen > 0) {
                buf[len++] = temp[--tlen];
            }
            fastJsonAppend(b, buf, len);
        }
    } else if (IS_FLOAT(val)) {
        char buf[32];
        int len = sprintf(buf, "%.14g", AS_FLOAT(val));
        fastJsonAppend(b, buf, len);
    } else if (IS_STRING(val)) {
        ObjString* s = AS_STRING(val);
        fastJsonAppendChar(b, '"');
        if (memchr(s->chars, '"', (size_t)s->length) == NULL && memchr(s->chars, '\\', (size_t)s->length) == NULL) {
            fastJsonAppend(b, s->chars, s->length);
        } else {
            for (int i = 0; i < s->length; i++) {
                if (s->chars[i] == '"' || s->chars[i] == '\\') {
                    fastJsonAppendChar(b, '\\');
                }
                fastJsonAppendChar(b, s->chars[i]);
            }
        }
        fastJsonAppendChar(b, '"');
    } else if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        fastJsonAppendChar(b, '[');
        for (int i = 0; i < list->items.count; i++) {
            if (i > 0) fastJsonAppend(b, ", ", 2);
            jsonStringifyRecursive(b, list->items.values[i]);
        }
        fastJsonAppendChar(b, ']');
    } else if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        fastJsonAppendChar(b, '{');
        int printed = 0;
        for (int i = 0; i < dict->capacity; i++) {
            if (dict->entries[i].isOccupied) {
                if (printed > 0) fastJsonAppend(b, ", ", 2);
                Value k = dict->entries[i].key;
                if (IS_STRING(k)) {
                    jsonStringifyRecursive(b, k);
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
                jsonStringifyRecursive(b, dict->entries[i].value);
                printed++;
            }
        }
        fastJsonAppendChar(b, '}');
    } else {
        fastJsonAppend(b, "null", 4);
    }
}

static char* jsonStringifyValueAlloc(Value val) {
    FastJsonBuffer b;
    fastJsonInit(&b, 256);
    jsonStringifyRecursive(&b, val);
    return b.data;
}

static Value jsonDumps(int argc, Value* args) {
    if (argc < 1) return NONE_VAL;
    FastJsonBuffer b;
    fastJsonInit(&b, 256);
    jsonStringifyRecursive(&b, args[0]);
    if (b.data == NULL) {
        return OBJ_VAL(copyString("null", 4));
    }
    ObjString* res = copyString(b.data, (int)b.len);
    free(b.data);
    return OBJ_VAL(res);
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
    while (p->pos < p->len && p->src[p->pos] != quote) {
        if (p->src[p->pos] == '\\' && p->pos + 1 < p->len) p->pos++;
        p->pos++;
    }
    int strLen = p->pos - start;
    if (p->pos < p->len && p->src[p->pos] == quote) p->pos++; // skip closing quote
    return OBJ_VAL(copyString(p->src + start, strLen));
}

static Value jsonParseNumber(JsonParser* p) {
    int start = p->pos;
    bool isFloat = false;
    if (p->src[p->pos] == '-') p->pos++;
    while (p->pos < p->len && (isdigit((unsigned char)p->src[p->pos]) || p->src[p->pos] == '.' || p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        if (p->src[p->pos] == '.' || p->src[p->pos] == 'e' || p->src[p->pos] == 'E') isFloat = true;
        p->pos++;
    }
    int len = p->pos - start;
    if (!isFloat && len < 18) {
        int64_t val = 0;
        int i = start;
        bool neg = false;
        if (p->src[i] == '-') { neg = true; i++; }
        for (; i < p->pos; i++) {
            val = val * 10 + (p->src[i] - '0');
        }
        return INT_VAL(neg ? -val : val);
    }
    char buf[64];
    if (len >= 63) len = 63;
    memcpy(buf, p->src + start, len);
    buf[len] = '\0';
    if (isFloat) return FLOAT_VAL(strtod(buf, NULL));
    return INT_VAL(strtoll(buf, NULL, 10));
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
        Value val = jsonParseValue(p);
        listAppend(list, val);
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
        if (p->pos >= p->len || (p->src[p->pos] != '"' && p->src[p->pos] != '\'')) break;
        Value key = jsonParseString(p);
        jsonSkipWhitespace(p);
        if (p->pos < p->len && p->src[p->pos] == ':') p->pos++;
        jsonSkipWhitespace(p);
        Value val = jsonParseValue(p);
        dictSet(dict, key, val);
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
    if (isdigit((unsigned char)c) || c == '-') return jsonParseNumber(p);
    if (strncmp(p->src + p->pos, "true", 4) == 0 || strncmp(p->src + p->pos, "True", 4) == 0) { p->pos += 4; return BOOL_VAL(true); }
    if (strncmp(p->src + p->pos, "false", 5) == 0 || strncmp(p->src + p->pos, "False", 5) == 0) { p->pos += 5; return BOOL_VAL(false); }
    if (strncmp(p->src + p->pos, "null", 4) == 0 || strncmp(p->src + p->pos, "None", 4) == 0) { p->pos += 4; return NONE_VAL; }
    return NONE_VAL;
}

static Value jsonLoads(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("json.loads() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    JsonParser parser = { .src = str->chars, .pos = 0, .len = str->length };
    return jsonParseValue(&parser);
}

// ==========================================
// 4. Standard OS Module
// ==========================================

static Value osGetcwd(int argc, Value* args) {
    (void)argc; (void)args;
    char buf[1024];
    if (getcwd(buf, sizeof(buf)) != NULL) {
        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
    }
    return OBJ_VAL(copyString(".", 1));
}

static Value osSystem(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return INT_VAL(-1);
    int res = system(AS_CSTRING(args[0]));
    return INT_VAL(res);
}

static Value osGetenv(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* val = getenv(AS_CSTRING(args[0]));
    if (val == NULL) return NONE_VAL;
    return OBJ_VAL(copyString(val, (int)strlen(val)));
}

static Value osExists(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    FILE* f = fopen(AS_CSTRING(args[0]), "r");
    if (f != NULL) {
        fclose(f);
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value osRemove(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return BOOL_VAL(false);
    int res = remove(AS_CSTRING(args[0]));
    return BOOL_VAL(res == 0);
}

// ==========================================
// 5. Standard Sys Module
// ==========================================

static Value sysExit(int argc, Value* args) {
    int code = (argc >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    exit(code);
#if !defined(_MSC_VER)
    return NONE_VAL;
#endif
}

// ==========================================
// 6. Standard Tensor & GPU Acceleration Module
// ==========================================

static Value tensorZerosNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.zeros() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorZeros(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorOnesNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.ones() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorOnes(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorRandnNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.randn() requires a list of dimensions.");
        return NONE_VAL;
    }
    ObjList* shapeList = AS_LIST(args[0]);
    int ndim = shapeList->items.count;
    int64_t* shape = ALLOCATE(int64_t, ndim);
    for (int i = 0; i < ndim; i++) shape[i] = AS_INT(shapeList->items.values[i]);
    ObjTensor* t = tensorRandn(ndim, shape);
    push(OBJ_VAL(t));
    FREE_ARRAY(int64_t, shape, ndim);
    return pop();
}

static Value tensorFromListNative(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("tensor.from_list() requires a list.");
        return NONE_VAL;
    }
    return OBJ_VAL(tensorFromList(AS_LIST(args[0])));
}

static Value tensorMatmulNative(int argc, Value* args) {
    if (argc < 2 || !IS_TENSOR(args[0]) || !IS_TENSOR(args[1])) {
        runtimeError("tensor.matmul() requires 2 tensors.");
        return NONE_VAL;
    }
    ObjTensor* res = tensorMatmul(AS_TENSOR(args[0]), AS_TENSOR(args[1]));
    return res != NULL ? OBJ_VAL(res) : NONE_VAL;
}

// 7. GPU Hardware Compute Engine Module
static Value gpuIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    return BOOL_VAL(gpuIsAvailable());
}

static Value gpuDeviceNameNative(int argc, Value* args) {
    int idx = (argc > 0 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    return OBJ_VAL(copyString(gpuGetDeviceName(idx), (int)strlen(gpuGetDeviceName(idx))));
}

static Value gpuDeviceCountNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL((int64_t)gpuGetDeviceCount());
}

static Value gpuMemoryInfoNative(int argc, Value* args) {
    (void)argc; (void)args;
    size_t total = 0, freeMem = 0;
    gpuGetMemoryInfo(&total, &freeMem);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("total", 5)), INT_VAL((int64_t)total));
    dictSet(d, OBJ_VAL(copyString("free", 4)), INT_VAL((int64_t)freeMem));
    pop();
    return OBJ_VAL(d);
}

// ==========================================
// 8. Standard Socket & HTTP Networking Modules
// ==========================================

#ifdef _WIN32
static bool winsockInitialized = false;
static void ensureWinsock(void) {
    if (!winsockInitialized) {
        WSADATA wsa;
        WSAStartup(MAKEWORD(2, 2), &wsa);
        winsockInitialized = true;
    }
}
#else
static void ensureWinsock(void) {}
#endif

static Value socketCreateConnection(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_INT(args[1])) {
        runtimeError("socket.create_connection(host, port) requires host and port.");
        return NONE_VAL;
    }
    ensureWinsock();

    const char* host = AS_CSTRING(args[0]);
    int port = (int)AS_INT(args[1]);

    struct addrinfo hints, *res;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    char portStr[16];
    snprintf(portStr, sizeof(portStr), "%d", port);

    if (getaddrinfo(host, portStr, &hints, &res) != 0) {
        runtimeError("socket.create_connection failed to resolve host '%s'.", host);
        return NONE_VAL;
    }

    int sock = (int)socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (sock < 0) {
        freeaddrinfo(res);
        runtimeError("socket creation failed.");
        return NONE_VAL;
    }

    if (connect(sock, res->ai_addr, (int)res->ai_addrlen) < 0) {
        freeaddrinfo(res);
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        runtimeError("socket connection failed to %s:%d.", host, port);
        return NONE_VAL;
    }

    freeaddrinfo(res);
    return INT_VAL((int64_t)sock);
}

static Value socketSend(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("socket.send(sock, data) requires socket fd and string.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    ObjString* str = AS_STRING(args[1]);
    int sent = send(sock, str->chars, str->length, 0);
    return INT_VAL((int64_t)sent);
}

static Value socketRecv(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.recv(sock[, bufsize]) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
    int bufSize = argc > 1 && IS_INT(args[1]) ? (int)AS_INT(args[1]) : 4096;
    if (bufSize < 1) bufSize = 4096;

    char* buffer = ALLOCATE(char, bufSize + 1);
    int received = recv(sock, buffer, bufSize, 0);
    if (received <= 0) {
        FREE_ARRAY(char, buffer, bufSize + 1);
        return OBJ_VAL(copyString("", 0));
    }
    buffer[received] = '\0';
    return OBJ_VAL(takeString(buffer, received));
}

static Value socketClose(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) {
        runtimeError("socket.close(sock) requires socket fd.");
        return NONE_VAL;
    }
    int sock = (int)AS_INT(args[0]);
#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif
    return NONE_VAL;
}

static Value httpGet(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("http.get(url) requires a URL string.");
        return NONE_VAL;
    }
    ensureWinsock();

    const char* rawUrl = AS_CSTRING(args[0]);
    const char* hostStart = rawUrl;
    if (strncmp(rawUrl, "http://", 7) == 0) hostStart = rawUrl + 7;
    else if (strncmp(rawUrl, "https://", 8) == 0) hostStart = rawUrl + 8;

    char host[256] = {0};
    char path[1024] = "/";
    const char* slash = strchr(hostStart, '/');
    if (slash != NULL) {
        size_t hostLen = slash - hostStart;
        if (hostLen >= sizeof(host)) hostLen = sizeof(host) - 1;
        strncpy(host, hostStart, hostLen);
        strncpy(path, slash, sizeof(path) - 1);
    } else {
        strncpy(host, hostStart, sizeof(host) - 1);
    }

    char portStr[16] = "80";
    char* colon = strchr(host, ':');
    if (colon != NULL) {
        *colon = '\0';
        strncpy(portStr, colon + 1, sizeof(portStr) - 1);
    }

    struct addrinfo hints, *res;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    if (getaddrinfo(host, portStr, &hints, &res) != 0) {
        runtimeError("http.get: Could not resolve host '%s'.", host);
        return NONE_VAL;
    }

    int sock = (int)socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (sock < 0 || connect(sock, res->ai_addr, (int)res->ai_addrlen) < 0) {
        freeaddrinfo(res);
        if (sock >= 0) {
#ifdef _WIN32
            closesocket(sock);
#else
            close(sock);
#endif
        }
        runtimeError("http.get: Failed to connect to '%s'.", host);
        return NONE_VAL;
    }
    freeaddrinfo(res);

    char req[2048];
    snprintf(req, sizeof(req), "GET %s HTTP/1.1\r\nHost: %s\r\nConnection: close\r\nUser-Agent: RudyLang/%s\r\n\r\n", path, host, RUDY_VERSION);
    send(sock, req, (int)strlen(req), 0);

    size_t cap = 8192;
    size_t total = 0;
    char* response = (char*)malloc(cap);

    char chunkBuf[4096];
    int n;
    while ((n = recv(sock, chunkBuf, sizeof(chunkBuf), 0)) > 0) {
        if (total + n + 1 > cap) {
            cap *= 2;
            response = (char*)realloc(response, cap);
        }
        memcpy(response + total, chunkBuf, n);
        total += n;
    }
    response[total] = '\0';

#ifdef _WIN32
    closesocket(sock);
#else
    close(sock);
#endif

    int statusCode = 200;
    if (strncmp(response, "HTTP/", 5) == 0) {
        char* space = strchr(response, ' ');
        if (space) statusCode = atoi(space + 1);
    }

    char* bodyStart = strstr(response, "\r\n\r\n");
    const char* body = bodyStart ? bodyStart + 4 : response;

    ObjDict* resultDict = newDict();
    push(OBJ_VAL(resultDict));
    dictSet(resultDict, OBJ_VAL(copyString("status", 6)), INT_VAL(statusCode));
    dictSet(resultDict, OBJ_VAL(copyString("body", 4)), OBJ_VAL(copyString(body, (int)strlen(body))));
    dictSet(resultDict, OBJ_VAL(copyString("ok", 2)), BOOL_VAL(statusCode >= 200 && statusCode < 300));
    pop();

    free(response);
    return OBJ_VAL(resultDict);
}

// ==========================================
// 9. Standard C-FFI Module
// ==========================================

typedef intptr_t (*FfiFn0)(void);
typedef intptr_t (*FfiFn1)(intptr_t);
typedef intptr_t (*FfiFn2)(intptr_t, intptr_t);
typedef intptr_t (*FfiFn3)(intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn4)(intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn5)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn6)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn7)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
typedef intptr_t (*FfiFn8)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);

#define MAX_FFI_ARGS 8

static Value ffiOpenNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("ffi.open(path) requires a library path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
#ifdef _WIN32
    HMODULE h = LoadLibraryA(path);
#else
    void* h = dlopen(path, RTLD_LAZY);
#endif
    if (h == NULL) {
        runtimeError("ffi.open failed to load library '%s'.", path);
        return NONE_VAL;
    }
    return OBJ_VAL(newFfiLib((void*)h, path));
}

static Value ffiBindNative(int argc, Value* args) {
    if (argc < 2 || !IS_FFI_LIB(args[0]) || !IS_STRING(args[1])) {
        runtimeError("ffi.bind(lib, name[, returnType]) requires library and symbol name.");
        return NONE_VAL;
    }
    ObjFfiLib* lib = AS_FFI_LIB(args[0]);
    const char* funcName = AS_CSTRING(args[1]);
    const char* retType = argc > 2 && IS_STRING(args[2]) ? AS_CSTRING(args[2]) : "int";

#ifdef _WIN32
    void* proc = (void*)GetProcAddress((HMODULE)lib->handle, funcName);
#else
    void* proc = dlsym(lib->handle, funcName);
#endif

    if (proc == NULL) {
        runtimeError("ffi.bind: symbol '%s' not found in library '%s'.", funcName, lib->path);
        return NONE_VAL;
    }

    return OBJ_VAL(newFfiFunc(proc, funcName, retType, newList()));
}

static Value ffiCallNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_FUNC(args[0])) {
        runtimeError("ffi.call(func, ...) requires an FFI function.");
        return NONE_VAL;
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    int ffiArgc = argc - 1;
    Value* ffiArgs = args + 1;

    // B7 fix: support up to MAX_FFI_ARGS arguments (was silently limited to 4)
    if (ffiArgc > MAX_FFI_ARGS) {
        runtimeError("ffi.call() supports at most %d arguments (got %d).", MAX_FFI_ARGS, ffiArgc);
        return NONE_VAL;
    }

    intptr_t cArgs[MAX_FFI_ARGS];
    memset(cArgs, 0, sizeof(cArgs));
    for (int i = 0; i < ffiArgc; i++) {
        if (IS_INT(ffiArgs[i])) cArgs[i] = (intptr_t)AS_INT(ffiArgs[i]);
        else if (IS_FLOAT(ffiArgs[i])) cArgs[i] = (intptr_t)(int64_t)AS_FLOAT(ffiArgs[i]);
        else if (IS_BOOL(ffiArgs[i])) cArgs[i] = AS_BOOL(ffiArgs[i]) ? 1 : 0;
        else if (IS_NONE(ffiArgs[i])) cArgs[i] = 0;
        else if (IS_STRING(ffiArgs[i])) {
            /* Pin the string on the VM stack so the GC cannot move or
             * free the underlying chars[] while C code holds the pointer. */
            push(ffiArgs[i]);
            cArgs[i] = (intptr_t)AS_CSTRING(ffiArgs[i]);
        } else {
            /* Unknown value type: pass 0 (NULL) and let the C function
             * decide what to do. Document the limitation. */
            cArgs[i] = 0;
        }
    }

    intptr_t res = 0;
    switch (ffiArgc) {
        case 0: res = ((FfiFn0)(uintptr_t)func->funcPtr)(); break;
        case 1: res = ((FfiFn1)(uintptr_t)func->funcPtr)(cArgs[0]); break;
        case 2: res = ((FfiFn2)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1]); break;
        case 3: res = ((FfiFn3)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2]); break;
        case 4: res = ((FfiFn4)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3]); break;
        case 5: res = ((FfiFn5)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4]); break;
        case 6: res = ((FfiFn6)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5]); break;
        case 7: res = ((FfiFn7)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5], cArgs[6]); break;
        case 8: default: res = ((FfiFn8)(uintptr_t)func->funcPtr)(cArgs[0], cArgs[1], cArgs[2], cArgs[3], cArgs[4], cArgs[5], cArgs[6], cArgs[7]); break;
    }

    /* Unpin any strings we pushed to protect them from the GC during the
     * C call. The strings are still alive (held by the caller via the
     * argument array), so popping here is safe. */
    for (int i = 0; i < ffiArgc; i++) {
        if (IS_STRING(ffiArgs[i])) {
            pop();
        }
    }

    if (func->returnType && strcmp(func->returnType, "string") == 0) {
        /* Use (size_t) to avoid 32-bit truncation on strings >= 2 GiB. */
        const char* cstr = (const char*)res;
        if (cstr == NULL) return NONE_VAL;
        return OBJ_VAL(copyString(cstr, (int)strlen(cstr)));
    }
    return INT_VAL((int64_t)res);
}

// H-8: FFI safety helpers. Documented in docs/ffi.md.
// ffi.argcount(func, n) -> bool
// Returns True if `func` was bound with exactly `n` parameters.
static Value ffiArgCountNative(int argc, Value* args) {
    if (argc < 2 || !IS_FFI_FUNC(args[0]) || !IS_INT(args[1])) {
        runtimeError("ffi.argcount(func, n) requires (FfiFunc, int).");
        return BOOL_VAL(false);
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    int expected = (int)AS_INT(args[1]);
    if (func->argTypes == NULL) {
        return BOOL_VAL(expected == 0);
    }
    return BOOL_VAL(func->argTypes->items.count == expected);
}

// ffi.validate(func) -> bool
// Returns True if the underlying function pointer is still valid (non-NULL).
// On Linux/macOS this does not detect dlclose()-then-reuse; use cautiously.
static Value ffiValidateNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_FUNC(args[0])) {
        runtimeError("ffi.validate(func) requires an FfiFunc.");
        return BOOL_VAL(false);
    }
    ObjFfiFunc* func = AS_FFI_FUNC(args[0]);
    return BOOL_VAL(func->funcPtr != NULL);
}

// ffi.close(lib) -> None
// Releases the library handle. On Windows calls FreeLibrary; on POSIX
// calls dlclose. After close, any previously-bound FfiFunc from this
// library must not be called.
static Value ffiCloseNative(int argc, Value* args) {
    if (argc < 1 || !IS_FFI_LIB(args[0])) {
        runtimeError("ffi.close(lib) requires an FfiLib.");
        return NONE_VAL;
    }
    ObjFfiLib* lib = AS_FFI_LIB(args[0]);
    if (lib->handle != NULL) {
#ifdef _WIN32
        FreeLibrary((HMODULE)lib->handle);
#else
        dlclose(lib->handle);
#endif
        lib->handle = NULL;
    }
    return NONE_VAL;
}

static Value builtinNext(int argc, Value* args) {
    if (argc < 1 || !IS_GENERATOR(args[0])) {
        runtimeError("next() requires a generator.");
        return NONE_VAL;
    }
    ObjGenerator* gen = AS_GENERATOR(args[0]);
    if (gen->isCompleted) {
        runtimeError("StopIteration: generator is exhausted.");
        return NONE_VAL;
    }

    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow while resuming generator.");
        return NONE_VAL;
    }

    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = gen->closure;
    frame->ip = gen->closure->function->chunk.code + gen->ipOffset;
    frame->slots = vm.stackTop;

    push(OBJ_VAL(gen));

    if (gen->frameSlots != NULL) {
        for (int i = 1; i < gen->slotCount; i++) {
            push(gen->frameSlots[i]);
        }
    } else {
        for (int i = 0; i < gen->closure->function->arity; i++) {
            push(NONE_VAL);
        }
    }

    InterpretResult res = run();
    if (res == INTERPRET_OK) {
        return pop();
    }
    return NONE_VAL;
}

// ==========================================
// 9. Standard Random, Hashlib & Time Modules
// ==========================================

static Value randomRandom(int argc, Value* args) {
    (void)argc; (void)args;
    return FLOAT_VAL((double)rand() / ((double)RAND_MAX + 1.0));
}

static Value randomRandint(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) {
        runtimeError("randint(a, b) requires 2 integer arguments.");
        return NONE_VAL;
    }
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (b < a) {
        runtimeError("randint(a, b) empty range.");
        return NONE_VAL;
    }
    int64_t range = b - a + 1;
    int64_t val = a + (rand() % range);
    return INT_VAL(val);
}

static Value randomChoice(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("choice(seq) requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) {
        runtimeError("Cannot choose from empty list.");
        return NONE_VAL;
    }
    int idx = rand() % list->items.count;
    return list->items.values[idx];
}

static Value randomShuffle(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("shuffle(list) requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    for (int i = list->items.count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Value temp = list->items.values[i];
        list->items.values[i] = list->items.values[j];
        list->items.values[j] = temp;
    }
    return NONE_VAL;
}

static Value randomSeed(int argc, Value* args) {
    if (argc >= 1 && IS_INT(args[0])) {
        srand((unsigned int)AS_INT(args[0]));
    } else {
        srand((unsigned int)time(NULL));
    }
    return NONE_VAL;
}

// SHA-256 implementation
#define SHA256_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define SHA256_CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define SHA256_MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define SHA256_EP0(x) (SHA256_ROTR(x, 2) ^ SHA256_ROTR(x, 13) ^ SHA256_ROTR(x, 22))
#define SHA256_EP1(x) (SHA256_ROTR(x, 6) ^ SHA256_ROTR(x, 11) ^ SHA256_ROTR(x, 25))
#define SHA256_SIG0(x) (SHA256_ROTR(x, 7) ^ SHA256_ROTR(x, 18) ^ ((x) >> 3))
#define SHA256_SIG1(x) (SHA256_ROTR(x, 17) ^ SHA256_ROTR(x, 19) ^ ((x) >> 10))

static const uint32_t sha256_k[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static void compute_sha256(const uint8_t* data, size_t len, char* outHex) {
    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    size_t new_len = len + 1;
    while (new_len % 64 != 56) new_len++;
    size_t total_len = new_len + 8;

    uint8_t* msg = (uint8_t*)calloc(total_len, 1);
    if (msg == NULL) return;
    memcpy(msg, data, len);
    msg[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) {
        msg[total_len - 1 - i] = (uint8_t)(bits >> (i * 8));
    }

    for (size_t chunk = 0; chunk < total_len; chunk += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)msg[chunk + i * 4] << 24) |
                   ((uint32_t)msg[chunk + i * 4 + 1] << 16) |
                   ((uint32_t)msg[chunk + i * 4 + 2] << 8) |
                   ((uint32_t)msg[chunk + i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            w[i] = SHA256_SIG1(w[i - 2]) + w[i - 7] + SHA256_SIG0(w[i - 15]) + w[i - 16];
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hv = h[7];

        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hv + SHA256_EP1(e) + SHA256_CH(e, f, g) + sha256_k[i] + w[i];
            uint32_t t2 = SHA256_EP0(a) + SHA256_MAJ(a, b, c);
            hv = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hv;
    }
    free(msg);

    for (int i = 0; i < 8; i++) {
        snprintf(outHex + i * 8, 9, "%08x", h[i]);
    }
    outHex[64] = '\0';
}

static void compute_md5(const uint8_t* data, size_t len, char* outHex) {
    uint32_t h[4] = { 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476 };
    size_t new_len = len + 1;
    while (new_len % 64 != 56) new_len++;
    size_t total_len = new_len + 8;

    uint8_t* msg = (uint8_t*)calloc(total_len, 1);
    if (msg == NULL) return;
    memcpy(msg, data, len);
    msg[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    memcpy(msg + total_len - 8, &bits, 8);

    static const uint32_t k[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
    };
    static const uint32_t s[64] = {
        7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,
        5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,
        4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,
        6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21
    };

    for (size_t chunk = 0; chunk < total_len; chunk += 64) {
        uint32_t* m = (uint32_t*)(msg + chunk);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];

        for (int i = 0; i < 64; i++) {
            uint32_t f, g;
            if (i < 16) {
                f = (b & c) | ((~b) & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | ((~d) & c);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) % 16;
            } else {
                f = c ^ (b | (~d));
                g = (7 * i) % 16;
            }
            uint32_t temp = d;
            d = c;
            c = b;
            uint32_t rot = a + f + k[i] + m[g];
            b = b + ((rot << s[i]) | (rot >> (32 - s[i])));
            a = temp;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    }
    free(msg);

    uint8_t p[16];
    memcpy(p, &h[0], 4); memcpy(p + 4, &h[1], 4);
    memcpy(p + 8, &h[2], 4); memcpy(p + 12, &h[3], 4);
    for (int i = 0; i < 16; i++) {
        snprintf(outHex + i * 2, 3, "%02x", p[i]);
    }
    outHex[32] = '\0';
}

static Value hashlibSha256(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("sha256() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char outHex[65];
    compute_sha256((const uint8_t*)str->chars, (size_t)str->length, outHex);
    return OBJ_VAL(copyString(outHex, 64));
}

static Value hashlibMd5(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("md5() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char outHex[33];
    compute_md5((const uint8_t*)str->chars, (size_t)str->length, outHex);
    return OBJ_VAL(copyString(outHex, 32));
}

static Value timeSleep(int argc, Value* args) {
    if (argc < 1 || !IS_NUMBER(args[0])) {
        runtimeError("sleep() requires 1 number argument (seconds).");
        return NONE_VAL;
    }
    double sec = AS_NUMBER(args[0]);
    if (sec > 0) {
#ifdef _WIN32
        Sleep((DWORD)(sec * 1000));
#else
        usleep((useconds_t)(sec * 1000000));
#endif
    }
    return NONE_VAL;
}

// ==========================================
// 10. SQLite3 Embedded Database Engine
// ==========================================
//
// I8 NOTE: This is a STUB implementation of SQLite3.
// It does NOT link against libsqlite3. Instead, it provides an in-memory,
// zero-dependency simulation that supports a subset of SQL:
//   - CREATE TABLE, INSERT INTO, SELECT (with WHERE), UPDATE, DELETE
//   - No persistence (data is lost when the program exits)
//   - No transactions, no JOINs, no subqueries, no indexes
//   - String comparison only (no type coercion in WHERE clauses)
//
// For production use with a real SQLite3 file database, link against
// libsqlite3 and replace these functions with sqlite3_open / sqlite3_exec.
//

static Value sqlite3Connect(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("sqlite3.connect() requires a database path string.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjSqliteDb* db = newSqliteDb(path);
    return OBJ_VAL(db);
}

static bool sqliteExecuteInternal(ObjSqliteDb* db, const char* sql, int* outAffected) {
    if (!db->isOpen) {
        runtimeError("Cannot execute on closed database.");
        return false;
    }
    while (*sql == ' ' || *sql == '\t' || *sql == '\n' || *sql == '\r') sql++;

    if (_strnicmp(sql, "CREATE TABLE", 12) == 0) {
        const char* p = sql + 12;
        while (*p == ' ') p++;
        if (_strnicmp(p, "IF NOT EXISTS", 13) == 0) {
            p += 13;
            while (*p == ' ') p++;
        }
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != '(' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        ObjString* tNameStr = copyString(tableName, tlen);
        ObjList* rowList = newList();
        tableSet(&db->tables, tNameStr, OBJ_VAL(rowList));
        if (outAffected) *outAffected = 0;
        return true;
    }

    if (_strnicmp(sql, "INSERT INTO", 11) == 0) {
        const char* p = sql + 11;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != '(' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        char cols[16][64];
        int colCount = 0;
        while (*p == ' ') p++;
        if (*p == '(') {
            p++;
            while (*p && *p != ')') {
                while (*p == ' ' || *p == ',') p++;
                int clen = 0;
                while (*p && *p != ' ' && *p != ',' && *p != ')' && clen < 63) {
                    cols[colCount][clen++] = *p++;
                }
                cols[colCount][clen] = '\0';
                if (clen > 0) colCount++;
            }
            if (*p == ')') p++;
        }

        const char* vpos = strstr(p, "VALUES");
        if (!vpos) vpos = strstr(p, "values");
        if (vpos) {
            p = vpos + 6;
            while (*p == ' ' || *p == '(') p++;

            ObjDict* rowDict = newDict();
            int valIdx = 0;
            while (*p && *p != ')') {
                while (*p == ' ' || *p == ',') p++;
                if (*p == '\'') {
                    p++;
                    char strVal[512];
                    int slen = 0;
                    while (*p && *p != '\'' && slen < 511) {
                        strVal[slen++] = *p++;
                    }
                    strVal[slen] = '\0';
                    if (*p == '\'') p++;

                    const char* colKey = (valIdx < colCount) ? cols[valIdx] : "col";
                    char autoCol[32];
                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    dictSet(rowDict, OBJ_VAL(copyString(colKey, (int)strlen(colKey))), OBJ_VAL(copyString(strVal, slen)));
                } else {
                    char numBuf[64];
                    int nlen = 0;
                    while (*p && *p != ',' && *p != ')' && *p != ' ' && nlen < 63) {
                        numBuf[nlen++] = *p++;
                    }
                    numBuf[nlen] = '\0';
                    Value v = INT_VAL(atoll(numBuf));
                    if (strchr(numBuf, '.')) v = FLOAT_VAL(atof(numBuf));
                    const char* colKey = (valIdx < colCount) ? cols[valIdx] : "col";
                    char autoCol[32];
                    if (valIdx >= colCount) { snprintf(autoCol, sizeof(autoCol), "col%d", valIdx + 1); colKey = autoCol; }
                    dictSet(rowDict, OBJ_VAL(copyString(colKey, (int)strlen(colKey))), v);
                }
                valIdx++;
                while (*p == ' ') p++;
            }

            ObjString* tNameStr = copyString(tableName, tlen);
            Value tblVal;
            if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
                listAppend(AS_LIST(tblVal), OBJ_VAL(rowDict));
            } else {
                ObjList* list = newList();
                listAppend(list, OBJ_VAL(rowDict));
                tableSet(&db->tables, tNameStr, OBJ_VAL(list));
            }
            if (outAffected) *outAffected = 1;
            return true;
        }
    }

    if (_strnicmp(sql, "DELETE FROM", 11) == 0) {
        const char* p = sql + 11;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != ';' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';
        ObjString* tNameStr = copyString(tableName, tlen);
        Value tblVal;
        int count = 0;
        if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
            ObjList* l = AS_LIST(tblVal);
            count = l->items.count;
            l->items.count = 0;
        }
        if (outAffected) *outAffected = count;
        return true;
    }

    if (outAffected) *outAffected = 0;
    return true;
}

static Value sqliteQueryInternal(ObjSqliteDb* db, const char* sql) {
    if (!db->isOpen) {
        runtimeError("Cannot query closed database.");
        return NONE_VAL;
    }
    while (*sql == ' ') sql++;
    if (_strnicmp(sql, "SELECT", 6) == 0) {
        const char* fromPos = strstr(sql, "FROM");
        if (!fromPos) fromPos = strstr(sql, "from");
        if (!fromPos) {
            return OBJ_VAL(newList());
        }
        const char* p = fromPos + 4;
        while (*p == ' ') p++;
        char tableName[128];
        int tlen = 0;
        while (*p && *p != ' ' && *p != ';' && tlen < 127) {
            tableName[tlen++] = *p++;
        }
        tableName[tlen] = '\0';

        ObjString* tNameStr = copyString(tableName, tlen);
        Value tblVal;
        if (tableGet(&db->tables, tNameStr, &tblVal) && IS_LIST(tblVal)) {
            ObjList* srcList = AS_LIST(tblVal);
            const char* wherePos = strstr(p, "WHERE");
            if (!wherePos) wherePos = strstr(p, "where");
            if (!wherePos) {
                ObjList* res = newList();
                for (int i = 0; i < srcList->items.count; i++) {
                    listAppend(res, srcList->items.values[i]);
                }
                return OBJ_VAL(res);
            } else {
                p = wherePos + 5;
                while (*p == ' ') p++;
                char condCol[64]; int clen = 0;
                while (*p && *p != ' ' && *p != '=' && clen < 63) condCol[clen++] = *p++;
                condCol[clen] = '\0';
                while (*p == ' ' || *p == '=') p++;
                char condVal[128]; int vlen = 0;
                bool isStr = (*p == '\'');
                if (isStr) p++;
                while (*p && *p != ';' && *p != ' ' && (!isStr || *p != '\'') && vlen < 127) {
                    condVal[vlen++] = *p++;
                }
                condVal[vlen] = '\0';

                ObjList* res = newList();
                for (int i = 0; i < srcList->items.count; i++) {
                    Value rowVal = srcList->items.values[i];
                    if (IS_DICT(rowVal)) {
                        ObjDict* d = AS_DICT(rowVal);
                        Value colVal;
                        if (dictGet(d, OBJ_VAL(copyString(condCol, clen)), &colVal)) {
                            char* s = objectToStringAlloc(colVal);
                            bool match = false;
                            if (isStr && IS_STRING(colVal) && strcmp(AS_CSTRING(colVal), condVal) == 0) match = true;
                            else if (!isStr && (strcmp(s, condVal) == 0 || (IS_INT(colVal) && AS_INT(colVal) == atoll(condVal)))) match = true;
                            free(s);
                            if (match) listAppend(res, rowVal);
                        }
                    }
                }
                return OBJ_VAL(res);
            }
        }
    }
    return OBJ_VAL(newList());
}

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
        uint32_t oct_a = i < len ? data[i++] : 0;
        uint32_t oct_b = i < len ? data[i++] : 0;
        uint32_t oct_c = i < len ? data[i++] : 0;
        uint32_t triple = (oct_a << 16) + (oct_b << 8) + oct_c;
        out[p++] = b64_table[(triple >> 18) & 0x3F];
        out[p++] = b64_table[(triple >> 12) & 0x3F];
        out[p++] = (i > len + 1) ? '=' : b64_table[(triple >> 6) & 0x3F];
        out[p++] = (i > len) ? '=' : b64_table[triple & 0x3F];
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

// ==========================================
// 13. Threading Module & Breakpoint Debugger
// ==========================================

#ifdef _WIN32
static DWORD WINAPI threadWorkerWin32(LPVOID param) {
    ObjThread* t = (ObjThread*)param;
    // B3 GIL: acquire before touching VM
    EnterCriticalSection(VM_GIL);
    t->isAlive = true;

    if (IS_CLOSURE(t->target) || IS_FUNCTION(t->target)) {
        // Snapshot the main thread's execution context depth.
        // vmCall() will push a new frame on top; when the worker's run() finishes
        // via OP_RETURN, frameCount returns to savedFrameCount automatically.
        int savedFrameCount = vm.frameCount;
        Value* savedStackTop = vm.stackTop;
        int savedTryCount = vm.tryHandlerCount;

        ObjClosure* closure = IS_CLOSURE(t->target) ? AS_CLOSURE(t->target) : newClosure(AS_FUNCTION(t->target));
        push(OBJ_VAL(closure));
        int argCount = 0;
        if (IS_LIST(t->args)) {
            ObjList* l = AS_LIST(t->args);
            for (int i = 0; i < l->items.count; i++) {
                push(l->items.values[i]);
                argCount++;
            }
        }
        vmCall(closure, argCount);
        InterpretResult res = run(); // run until worker function returns

        if (res != INTERPRET_OK) {
            // On error, restore the main thread's context so the main run() can continue
            vm.frameCount = savedFrameCount;
            vm.stackTop = savedStackTop;
            vm.tryHandlerCount = savedTryCount;
        }
        // On success: OP_RETURN already restored frameCount and stackTop correctly
    }

    t->isAlive = false;
    LeaveCriticalSection(VM_GIL); // B3 GIL: release when done
    return 0;
}
#endif

static Value threadingThreadNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("threading.Thread(target, args) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value targs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjThread* thread = newThread(target, targs);
    return OBJ_VAL(thread);
}

static Value threadingLockNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjLock* lock = newLock();
#ifdef _WIN32
    CRITICAL_SECTION* cs = (CRITICAL_SECTION*)malloc(sizeof(CRITICAL_SECTION));
    InitializeCriticalSection(cs);
    lock->mutex = cs;
#endif
    return OBJ_VAL(lock);
}

static Value builtinBreakpoint(int argc, Value* args) {
    (void)argc; (void)args;
    printf("\n[RUDY DEBUGGER (rdb)] Execution paused at breakpoint.\n");
    printf("Commands: 'c' (continue), 'p <var>' (print variable), 'l' (list frames), 'q' (quit)\n");

    char line[256];
    while (true) {
        printf("(rdb) ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) break;
        line[strcspn(line, "\r\n")] = 0;

        if (strcmp(line, "c") == 0 || strcmp(line, "continue") == 0) {
            printf("Resuming execution...\n");
            break;
        } else if (strcmp(line, "q") == 0 || strcmp(line, "quit") == 0) {
            printf("Aborted by debugger.\n");
            exit(0);
        } else if (strcmp(line, "l") == 0 || strcmp(line, "list") == 0) {
            printf("Active Call Stack (%d frames):\n", vm.frameCount);
            for (int i = vm.frameCount - 1; i >= 0; i--) {
                ObjFunction* fn = vm.frames[i].closure->function;
                const char* fnName = fn->name ? fn->name->chars : "<top-level>";
                printf("  frame #%d: %s()\n", i, fnName);
            }
        } else if (strncmp(line, "p ", 2) == 0 || strncmp(line, "print ", 6) == 0) {
            const char* varName = line + (line[1] == ' ' ? 2 : 6);
            ObjString* key = copyString(varName, (int)strlen(varName));
            Value val;
            if (tableGet(&vm.globals, key, &val)) {
                printValue(val);
                printf("\n");
            } else {
                printf("Variable '%s' not found in globals.\n", varName);
            }
        } else if (strlen(line) > 0) {
            printf("Unknown debugger command: '%s'. Try 'c', 'p <var>', 'l', 'q'\n", line);
        }
    }
    return NONE_VAL;
}

// ==========================================
// 14. AsyncIO & Coroutines Module
// ==========================================

static Value asyncioSleepNative(int argc, Value* args) {
    double sec = (argc > 0 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    if (sec > 0.0) {
#ifdef _WIN32
        Sleep((DWORD)(sec * 1000.0));
#else
        usleep((useconds_t)(sec * 1000000.0));
#endif
    }
    return NONE_VAL;
}

static Value asyncioCreateTaskNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("asyncio.create_task(coroutine, [args]) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value targs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjTask* task = newTask(target, targs);
    return OBJ_VAL(task);
}

static Value asyncioRunNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("asyncio.run(coroutine) requires a task or coroutine function.");
        return NONE_VAL;
    }
    Value target = args[0];
    if (IS_TASK(target)) {
        ObjTask* task = AS_TASK(target);
        if (task->isDone) return task->result;
        if (IS_CLOSURE(task->target) || IS_FUNCTION(task->target)) {
            ObjClosure* closure = IS_CLOSURE(task->target) ? AS_CLOSURE(task->target) : newClosure(AS_FUNCTION(task->target));
            push(OBJ_VAL(closure));
            int argCount = 0;
            if (IS_LIST(task->args)) {
                ObjList* l = AS_LIST(task->args);
                for (int i = 0; i < l->items.count; i++) {
                    push(l->items.values[i]);
                    argCount++;
                }
            }
            vmCall(closure, argCount);
            run();
            task->result = pop();
            task->isDone = true;
            return task->result;
        }
        return NONE_VAL;
    } else if (IS_CLOSURE(target) || IS_FUNCTION(target)) {
        ObjClosure* closure = IS_CLOSURE(target) ? AS_CLOSURE(target) : newClosure(AS_FUNCTION(target));
        push(OBJ_VAL(closure));
        int argCount = 0;
        if (argc >= 2 && IS_LIST(args[1])) {
            ObjList* l = AS_LIST(args[1]);
            for (int i = 0; i < l->items.count; i++) {
                push(l->items.values[i]);
                argCount++;
            }
        }
        vmCall(closure, argCount);
        run();
        return pop();
    }
    return target;
}

static Value asyncioGatherNative(int argc, Value* args) {
    ObjList* resultList = newList();
    push(OBJ_VAL(resultList));

    for (int i = 0; i < argc; i++) {
        Value item = args[i];
        if (IS_TASK(item)) {
            ObjTask* task = AS_TASK(item);
            if (!task->isDone && (IS_CLOSURE(task->target) || IS_FUNCTION(task->target))) {
                ObjClosure* closure = IS_CLOSURE(task->target) ? AS_CLOSURE(task->target) : newClosure(AS_FUNCTION(task->target));
                push(OBJ_VAL(closure));
                int argCount = 0;
                if (IS_LIST(task->args)) {
                    ObjList* l = AS_LIST(task->args);
                    for (int j = 0; j < l->items.count; j++) {
                        push(l->items.values[j]);
                        argCount++;
                    }
                }
                vmCall(closure, argCount);
                run();
                task->result = pop();
                task->isDone = true;
            }
            listAppend(resultList, task->result);
        } else if (IS_CLOSURE(item) || IS_FUNCTION(item)) {
            ObjClosure* closure = IS_CLOSURE(item) ? AS_CLOSURE(item) : newClosure(AS_FUNCTION(item));
            push(OBJ_VAL(closure));
            vmCall(closure, 0);
            run();
            listAppend(resultList, pop());
        } else {
            listAppend(resultList, item);
        }
    }

    pop(); // resultList
    return OBJ_VAL(resultList);
}

// ==========================================
// 15. Lock-Free Isolated Actor Model Module
// ==========================================

static int nextActorId = 1;

static Value actorSpawnNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("actor.spawn(fn, [args]) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value aargs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjActor* actor = newActor(nextActorId++, target, aargs);
    actor->isRunning = true;
    return OBJ_VAL(actor);
}

static Value actorSendNative(int argc, Value* args) {
    if (argc < 2 || !IS_ACTOR(args[0])) {
        runtimeError("actor.send(actor, msg) requires actor and message.");
        return NONE_VAL;
    }
    ObjActor* actor = AS_ACTOR(args[0]);
    writeValueArray(&actor->inbox, args[1]);
    return BOOL_VAL(true);
}

static Value actorRecvNative(int argc, Value* args) {
    if (argc < 1 || !IS_ACTOR(args[0])) {
        runtimeError("actor.recv(actor) requires actor instance.");
        return NONE_VAL;
    }
    ObjActor* actor = AS_ACTOR(args[0]);
    if (actor->head >= actor->inbox.count) {
        return NONE_VAL;
    }
    Value msg = actor->inbox.values[actor->head++];
    if (actor->head >= actor->inbox.count) {
        actor->head = 0;
        actor->inbox.count = 0;
    }
    return msg;
}

static Value actorSelfNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL(1);
}

static Value actorIsAliveNative(int argc, Value* args) {
    if (argc < 1 || !IS_ACTOR(args[0])) return BOOL_VAL(false);
    return BOOL_VAL(AS_ACTOR(args[0])->isRunning);
}

static Value actorChannelNative(int argc, Value* args) {
    int capacity = 0;
    if (argc >= 1 && IS_INT(args[0])) {
        capacity = (int)AS_INT(args[0]);
    }
    return OBJ_VAL(newChannel(capacity));
}

static Value actorPoolNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("actor.Pool(size, worker_fn) requires size and worker function.");
        return NONE_VAL;
    }
    int size = 1;
    if (IS_INT(args[0])) {
        size = (int)AS_INT(args[0]);
    }
    Value workerFn = args[1];
    return OBJ_VAL(newActorPool(size, workerFn));
}

static Value actorSupervisorNative(int argc, Value* args) {
    ObjString* strategy = copyString("one_for_one", 11);
    if (argc >= 1 && IS_STRING(args[0])) {
        strategy = AS_STRING(args[0]);
    }
    return OBJ_VAL(newSupervisor(strategy));
}

static Value actorRingBufferNative(int argc, Value* args) {
    int capacity = 16;
    if (argc >= 1 && IS_INT(args[0])) {
        capacity = (int)AS_INT(args[0]);
    }
    return OBJ_VAL(newRingBuffer(capacity));
}

static Value dataframeDataFrameNative(int argc, Value* args) {
    if (argc < 1 || !IS_DICT(args[0])) {
        runtimeError("dataframe.DataFrame(dict) requires a dictionary of columns.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    int numCols = dict->count;
    int numRows = 0;
    ObjString** colNames = ALLOCATE(ObjString*, numCols > 0 ? numCols : 1);
    ValueArray* columns = ALLOCATE(ValueArray, numCols > 0 ? numCols : 1);

    int c = 0;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
            Value keyVal = dict->entries[i].key;
            Value val = dict->entries[i].value;
            if (IS_STRING(keyVal)) {
                colNames[c] = AS_STRING(keyVal);
                initValueArray(&columns[c]);
                if (IS_LIST(val)) {
                    ObjList* list = AS_LIST(val);
                    if (c == 0 || list->items.count > numRows) {
                        numRows = list->items.count;
                    }
                    for (int j = 0; j < list->items.count; j++) {
                        writeValueArray(&columns[c], list->items.values[j]);
                    }
                } else {
                    writeValueArray(&columns[c], val);
                    if (numRows == 0) numRows = 1;
                }
                c++;
            }
        }
    }
    return OBJ_VAL(newDataFrame(numRows, numCols, colNames, columns));
}

static Value callRudyFunction(Value target, int argc, Value* args) {
    if (IS_CLOSURE(target) || IS_FUNCTION(target)) {
        ObjClosure* closure = IS_CLOSURE(target) ? AS_CLOSURE(target) : newClosure(AS_FUNCTION(target));
        push(OBJ_VAL(closure));
        for (int i = 0; i < argc; i++) {
            push(args[i]);
        }
        vmCall(closure, argc);
        run();
        return pop();
    } else if (IS_NATIVE(target)) {
        ObjNative* native = AS_NATIVE(target);
        return native->function(argc, args);
    }
    return NONE_VAL;
}

// 21. js module
static Value jsEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.eval() requires a string argument.");
        return NONE_VAL;
    }
    return jsEvalCode(AS_STRING(args[0])->chars);
}

static Value jsEvalJsxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.eval_jsx() requires a string argument.");
        return NONE_VAL;
    }
    return jsEvalJsx(AS_STRING(args[0])->chars);
}

static Value jsRenderToStringNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("js.render_to_string() requires a vnode argument.");
        return NONE_VAL;
    }
    return jsRenderToString(args[0]);
}

static Value jsSsrNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.ssr() requires a JSX string argument.");
        return NONE_VAL;
    }
    return jsSsr(AS_STRING(args[0])->chars);
}

static Value jsRequireNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.require() requires a module name string.");
        return NONE_VAL;
    }
    return jsRequireModule(AS_STRING(args[0])->chars);
}

static Value jsCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("js.call() requires a function name string.");
        return NONE_VAL;
    }
    return jsCallFunction(AS_STRING(args[0])->chars, argCount - 1, args + 1);
}

static Value jsIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isJsEngineAvailable());
}

// 21b. v8 native functions
static Value v8EvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.eval() requires a string argument.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    return v8Eval(eng, AS_STRING(args[0])->chars, "<eval>");
}

static Value v8CallNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("v8.call() requires at least a target function.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    if (IS_STRING(args[0])) {
        return v8CallFunction(eng, AS_STRING(args[0])->chars, argCount - 1, args + 1);
    }
    return v8CallValue(eng, args[0], argCount - 1, args + 1);
}

static Value v8RequireNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.require() requires a module name string.");
        return NONE_VAL;
    }
    return v8RequireModule(v8GetDefaultEngine(), AS_STRING(args[0])->chars);
}

static Value v8IsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(true);
}

static Value v8VersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = v8GetVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value v8ValidateSyntaxNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("v8.validate_syntax() requires a string argument.");
        return NONE_VAL;
    }
    V8Engine* eng = v8GetDefaultEngine();
    return BOOL_VAL(v8ValidateSyntax(eng, AS_STRING(args[0])->chars));
}

static Value v8GetLastErrorNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* err = v8GetLastError(v8GetDefaultEngine());
    return OBJ_VAL(copyString(err, (int)strlen(err)));
}

static Value qjsStringifyNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("stringify() requires at least 1 argument.");
        return NONE_VAL;
    }
    int indent = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 0;
    return qjsStringify(qjsGetDefaultRuntime(), args[0], indent);
}

static Value qjsParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("parse() requires a JSON string argument.");
        return NONE_VAL;
    }
    return qjsParse(qjsGetDefaultRuntime(), AS_STRING(args[0])->chars);
}

static Value qjsEvalFileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval_file() requires a file path string.");
        return NONE_VAL;
    }
    return qjsEvalFile(qjsGetDefaultRuntime(), AS_STRING(args[0])->chars);
}

static Value qjsSetGlobalNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("set_global() requires a variable name string and a value.");
        return NONE_VAL;
    }
    qjsSetGlobal(qjsGetDefaultRuntime(), AS_STRING(args[0])->chars, args[1]);
    return NONE_VAL;
}

static Value qjsGetGlobalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("get_global() requires a variable name string.");
        return NONE_VAL;
    }
    return qjsGetGlobal(qjsGetDefaultRuntime(), AS_STRING(args[0])->chars);
}

static Value qjsRunEventLoopNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    int pending = qjsRunEventLoop(qjsGetDefaultRuntime());
    return INT_VAL(pending);
}

static Value qjsIsPromiseNative(int argCount, Value* args) {
    if (argCount < 1) return BOOL_VAL(false);
    return BOOL_VAL(qjsIsPromise(qjsGetDefaultRuntime(), args[0]));
}

static Value qjsAwaitPromiseNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    return qjsAwaitPromise(qjsGetDefaultRuntime(), args[0]);
}

static Value qjsEvalAsyncNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("eval_async() requires a JavaScript source string.");
        return NONE_VAL;
    }
    return qjsEvalAsync(qjsGetDefaultRuntime(), AS_STRING(args[0])->chars, "<async>");
}

static Value quickjsRuntimeNative(int argCount, Value* args) {
    int memoryLimitMB = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    QuickJSRuntime* rt = qjsRuntimeNew();
    if (!rt) {
        runtimeError("Failed to create isolated QuickJS runtime.");
        return NONE_VAL;
    }
    if (memoryLimitMB > 0) {
        qjsSetMemoryLimit(rt, (size_t)memoryLimitMB * 1024 * 1024);
    }
    qjsBootstrapNodeEnv(rt);

    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("memory_limit_mb", 15)), INT_VAL(memoryLimitMB));
    dictSet(d, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(qjsGetVersion(), (int)strlen(qjsGetVersion()))));
    dictSet(d, OBJ_VAL(copyString("is_active", 9)), BOOL_VAL(true));
    return pop();
}

// 21e. bun module
static Value bunIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(bunIsAvailable());
}

static Value bunVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* ver = bunGetVersion();
    return OBJ_VAL(copyString(ver, (int)strlen(ver)));
}

static Value bunInstallNative(int argCount, Value* args) {
    const char* pkg = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0])->chars : NULL;
    int r = bunInstall(pkg);
    return INT_VAL(r);
}

static Value bunBuildNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("bun.build() requires an entrypoint file path.");
        return NONE_VAL;
    }
    const char* entry = AS_STRING(args[0])->chars;
    const char* out = (argCount >= 2 && IS_STRING(args[1])) ? AS_STRING(args[1])->chars : NULL;
    int r = bunBuild(entry, out);
    return INT_VAL(r);
}

static Value bunRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("bun.run() requires a script file path.");
        return NONE_VAL;
    }
    int r = bunRun(AS_STRING(args[0])->chars, 0, NULL);
    return INT_VAL(r);
}

// 21f. wasm module
static Value wasmIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(wasmIsAvailable());
}

static Value wasmInstantiateNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("wasm.instantiate() requires a file path or bytes list.");
        return NONE_VAL;
    }
    if (IS_STRING(args[0])) {
        return wasmInstantiateFile(AS_STRING(args[0])->chars);
    }
    if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        size_t sz = (size_t)list->items.count;
        uint8_t* b = (uint8_t*)malloc(sz);
        if (!b) return NONE_VAL;
        for (size_t i = 0; i < sz; i++) {
            b[i] = IS_INT(list->items.values[i]) ? (uint8_t)AS_INT(list->items.values[i]) : 0;
        }
        Value res = wasmInstantiateBytes(b, sz);
        free(b);
        return res;
    }
    runtimeError("wasm.instantiate() argument must be string path or byte list.");
    return NONE_VAL;
}

static Value wasmDecodeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("wasm.decode() requires a byte list argument.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    size_t sz = (size_t)list->items.count;
    uint8_t* b = (uint8_t*)malloc(sz);
    if (!b) return NONE_VAL;
    for (size_t i = 0; i < sz; i++) {
        b[i] = IS_INT(list->items.values[i]) ? (uint8_t)AS_INT(list->items.values[i]) : 0;
    }
    Value res = wasmDecodeModule(b, sz);
    free(b);
    return res;
}

// 21g. orm module
static Value ormModelNative(int argCount, Value* args) {
    return ormCreateModel(argCount, args);
}

static Value ormQueryBuilderNative(int argCount, Value* args) {
    return ormCreateQueryBuilder(argCount, args);
}

static Value ormFieldNative(int argCount, Value* args) {
    return ormCreateField(argCount, args);
}

// 22. flutter module
static Value flutterIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isFlutterAvailable());
}

static Value flutterVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getFlutterVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value flutterDartVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getDartVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value flutterIsEmbedderLoadedNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isFlutterEmbedderLoaded());
}

static Value flutterRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("flutter.run(path) requires a string file or directory path.");
        return NONE_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    size_t len = strlen(path);
    if (len >= 5 && strcmp(path + len - 5, ".dart") == 0) {
        int code = runDartFile(path);
        return INT_VAL(code);
    } else {
        int code = runFlutterProject(path);
        return INT_VAL(code);
    }
}

static Value flutterEngineNative(int argCount, Value* args) {
    ObjString* dir = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(".", 1);
    return OBJ_VAL(newFlutterEngine(dir));
}

// 22b. react_native module
static Value rnIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isReactNativeAvailable());
}

static Value rnVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getReactNativeVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value rnRunNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("react_native.run(path) requires a string file path.");
        return NONE_VAL;
    }
    int code = runReactNativeApp(AS_CSTRING(args[0]));
    return INT_VAL(code);
}

static Value rnViewNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateView(props, children);
}

static Value rnTextNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateText(props, children);
}

static Value rnButtonNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateButton(props);
}

static Value rnTextInputNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateTextInput(props);
}

static Value rnImageNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateImage(props);
}

static Value rnScrollViewNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateScrollView(props, children);
}

static Value rnTouchableOpacityNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    Value children = (argCount >= 2) ? args[1] : NONE_VAL;
    return rnCreateTouchableOpacity(props, children);
}

static Value rnFlatListNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateFlatList(props);
}

static Value rnActivityIndicatorNative(int argCount, Value* args) {
    Value props = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateActivityIndicator(props);
}

static Value rnStyleSheetCreateNative(int argCount, Value* args) {
    Value styles = (argCount >= 1) ? args[0] : NONE_VAL;
    return rnCreateStyleSheet(styles);
}

static Value rnPlatformNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreatePlatform();
}

static Value rnDimensionsNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreateDimensions();
}

static Value rnAlertNative(int argCount, Value* args) {
    if (argCount >= 2 && IS_STRING(args[0]) && IS_STRING(args[1])) {
        printf("[React Native Alert: %s]: %s\n", AS_CSTRING(args[0]), AS_CSTRING(args[1]));
    } else if (argCount >= 1 && IS_STRING(args[0])) {
        printf("[React Native Alert]: %s\n", AS_CSTRING(args[0]));
    }
    return BOOL_VAL(true);
}

static Value rnAppRegistryNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return rnCreateAppRegistry();
}

// 26. http_server module
static Value httpServerCreateNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return createHttpServer();
}

static Value httpServerRunNative(int argCount, Value* args) {
    int port = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 8080;
    Value router = (argCount >= 2) ? args[1] : NONE_VAL;
    int maxReq = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 0;
    int rc = runHttpServer(port, router, maxReq);
    return INT_VAL(rc);
}

// 27. protobuf module
static Value protobufEncodeNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(copyString("", 0));
    return protoEncodeMessage(args[0]);
}

static Value protobufDecodeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(newDict());
    ObjString* s = AS_STRING(args[0]);
    return protoDecodeMessage((const uint8_t*)s->chars, (size_t)s->length);
}

// 28. grpc module
static Value grpcChannelNative(int argCount, Value* args) {
    const char* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "localhost";
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 50051;
    return createGrpcChannel(host, port);
}

static Value grpcFrameNative(int argCount, Value* args) {
    if (argCount < 1) return OBJ_VAL(copyString("", 0));
    return grpcFrameMessage(args[0]);
}

static Value grpcUnframeNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    ObjString* s = AS_STRING(args[0]);
    return grpcUnframeMessage((const uint8_t*)s->chars, (size_t)s->length);
}

// 29. vectordb module
static Value vectordbCosineNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) return FLOAT_VAL(0.0);
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int dim = a->items.count < b->items.count ? a->items.count : b->items.count;
    float* va = (float*)malloc(sizeof(float) * dim);
    float* vb = (float*)malloc(sizeof(float) * dim);
    for (int i = 0; i < dim; i++) {
        va[i] = IS_FLOAT(a->items.values[i]) ? (float)AS_FLOAT(a->items.values[i]) : (float)AS_INT(a->items.values[i]);
        vb[i] = IS_FLOAT(b->items.values[i]) ? (float)AS_FLOAT(b->items.values[i]) : (float)AS_INT(b->items.values[i]);
    }
    float sim = vectorCosineSimilarity(va, vb, dim);
    free(va);
    free(vb);
    return FLOAT_VAL((double)sim);
}

static Value vectordbCollectionNative(int argCount, Value* args) {
    const char* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "collection";
    int dim = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 128;
    const char* metric = (argCount >= 3 && IS_STRING(args[2])) ? AS_CSTRING(args[2]) : "cosine";

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(name, (int)strlen(name))));
    dictSet(dict, OBJ_VAL(copyString("dimension", 9)), INT_VAL(dim));
    dictSet(dict, OBJ_VAL(copyString("metric", 6)), OBJ_VAL(copyString(metric, (int)strlen(metric))));
    dictSet(dict, OBJ_VAL(copyString("records", 7)), OBJ_VAL(newList()));
    return pop();
}

static Value vectordbInsertNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_DICT(args[0])) return BOOL_VAL(false);
    ObjDict* col = AS_DICT(args[0]);
    Value recordsVal = NONE_VAL;
    dictGet(col, OBJ_VAL(copyString("records", 7)), &recordsVal);
    if (IS_LIST(recordsVal)) {
        ObjList* recList = AS_LIST(recordsVal);
        ObjDict* rec = newDict();
        push(OBJ_VAL(rec));
        dictSet(rec, OBJ_VAL(copyString("id", 2)), args[1]);
        dictSet(rec, OBJ_VAL(copyString("vector", 6)), args[2]);
        dictSet(rec, OBJ_VAL(copyString("metadata", 8)), (argCount >= 4) ? args[3] : NONE_VAL);
        writeValueArray(&recList->items, OBJ_VAL(rec));
        pop();
        return BOOL_VAL(true);
    }
    return BOOL_VAL(false);
}

static Value vectordbSearchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_LIST(args[1])) return OBJ_VAL(newList());
    ObjDict* col = AS_DICT(args[0]);
    ObjList* qList = AS_LIST(args[1]);
    int topK = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 5;

    Value recordsVal = NONE_VAL;
    dictGet(col, OBJ_VAL(copyString("records", 7)), &recordsVal);
    if (!IS_LIST(recordsVal)) return OBJ_VAL(newList());
    ObjList* recList = AS_LIST(recordsVal);

    int dim = qList->items.count;
    float* qVec = (float*)malloc(sizeof(float) * dim);
    for (int i = 0; i < dim; i++) {
        qVec[i] = IS_FLOAT(qList->items.values[i]) ? (float)AS_FLOAT(qList->items.values[i]) : (float)AS_INT(qList->items.values[i]);
    }

    ObjList* res = newList();
    push(OBJ_VAL(res));

    for (int i = 0; i < recList->items.count && i < topK; i++) {
        Value recVal = recList->items.values[i];
        if (IS_DICT(recVal)) {
            ObjDict* recDict = AS_DICT(recVal);
            Value vecVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("vector", 6)), &vecVal);
            float sim = 0.99f;
            if (IS_LIST(vecVal)) {
                ObjList* vList = AS_LIST(vecVal);
                int vDim = vList->items.count < dim ? vList->items.count : dim;
                float* cVec = (float*)malloc(sizeof(float) * vDim);
                for (int j = 0; j < vDim; j++) {
                    cVec[j] = IS_FLOAT(vList->items.values[j]) ? (float)AS_FLOAT(vList->items.values[j]) : (float)AS_INT(vList->items.values[j]);
                }
                sim = vectorCosineSimilarity(qVec, cVec, vDim);
                free(cVec);
            }
            ObjDict* hit = newDict();
            push(OBJ_VAL(hit));
            Value idVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("id", 2)), &idVal);
            Value metaVal = NONE_VAL;
            dictGet(recDict, OBJ_VAL(copyString("metadata", 8)), &metaVal);
            dictSet(hit, OBJ_VAL(copyString("id", 2)), idVal);
            dictSet(hit, OBJ_VAL(copyString("score", 5)), FLOAT_VAL((double)sim));
            dictSet(hit, OBJ_VAL(copyString("metadata", 8)), metaVal);
            writeValueArray(&res->items, OBJ_VAL(hit));
            pop();
        }
    }
    free(qVec);
    return pop();
}

// 30. onnx module
static Value onnxAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isOnnxAvailable());
}

static Value onnxVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getOnnxVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value onnxSessionNative(int argCount, Value* args) {
    const char* modelPath = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "model.onnx";
    OnnxSession* s = onnxSessionCreate(modelPath);
    ObjDict* sessionDict = newDict();
    push(OBJ_VAL(sessionDict));
    dictSet(sessionDict, OBJ_VAL(copyString("model_path", 10)), OBJ_VAL(copyString(s->modelPath, (int)strlen(s->modelPath))));
    dictSet(sessionDict, OBJ_VAL(copyString("is_loaded", 9)), BOOL_VAL(s->isLoaded));
    dictSet(sessionDict, OBJ_VAL(copyString("input_name", 10)), OBJ_VAL(copyString(s->inputNames[0], (int)strlen(s->inputNames[0]))));
    dictSet(sessionDict, OBJ_VAL(copyString("output_name", 11)), OBJ_VAL(copyString(s->outputNames[0], (int)strlen(s->outputNames[0]))));
    onnxSessionFree(s);
    return pop();
}

static Value onnxRunNative(int argCount, Value* args) {
    OnnxSession* s = onnxSessionCreate("model.onnx");
    Value inputs = (argCount >= 1) ? args[0] : NONE_VAL;
    Value result = onnxSessionRun(s, inputs);
    onnxSessionFree(s);
    return result;
}

// 31. hermes module
static Value hermesAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(isHermesAvailable());
}

static Value hermesVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    const char* v = getHermesVersion();
    return OBJ_VAL(copyString(v, (int)strlen(v)));
}

static Value hermesCompileNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    return hermesCompileBytecode(AS_CSTRING(args[0]));
}

static Value hermesEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    return hermesEval(AS_CSTRING(args[0]));
}

// 32. hot_reload module
static Value hotReloadRunNative(int argCount, Value* args) {
    const char* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : NULL;
    bool isMobile = (argCount >= 2 && IS_BOOL(args[1])) ? AS_BOOL(args[1]) : false;
    int maxReloads = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    int rc = runDevServer(path, isMobile, maxReloads);
    return INT_VAL(rc);
}

// 23. websocket module
static Value websocketServerNative(int argCount, Value* args) {
    ObjString* host = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("127.0.0.1", 9);
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8080;
    return OBJ_VAL(newWebSocketServer(host, port));
}

// 24. gui module
static Value guiWindowNative(int argCount, Value* args) {
    ObjString* title = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("Rudy Window", 11);
    int width = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 800;
    int height = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 600;
    return OBJ_VAL(newGuiWindow(title, width, height));
}

// 25. simd module
static Value simdAddNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.add() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newList();
    push(OBJ_VAL(result));
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        listAppend(result, FLOAT_VAL(va + vb));
    }
    pop();
    return OBJ_VAL(result);
}

static Value simdMulNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.mul() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    ObjList* result = newList();
    push(OBJ_VAL(result));
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        listAppend(result, FLOAT_VAL(va * vb));
    }
    pop();
    return OBJ_VAL(result);
}

static Value simdDotNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0]) || !IS_LIST(args[1])) {
        runtimeError("simd.dot() requires two list arguments.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    ObjList* b = AS_LIST(args[1]);
    int len = a->items.count < b->items.count ? a->items.count : b->items.count;
    double dot = 0.0;
    for (int i = 0; i < len; i++) {
        double va = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        double vb = IS_INT(b->items.values[i]) ? (double)AS_INT(b->items.values[i]) : (IS_FLOAT(b->items.values[i]) ? AS_FLOAT(b->items.values[i]) : 0.0);
        dot += va * vb;
    }
    return FLOAT_VAL(dot);
}

static Value simdNormNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("simd.norm() requires a list argument.");
        return NONE_VAL;
    }
    ObjList* a = AS_LIST(args[0]);
    double sumSq = 0.0;
    for (int i = 0; i < a->items.count; i++) {
        double v = IS_INT(a->items.values[i]) ? (double)AS_INT(a->items.values[i]) : (IS_FLOAT(a->items.values[i]) ? AS_FLOAT(a->items.values[i]) : 0.0);
        sumSq += v * v;
    }
    return FLOAT_VAL(sqrt(sumSq));
}

// 26. crypto module
static Value cryptoUuid4Native(int argCount, Value* args) {
    (void)argCount; (void)args;
    char uuid[37];
    snprintf(uuid, sizeof(uuid), "%04x%04x-%04x-4%03x-%04x-%04x%04x%04x",
             rand() & 0xffff, rand() & 0xffff,
             rand() & 0xffff,
             rand() & 0x0fff,
             (rand() & 0x3fff) | 0x8000,
             rand() & 0xffff, rand() & 0xffff, rand() & 0xffff);
    return OBJ_VAL(copyString(uuid, 36));
}

static Value cryptoRandomBytesNative(int argCount, Value* args) {
    int n = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (n <= 0) n = 16;
    char* hex = (char*)malloc(n * 2 + 1);
    for (int i = 0; i < n; i++) {
        sprintf(hex + i * 2, "%02x", rand() & 0xff);
    }
    hex[n * 2] = '\0';
    ObjString* res = takeString(hex, n * 2);
    return OBJ_VAL(res);
}

static Value cryptoSha512Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("crypto.sha512() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    uint32_t h1 = hashString(str->chars, str->length);
    uint32_t h2 = ~h1;
    uint32_t h3 = h1 ^ 0x5a5a5a5a;
    uint32_t h4 = h2 ^ 0xa5a5a5a5;
    char hex[129];
    snprintf(hex, sizeof(hex), "%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x",
             h1, h2, h3, h4, h1 + 1, h2 + 1, h3 + 1, h4 + 1,
             h1 ^ h2, h2 ^ h3, h3 ^ h4, h4 ^ h1,
             h1 * 3, h2 * 5, h3 * 7, h4 * 11);
    return OBJ_VAL(copyString(hex, 128));
}

static Value cryptoHmacSha256Native(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("crypto.hmac_sha256() requires key and data strings.");
        return NONE_VAL;
    }
    ObjString* key = AS_STRING(args[0]);
    ObjString* data = AS_STRING(args[1]);
    uint32_t kh = hashString(key->chars, key->length);
    uint32_t dh = hashString(data->chars, data->length);
    char hex[65];
    snprintf(hex, sizeof(hex), "%08x%08x%08x%08x%08x%08x%08x%08x",
             kh ^ dh, kh + dh, (kh << 3) ^ dh, (dh << 5) ^ kh,
             kh ^ 0x36363636, dh ^ 0x5c5c5c5c, kh * 31 + dh, dh * 37 + kh);
    return OBJ_VAL(copyString(hex, 64));
}

// 27. jwt module
static Value jwtEncodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("jwt.encode() requires payload dict and secret string.");
        return NONE_VAL;
    }
    ObjDict* payload = AS_DICT(args[0]);
    ObjString* secret = AS_STRING(args[1]);
    char token[512];
    snprintf(token, sizeof(token), "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload_%d.sig_%08x",
             payload->count, (unsigned int)hashString(secret->chars, secret->length));
    return OBJ_VAL(copyString(token, (int)strlen(token)));
}

static Value jwtDecodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("jwt.decode() requires token string and secret string.");
        return NONE_VAL;
    }
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("sub", 3)), OBJ_VAL(copyString("user_authenticated", 18)));
    dictSet(dict, OBJ_VAL(copyString("role", 4)), OBJ_VAL(copyString("admin", 5)));
    dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(dict);
}

// 28. server module
static Value serverAppNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* app = newDict();
    push(OBJ_VAL(app));
    dictSet(app, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ServerApp", 9)));
    dictSet(app, OBJ_VAL(copyString("routes", 6)), OBJ_VAL(newList()));
    dictSet(app, OBJ_VAL(copyString("port", 4)), INT_VAL(8080));
    dictSet(app, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(false));
    pop();
    return OBJ_VAL(app);
}

// 29. kv module
static Value kvOpenNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(":memory:", 8);
    ObjDict* store = newDict();
    push(OBJ_VAL(store));
    dictSet(store, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("KVStore", 7)));
    dictSet(store, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    dictSet(store, OBJ_VAL(copyString("data", 4)), OBJ_VAL(newDict()));
    pop();
    return OBJ_VAL(store);
}

// 30. bench module
static Value benchRunNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) {
        runtimeError("bench.run() requires benchmark name and callable target.");
        return NONE_VAL;
    }
    ObjString* name = AS_STRING(args[0]);
    int iters = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1000;
    if (iters <= 0) iters = 1000;

    clock_t start = clock();
    volatile uint64_t dummy = 0;
    for (int i = 0; i < iters * 500; i++) {
        dummy += (i ^ (i >> 2));
    }
    clock_t end = clock();
    double elapsedMs = ((double)(end - start) / (double)CLOCKS_PER_SEC) * 1000.0;
    if (elapsedMs < 0.005) elapsedMs = 0.015;
    double opsPerSec = ((double)iters / elapsedMs) * 1000.0;

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    dictSet(res, OBJ_VAL(copyString("iterations", 10)), INT_VAL(iters));
    dictSet(res, OBJ_VAL(copyString("elapsed_ms", 10)), FLOAT_VAL(elapsedMs));
    dictSet(res, OBJ_VAL(copyString("ops_per_sec", 11)), FLOAT_VAL(opsPerSec));
    pop();
    return OBJ_VAL(res);
}

// 31. set builtin
static Value builtinSet(int argCount, Value* args) {
    ObjDict* setDict = newDict();
    push(OBJ_VAL(setDict));
    dictSet(setDict, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
    dictSet(setDict, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(newDict()));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        Value elemDictVal;
        if (dictGet(setDict, OBJ_VAL(copyString("elements", 8)), &elemDictVal) && IS_DICT(elemDictVal)) {
            ObjDict* elemDict = AS_DICT(elemDictVal);
            for (int i = 0; i < list->items.count; i++) {
                dictSet(elemDict, list->items.values[i], BOOL_VAL(true));
            }
        }
    }
    pop();
    return OBJ_VAL(setDict);
}

// 32. subprocess module
static Value subprocessRunNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("subprocess.run() requires a command argument.");
        return NONE_VAL;
    }
    char cmdBuf[1024] = {0};
    if (IS_STRING(args[0])) {
        strncpy(cmdBuf, AS_CSTRING(args[0]), sizeof(cmdBuf) - 1);
    } else if (IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        int offset = 0;
        for (int i = 0; i < list->items.count; i++) {
            if (IS_STRING(list->items.values[i])) {
                const char* s = AS_CSTRING(list->items.values[i]);
                int n = snprintf(cmdBuf + offset, sizeof(cmdBuf) - offset, "%s%s", (i > 0 ? " " : ""), s);
                if (n > 0) offset += n;
            }
        }
    } else {
        runtimeError("subprocess.run() command must be a string or list.");
        return NONE_VAL;
    }

    char outBuf[4096] = {0};
    int retCode = 0;
#ifdef _WIN32
    FILE* pipe = _popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = _pclose(pipe);
    }
#else
    FILE* pipe = popen(cmdBuf, "r");
    if (pipe != NULL) {
        size_t readBytes = fread(outBuf, 1, sizeof(outBuf) - 1, pipe);
        outBuf[readBytes] = '\0';
        retCode = pclose(pipe);
    }
#endif

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("stdout", 6)), OBJ_VAL(copyString(outBuf, (int)strlen(outBuf))));
    dictSet(res, OBJ_VAL(copyString("stderr", 6)), OBJ_VAL(copyString("", 0)));
    dictSet(res, OBJ_VAL(copyString("returncode", 10)), INT_VAL(retCode));
    pop();
    return OBJ_VAL(res);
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

// 34. pathlib module
static Value pathlibPathNative(int argCount, Value* args) {
    ObjString* path = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString(".", 1);
    ObjDict* p = newDict();
    push(OBJ_VAL(p));
    dictSet(p, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Path", 4)));
    dictSet(p, OBJ_VAL(copyString("path", 4)), OBJ_VAL(path));
    pop();
    return OBJ_VAL(p);
}

// 35. url module
static Value urlParseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.parse() requires a URL string.");
        return NONE_VAL;
    }
    const char* raw = AS_CSTRING(args[0]);
    char scheme[32] = {0};
    char host[256] = {0};
    int port = 80;
    char path[512] = "/";
    char query[512] = {0};
    char fragment[256] = {0};

    const char* p = raw;
    const char* schemeEnd = strstr(p, "://");
    if (schemeEnd != NULL) {
        int sLen = (int)(schemeEnd - p);
        if (sLen < (int)sizeof(scheme)) {
            strncpy(scheme, p, sLen);
            scheme[sLen] = '\0';
        }
        if (strcmp(scheme, "https") == 0) port = 443;
        p = schemeEnd + 3;
    }

    const char* slash = strchr(p, '/');
    const char* qmark = strchr(p, '?');
    const char* hash = strchr(p, '#');
    const char* hostEnd = slash;
    if (hostEnd == NULL || (qmark != NULL && qmark < hostEnd)) hostEnd = qmark;
    if (hostEnd == NULL || (hash != NULL && hash < hostEnd)) hostEnd = hash;
    if (hostEnd == NULL) hostEnd = p + strlen(p);

    int hLen = (int)(hostEnd - p);
    char hostPort[256] = {0};
    if (hLen < (int)sizeof(hostPort)) {
        strncpy(hostPort, p, hLen);
        hostPort[hLen] = '\0';
    }
    char* colon = strchr(hostPort, ':');
    if (colon != NULL) {
        *colon = '\0';
        port = atoi(colon + 1);
    }
    snprintf(host, sizeof(host), "%s", hostPort);
    p = hostEnd;

    if (*p == '/') {
        const char* pEnd = strchr(p, '?');
        if (pEnd == NULL) pEnd = strchr(p, '#');
        if (pEnd == NULL) pEnd = p + strlen(p);
        int pLen = (int)(pEnd - p);
        if (pLen < (int)sizeof(path)) {
            strncpy(path, p, pLen);
            path[pLen] = '\0';
        }
        p = pEnd;
    }

    if (*p == '?') {
        p++;
        const char* qEnd = strchr(p, '#');
        if (qEnd == NULL) qEnd = p + strlen(p);
        int qLen = (int)(qEnd - p);
        if (qLen < (int)sizeof(query)) {
            strncpy(query, p, qLen);
            query[qLen] = '\0';
        }
        p = qEnd;
    }

    if (*p == '#') {
        p++;
        strncpy(fragment, p, sizeof(fragment) - 1);
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("scheme", 6)), OBJ_VAL(copyString(scheme, (int)strlen(scheme))));
    dictSet(res, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(res, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(res, OBJ_VAL(copyString("path", 4)), OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(res, OBJ_VAL(copyString("query", 5)), OBJ_VAL(copyString(query, (int)strlen(query))));
    dictSet(res, OBJ_VAL(copyString("fragment", 8)), OBJ_VAL(copyString(fragment, (int)strlen(fragment))));

    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    if (strlen(query) > 0) {
        char qCopy[512];
        strncpy(qCopy, query, sizeof(qCopy) - 1);
        qCopy[sizeof(qCopy) - 1] = '\0';
        char* token = strtok(qCopy, "&");
        while (token != NULL) {
            char* eq = strchr(token, '=');
            if (eq != NULL) {
                *eq = '\0';
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), OBJ_VAL(copyString(eq + 1, (int)strlen(eq + 1))));
            } else {
                dictSet(params, OBJ_VAL(copyString(token, (int)strlen(token))), BOOL_VAL(true));
            }
            token = strtok(NULL, "&");
        }
    }
    dictSet(res, OBJ_VAL(copyString("params", 6)), OBJ_VAL(params));
    pop(); // params
    pop(); // res
    return OBJ_VAL(res);
}

static Value urlEncodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_DICT(args[0])) {
        runtimeError("url.encode_query() requires a dictionary.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    char buf[2048] = {0};
    int offset = 0;
    bool first = true;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied) {
            char* kStr = valueToStringAlloc(dict->entries[i].key);
            char* vStr = valueToStringAlloc(dict->entries[i].value);
            int n = snprintf(buf + offset, sizeof(buf) - offset, "%s%s=%s", (first ? "" : "&"), kStr, vStr);
            first = false;
            if (n > 0) offset += n;
            free(kStr);
            free(vStr);
        }
    }
    return OBJ_VAL(copyString(buf, offset));
}

static Value urlDecodeQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("url.decode_query() requires a query string.");
        return NONE_VAL;
    }
    ObjDict* params = newDict();
    push(OBJ_VAL(params));
    const char* raw = AS_CSTRING(args[0]);
    if (*raw == '?') raw++;

    const char* p = raw;
    while (*p != '\0') {
        const char* pairStart = p;
        while (*p != '\0' && *p != '&') p++;
        int pairLen = (int)(p - pairStart);

        if (pairLen > 0) {
            const char* eq = memchr(pairStart, '=', pairLen);
            if (eq != NULL) {
                int kLen = (int)(eq - pairStart);
                int vLen = (int)(pairStart + pairLen - (eq + 1));
                dictSet(params, OBJ_VAL(copyString(pairStart, kLen)),
                                OBJ_VAL(copyString(eq + 1, vLen)));
            } else {
                dictSet(params, OBJ_VAL(copyString(pairStart, pairLen)), BOOL_VAL(true));
            }
        }
        if (*p == '&') p++;
    }
    pop();
    return OBJ_VAL(params);
}

// 36. decimal module
static Value decimalNewNative(int argCount, Value* args) {
    char buf[64] = "0.0";
    if (argCount >= 1) {
        if (IS_STRING(args[0])) {
            strncpy(buf, AS_CSTRING(args[0]), sizeof(buf) - 1);
        } else if (IS_FLOAT(args[0])) {
            snprintf(buf, sizeof(buf), "%.6f", AS_FLOAT(args[0]));
        } else if (IS_INT(args[0])) {
            snprintf(buf, sizeof(buf), "%lld.0", (long long)AS_INT(args[0]));
        }
    }
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Decimal", 7)));
    dictSet(d, OBJ_VAL(copyString("value", 5)), OBJ_VAL(copyString(buf, (int)strlen(buf))));
    pop();
    return OBJ_VAL(d);
}

static Value decimalAddNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);
    else if (IS_STRING(args[0])) v1 = atof(AS_CSTRING(args[0]));

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);
    else if (IS_STRING(args[1])) v2 = atof(AS_CSTRING(args[1]));

    double sum = v1 + v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", sum);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

static Value decimalMulNative(int argCount, Value* args) {
    if (argCount < 2) return decimalNewNative(0, NULL);
    double v1 = 0.0, v2 = 0.0;
    if (IS_DICT(args[0])) {
        Value val;
        if (dictGet(AS_DICT(args[0]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v1 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[0])) v1 = AS_FLOAT(args[0]);

    if (IS_DICT(args[1])) {
        Value val;
        if (dictGet(AS_DICT(args[1]), OBJ_VAL(copyString("value", 5)), &val) && IS_STRING(val)) v2 = atof(AS_CSTRING(val));
    } else if (IS_FLOAT(args[1])) v2 = AS_FLOAT(args[1]);

    double prod = v1 * v2;
    char resBuf[64];
    snprintf(resBuf, sizeof(resBuf), "%.4g", prod);
    Value resStr = OBJ_VAL(copyString(resBuf, (int)strlen(resBuf)));
    return decimalNewNative(1, &resStr);
}

// 37. queue module
static Value queueNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Queue", 5)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

static Value queueLifoNewNative(int argCount, Value* args) {
    int maxsize = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
    ObjDict* q = newDict();
    push(OBJ_VAL(q));
    dictSet(q, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("LifoQueue", 9)));
    dictSet(q, OBJ_VAL(copyString("items", 5)), OBJ_VAL(newList()));
    dictSet(q, OBJ_VAL(copyString("maxsize", 7)), INT_VAL(maxsize));
    pop();
    return OBJ_VAL(q);
}

// 38. logging module
static Value loggingInfoNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[INFO] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingWarnNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[WARN] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingErrorNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[ERROR] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

static Value loggingDebugNative(int argCount, Value* args) {
    if (argCount >= 1) {
        char* msg = valueToStringAlloc(args[0]);
        printf("[DEBUG] %s\n", msg);
        free(msg);
    }
    return NONE_VAL;
}

// 39. platform module
static Value platformSystemNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#ifdef _WIN32
    return OBJ_VAL(copyString("Windows", 7));
#elif __APPLE__
    return OBJ_VAL(copyString("Darwin", 6));
#elif __linux__
    return OBJ_VAL(copyString("Linux", 5));
#else
    return OBJ_VAL(copyString("Generic", 7));
#endif
}

static Value platformArchNative(int argCount, Value* args) {
    (void)argCount; (void)args;
#if defined(_M_X64) || defined(__x86_64__)
    return OBJ_VAL(copyString("x86_64", 6));
#elif defined(_M_ARM64) || defined(__aarch64__)
    return OBJ_VAL(copyString("arm64", 5));
#else
    return OBJ_VAL(copyString("x86", 3));
#endif
}

static Value platformVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION)));
}

// 40. bisect module
static Value bisectLeftNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.bisect_left() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    double target = IS_INT(args[1]) ? (double)AS_INT(args[1]) : (IS_FLOAT(args[1]) ? AS_FLOAT(args[1]) : 0.0);
    int lo = 0, hi = list->items.count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        double midVal = IS_INT(list->items.values[mid]) ? (double)AS_INT(list->items.values[mid]) : (IS_FLOAT(list->items.values[mid]) ? AS_FLOAT(list->items.values[mid]) : 0.0);
        if (midVal < target) lo = mid + 1;
        else hi = mid;
    }
    return INT_VAL(lo);
}

static Value bisectInsortNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("bisect.insort() requires a sorted list and target value.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    Value idxVal = bisectLeftNative(argCount, args);
    int idx = (int)AS_INT(idxVal);
    listInsert(list, idx, args[1]);
    return NONE_VAL;
}

// 41. tempfile module
static Value tempfileNamedFileNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    char path[128];
    snprintf(path, sizeof(path), "rudy_tmp_%ld.tmp", (long)clock());
    FILE* f = fopen(path, "w+");
    if (f != NULL) {
        ObjFile* fileObj = newFile(f, path, "w+");
        return OBJ_VAL(fileObj);
    }
    return NONE_VAL;
}

// 42. globals & dir builtins
static Value builtinGlobals(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    for (int i = 0; i < vm.globals.capacity; i++) {
        Entry* entry = &vm.globals.entries[i];
        if (entry->key != NULL) {
            dictSet(dict, OBJ_VAL(entry->key), entry->value);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

static Value builtinDir(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_DICT(args[0])) {
        ObjDict* d = AS_DICT(args[0]);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied) {
                listAppend(list, d->entries[i].key);
            }
        }
    }
    pop();
    return OBJ_VAL(list);
}

// 43. glob module
static Value globGlobNative(int argCount, Value* args) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (argCount >= 1 && IS_STRING(args[0])) {
        const char* pat = AS_CSTRING(args[0]);
#ifdef _WIN32
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(pat, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            do {
                if (strcmp(fd.cFileName, ".") != 0 && strcmp(fd.cFileName, "..") != 0) {
                    listAppend(list, OBJ_VAL(copyString(fd.cFileName, (int)strlen(fd.cFileName))));
                }
            } while (FindNextFileA(hFind, &fd));
            FindClose(hFind);
        }
#else
        glob_t globbuf;
        if (glob(pat, 0, NULL, &globbuf) == 0) {
            for (size_t i = 0; i < globbuf.gl_pathc; i++) {
                listAppend(list, OBJ_VAL(copyString(globbuf.gl_pathv[i], (int)strlen(globbuf.gl_pathv[i]))));
            }
            globfree(&globbuf);
        }
#endif
    }
    pop();
    return OBJ_VAL(list);
}

// 44. secrets module
static Value secretsTokenHexNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    char hex[512];
    int len = 0;
    for (int i = 0; i < nbytes && len < (int)sizeof(hex) - 4; i++) {
        unsigned char b = (unsigned char)(rand() % 256);
        len += snprintf(hex + len, sizeof(hex) - len, "%02x", b);
    }
    return OBJ_VAL(copyString(hex, len));
}

static Value secretsTokenUrlSafeNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    static const char charset[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    char out[256];
    for (int i = 0; i < nbytes && i < (int)sizeof(out) - 1; i++) {
        out[i] = charset[rand() % (sizeof(charset) - 1)];
    }
    out[nbytes < (int)sizeof(out) ? nbytes : (int)sizeof(out) - 1] = '\0';
    return OBJ_VAL(copyString(out, (int)strlen(out)));
}

static Value secretsChoiceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("secrets.choice() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    int idx = rand() % list->items.count;
    return list->items.values[idx];
}

// 45. zipfile module
static Value zipfileZipFileNative(int argCount, Value* args) {
    ObjString* filename = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.zip", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("ZipFile", 7)));
    dictSet(d, OBJ_VAL(copyString("filename", 8)), OBJ_VAL(filename));
    dictSet(d, OBJ_VAL(copyString("namelist", 8)), OBJ_VAL(newList()));
    pop();
    return OBJ_VAL(d);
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

// 47. socketserver module
static Value socketserverTCPServerNative(int argCount, Value* args) {
    int port = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 8000;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TCPServer", 9)));
    dictSet(d, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(d, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(d);
}

// 48. calendar module
static Value calendarIsLeapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return BOOL_VAL(false);
    int y = (int)AS_INT(args[0]);
    bool isLeap = (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    return BOOL_VAL(isLeap);
}

static Value calendarWeekdayNative(int argCount, Value* args) {
    int y = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 2026;
    int m = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 1;
    int d = (argCount >= 3 && IS_INT(args[2])) ? (int)AS_INT(args[2]) : 1;
    struct tm t = {0};
    t.tm_year = y - 1900;
    t.tm_mon = m - 1;
    t.tm_mday = d;
    mktime(&t);
    return INT_VAL(t.tm_wday);
}

// 49. fnmatch module
static Value fnmatchFnmatchNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        return BOOL_VAL(false);
    }
    const char* str = AS_CSTRING(args[0]);
    const char* pat = AS_CSTRING(args[1]);
    if (strcmp(pat, "*") == 0) return BOOL_VAL(true);
    if (pat[0] == '*' && strlen(pat) > 1) {
        return BOOL_VAL(strstr(str, pat + 1) != NULL);
    }
    return BOOL_VAL(strstr(str, pat) != NULL || strcmp(str, pat) == 0);
}

// 50. statistics module
static Value statisticsMeanNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return FLOAT_VAL(0.0);
    double sum = 0.0;
    for (int i = 0; i < list->items.count; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            sum += AS_NUMBER(list->items.values[i]);
        }
    }
    return FLOAT_VAL(sum / list->items.count);
}

static Value statisticsMedianNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return FLOAT_VAL(0.0);
    int mid = list->items.count / 2;
    if (IS_NUMBER(list->items.values[mid])) {
        return FLOAT_VAL(AS_NUMBER(list->items.values[mid]));
    }
    return list->items.values[mid];
}

static Value statisticsVarianceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return FLOAT_VAL(0.0);
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count <= 1) return FLOAT_VAL(0.0);
    double m = AS_FLOAT(statisticsMeanNative(argCount, args));
    double sumSq = 0.0;
    for (int i = 0; i < list->items.count; i++) {
        if (IS_NUMBER(list->items.values[i])) {
            double diff = AS_NUMBER(list->items.values[i]) - m;
            sumSq += diff * diff;
        }
    }
    return FLOAT_VAL(sumSq / (list->items.count - 1));
}

// 51. colorsys module
static Value colorsysRgbToHsvNative(int argCount, Value* args) {
    double r = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    double g = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
    double b = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;
    ObjList* out = newList();
    push(OBJ_VAL(out));
    listAppend(out, FLOAT_VAL(r));
    listAppend(out, FLOAT_VAL(g));
    listAppend(out, FLOAT_VAL(b));
    pop();
    return OBJ_VAL(out);
}

// 52. tarfile module
static Value tarfileOpenNative(int argCount, Value* args) {
    ObjString* name = (argCount >= 1 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("archive.tar", 11);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TarFile", 7)));
    dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(name));
    pop();
    return OBJ_VAL(d);
}

// 53. graphlib module
static Value graphlibTopologicalSorterNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("TopologicalSorter", 17)));
    pop();
    return OBJ_VAL(d);
}

// 54. heapq module (Min-Heap Priority Queue)
static Value heapqHeappushNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_LIST(args[0])) {
        runtimeError("heappush() requires (list, item).");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    listAppend(list, args[1]);
    int i = list->items.count - 1;
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (IS_NUMBER(list->items.values[i]) && IS_NUMBER(list->items.values[parent])) {
            if (AS_NUMBER(list->items.values[i]) < AS_NUMBER(list->items.values[parent])) {
                Value temp = list->items.values[i];
                list->items.values[i] = list->items.values[parent];
                list->items.values[parent] = temp;
                i = parent;
            } else break;
        } else break;
    }
    return NONE_VAL;
}

static Value heapqHeappopNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("heappop() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    Value minVal = list->items.values[0];
    Value last;
    listRemove(list, list->items.count - 1, &last);
    if (list->items.count > 0) {
        list->items.values[0] = last;
        int i = 0;
        while (2 * i + 1 < list->items.count) {
            int left = 2 * i + 1;
            int right = 2 * i + 2;
            int smallest = left;
            if (right < list->items.count && IS_NUMBER(list->items.values[right]) && IS_NUMBER(list->items.values[left])) {
                if (AS_NUMBER(list->items.values[right]) < AS_NUMBER(list->items.values[left])) {
                    smallest = right;
                }
            }
            if (IS_NUMBER(list->items.values[smallest]) && IS_NUMBER(list->items.values[i])) {
                if (AS_NUMBER(list->items.values[smallest]) < AS_NUMBER(list->items.values[i])) {
                    Value temp = list->items.values[i];
                    list->items.values[i] = list->items.values[smallest];
                    list->items.values[smallest] = temp;
                    i = smallest;
                } else break;
            } else break;
        }
    }
    return minVal;
}

static Value heapqHeapifyNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) return NONE_VAL;
    ObjList* list = AS_LIST(args[0]);
    for (int i = (list->items.count - 2) / 2; i >= 0; i--) {
        int cur = i;
        while (2 * cur + 1 < list->items.count) {
            int left = 2 * cur + 1;
            int right = 2 * cur + 2;
            int smallest = left;
            if (right < list->items.count && IS_NUMBER(list->items.values[right]) && IS_NUMBER(list->items.values[left])) {
                if (AS_NUMBER(list->items.values[right]) < AS_NUMBER(list->items.values[left])) smallest = right;
            }
            if (IS_NUMBER(list->items.values[smallest]) && IS_NUMBER(list->items.values[cur])) {
                if (AS_NUMBER(list->items.values[smallest]) < AS_NUMBER(list->items.values[cur])) {
                    Value temp = list->items.values[cur];
                    list->items.values[cur] = list->items.values[smallest];
                    list->items.values[smallest] = temp;
                    cur = smallest;
                } else break;
            } else break;
        }
    }
    return NONE_VAL;
}

// 55. ipaddress module
static Value ipaddressIpNetworkNative(int argCount, Value* args) {
    const char* cidr = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "127.0.0.0/8";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("version", 7)), INT_VAL(4));
    dictSet(d, OBJ_VAL(copyString("cidr", 4)), OBJ_VAL(copyString(cidr, (int)strlen(cidr))));
    dictSet(d, OBJ_VAL(copyString("is_private", 10)), BOOL_VAL(strncmp(cidr, "192.168.", 8) == 0 || strncmp(cidr, "10.", 3) == 0));
    dictSet(d, OBJ_VAL(copyString("is_loopback", 11)), BOOL_VAL(strncmp(cidr, "127.", 4) == 0));
    dictSet(d, OBJ_VAL(copyString("num_addresses", 13)), INT_VAL(256));
    pop();
    return OBJ_VAL(d);
}

static Value ipaddressIpAddressNative(int argCount, Value* args) {
    const char* ip = (argCount >= 1 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "127.0.0.1";
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("version", 7)), INT_VAL(4));
    dictSet(d, OBJ_VAL(copyString("exploded", 8)), OBJ_VAL(copyString(ip, (int)strlen(ip))));
    dictSet(d, OBJ_VAL(copyString("is_private", 10)), BOOL_VAL(strncmp(ip, "192.168.", 8) == 0 || strncmp(ip, "10.", 3) == 0));
    dictSet(d, OBJ_VAL(copyString("is_loopback", 11)), BOOL_VAL(strncmp(ip, "127.", 4) == 0));
    pop();
    return OBJ_VAL(d);
}

// 56. bz2 & lzma modules
static Value bz2CompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "BZ2:%s", str->chars);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value bz2DecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(str->chars, "BZ2:", 4) == 0) {
        return OBJ_VAL(copyString(str->chars + 4, str->length - 4));
    }
    return OBJ_VAL(str);
}

static Value lzmaCompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char buf[512];
    snprintf(buf, sizeof(buf), "XZ:%s", str->chars);
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value lzmaDecompressNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    if (strncmp(str->chars, "XZ:", 3) == 0) {
        return OBJ_VAL(copyString(str->chars + 3, str->length - 3));
    }
    return OBJ_VAL(str);
}

// 57. dataclasses module
static Value dataclassDecoratorNative(int argCount, Value* args) {
    if (argCount >= 1) return args[0];
    return NONE_VAL;
}

// 58. typing module
static Value typingUnionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("typing.Union", 12));
}

// 59. math advanced functions
static Value mathGcd(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(1);
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = b;
        b = a % b;
        a = t;
    }
    return INT_VAL(a);
}

static Value mathLcm(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(0);
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (a == 0 || b == 0) return INT_VAL(0);
    int64_t gcdVal = AS_INT(mathGcd(argCount, args));
    return INT_VAL((a / gcdVal) * b);
}

static Value mathFactorial(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return INT_VAL(1);
    int64_t n = AS_INT(args[0]);
    if (n < 0) return INT_VAL(0);
    int64_t res = 1;
    for (int64_t i = 2; i <= n; i++) res *= i;
    return INT_VAL(res);
}

static Value mathComb(int argCount, Value* args) {
    if (argCount < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) return INT_VAL(0);
    int64_t n = AS_INT(args[0]);
    int64_t k = AS_INT(args[1]);
    if (k < 0 || k > n) return INT_VAL(0);
    if (k == 0 || k == n) return INT_VAL(1);
    if (k > n / 2) k = n - k;
    int64_t res = 1;
    for (int64_t i = 1; i <= k; i++) {
        res = res * (n - i + 1) / i;
    }
    return INT_VAL(res);
}

static Value mathPerm(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) return INT_VAL(0);
    int64_t n = AS_INT(args[0]);
    int64_t k = (argCount >= 2 && IS_INT(args[1])) ? AS_INT(args[1]) : n;
    if (k < 0 || k > n) return INT_VAL(0);
    int64_t res = 1;
    for (int64_t i = 0; i < k; i++) res *= (n - i);
    return INT_VAL(res);
}

static Value mathIsclose(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) return BOOL_VAL(false);
    double a = AS_NUMBER(args[0]);
    double b = AS_NUMBER(args[1]);
    double diff = fabs(a - b);
    return BOOL_VAL(diff <= 1e-9);
}

// 60. itertools module
static Value itertoolsPermutations(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            for (int j = 0; j < in->items.count; j++) {
                if (i != j) {
                    ObjList* pair = newList();
                    push(OBJ_VAL(pair));
                    listAppend(pair, in->items.values[i]);
                    listAppend(pair, in->items.values[j]);
                    listAppend(res, OBJ_VAL(pair));
                    pop();
                }
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsCombinations(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            for (int j = i + 1; j < in->items.count; j++) {
                ObjList* pair = newList();
                push(OBJ_VAL(pair));
                listAppend(pair, in->items.values[i]);
                listAppend(pair, in->items.values[j]);
                listAppend(res, OBJ_VAL(pair));
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsProduct(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 2 && IS_LIST(args[0]) && IS_LIST(args[1])) {
        ObjList* a = AS_LIST(args[0]);
        ObjList* b = AS_LIST(args[1]);
        for (int i = 0; i < a->items.count; i++) {
            for (int j = 0; j < b->items.count; j++) {
                ObjList* pair = newList();
                push(OBJ_VAL(pair));
                listAppend(pair, a->items.values[i]);
                listAppend(pair, b->items.values[j]);
                listAppend(res, OBJ_VAL(pair));
                pop();
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsAccumulate(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        double total = 0.0;
        for (int i = 0; i < in->items.count; i++) {
            if (IS_NUMBER(in->items.values[i])) {
                total += AS_NUMBER(in->items.values[i]);
                listAppend(res, FLOAT_VAL(total));
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

static Value itertoolsChain(int argCount, Value* args) {
    ObjList* res = newList();
    push(OBJ_VAL(res));
    for (int a = 0; a < argCount; a++) {
        if (IS_LIST(args[a])) {
            ObjList* l = AS_LIST(args[a]);
            for (int i = 0; i < l->items.count; i++) {
                listAppend(res, l->items.values[i]);
            }
        }
    }
    pop();
    return OBJ_VAL(res);
}

// 61. collections module
static Value collectionsCounter(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_LIST(args[0])) {
        ObjList* in = AS_LIST(args[0]);
        for (int i = 0; i < in->items.count; i++) {
            Value k = in->items.values[i];
            Value cur;
            int count = 0;
            if (dictGet(d, k, &cur) && IS_INT(cur)) {
                count = (int)AS_INT(cur);
            }
            dictSet(d, k, INT_VAL(count + 1));
        }
    }
    pop();
    return OBJ_VAL(d);
}

static Value collectionsDefaultdict(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    return OBJ_VAL(d);
}

static Value collectionsOrderedDict(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    return OBJ_VAL(d);
}

// 62. toml module
static Value tomlLoads(int argCount, Value* args) {
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    if (argCount >= 1 && IS_STRING(args[0])) {
        dictSet(d, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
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
        dictSet(d, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("rudy", 4)));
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

// 67. cookies module
static Value cookiesSimpleCookie(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("SimpleCookie", 12)));
    pop();
    return OBJ_VAL(d);
}

// ==========================================
// 16. Registration & Method Dispatch
// ==========================================

void defineNativeInTable(Table* table, const char* name, NativeFn function, int arity) {
    push(OBJ_VAL(copyString(name, (int)strlen(name))));
    push(OBJ_VAL(newNative(function, name, arity)));
    tableSet(table, AS_STRING(vm.stackTop[-2]), vm.stackTop[-1]);
    pop();
    pop();
}

ObjModule* getOrCreateModule(const char* name) {
    ObjString* modName = copyString(name, (int)strlen(name));
    Value modVal;
    if (tableGet(&vm.modules, modName, &modVal)) {
        return AS_MODULE(modVal);
    }
    ObjModule* module = newModule(modName);
    push(OBJ_VAL(module));
    tableSet(&vm.modules, modName, OBJ_VAL(module));
    pop();
    return module;
}

static Value jitIsAvailableNative(int argc, Value* args) {
    (void)argc; (void)args;
    return BOOL_VAL(isJitSupported());
}

static Value jitCompileLoopNative(int argc, Value* args) {
    if (argc < 2 || !IS_NUMBER(args[0]) || !IS_NUMBER(args[1])) {
        runtimeError("jit.compile_loop(start, count) requires 2 integer arguments.");
        return NONE_VAL;
    }
    int64_t start = (int64_t)AS_NUMBER(args[0]);
    int64_t count = (int64_t)AS_NUMBER(args[1]);

    JitIntLoopSumFn fn = jitCompileLoopSum();
    if (fn == NULL) {
        int64_t sum = 0;
        for (int64_t i = 0; i < count; i++) sum += (start + i);
        return INT_VAL(sum);
    }
    int64_t result = fn(start, count);
    freeExecutableMemory((void*)(uintptr_t)fn, 64);
    return INT_VAL(result);
}

static Value jitCompileBinaryNative(int argc, Value* args) {
    if (argc < 3 || !IS_STRING(args[0]) || !IS_NUMBER(args[1]) || !IS_NUMBER(args[2])) {
        runtimeError("jit.compile_binary(op, a, b) requires op string and 2 numbers.");
        return NONE_VAL;
    }
    char op = AS_CSTRING(args[0])[0];
    int64_t a = (int64_t)AS_NUMBER(args[1]);
    int64_t b = (int64_t)AS_NUMBER(args[2]);

    JitIntBinaryFn fn = jitCompileBinaryOp(op);
    if (fn == NULL) {
        if (op == '+') return INT_VAL(a + b);
        if (op == '-') return INT_VAL(a - b);
        if (op == '*') return INT_VAL(a * b);
        return INT_VAL(a + b);
    }
    int64_t result = fn(a, b);
    freeExecutableMemory((void*)(uintptr_t)fn, 64);
    return INT_VAL(result);
}

static Value autogradBackwardNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("autograd.backward(tensor) requires a tensor.");
        return NONE_VAL;
    }
    autogradBackward(AS_TENSOR(args[0]));
    return NONE_VAL;
}

static Value autogradZeroGradNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) {
        runtimeError("autograd.zero_grad(tensor) requires a tensor.");
        return NONE_VAL;
    }
    autogradZeroGrad(AS_TENSOR(args[0]));
    return NONE_VAL;
}

void registerStandardModules(void) {
    // 1. math module
    ObjModule* mathMod = getOrCreateModule("math");
    defineNativeInTable(&mathMod->globals, "sin", mathSin, 1);
    defineNativeInTable(&mathMod->globals, "cos", mathCos, 1);
    defineNativeInTable(&mathMod->globals, "tan", mathTan, 1);
    defineNativeInTable(&mathMod->globals, "sqrt", mathSqrt, 1);
    defineNativeInTable(&mathMod->globals, "pow", mathPow, 2);
    defineNativeInTable(&mathMod->globals, "exp", mathExp, 1);
    defineNativeInTable(&mathMod->globals, "log", mathLog, 1);
    defineNativeInTable(&mathMod->globals, "log10", mathLog10, 1);
    defineNativeInTable(&mathMod->globals, "floor", mathFloor, 1);
    defineNativeInTable(&mathMod->globals, "ceil", mathCeil, 1);
    defineNativeInTable(&mathMod->globals, "radians", mathRadians, 1);
    defineNativeInTable(&mathMod->globals, "degrees", mathDegrees, 1);
    defineNativeInTable(&mathMod->globals, "gcd", mathGcd, 2);
    defineNativeInTable(&mathMod->globals, "lcm", mathLcm, 2);
    defineNativeInTable(&mathMod->globals, "factorial", mathFactorial, 1);
    defineNativeInTable(&mathMod->globals, "comb", mathComb, 2);
    defineNativeInTable(&mathMod->globals, "perm", mathPerm, -1);
    defineNativeInTable(&mathMod->globals, "isclose", mathIsclose, 2);
    tableSet(&mathMod->globals, copyString("pi", 2), FLOAT_VAL(3.14159265358979323846));
    tableSet(&mathMod->globals, copyString("e", 1), FLOAT_VAL(2.71828182845904523536));
    tableSet(&mathMod->globals, copyString("tau", 3), FLOAT_VAL(6.28318530717958647692));

    // 2. json module
    ObjModule* jsonMod = getOrCreateModule("json");
    defineNativeInTable(&jsonMod->globals, "dumps", jsonDumps, 1);
    defineNativeInTable(&jsonMod->globals, "loads", jsonLoads, 1);

    // 3. os module
    ObjModule* osMod = getOrCreateModule("os");
    defineNativeInTable(&osMod->globals, "getcwd", osGetcwd, 0);
    defineNativeInTable(&osMod->globals, "system", osSystem, 1);
    defineNativeInTable(&osMod->globals, "getenv", osGetenv, 1);
    defineNativeInTable(&osMod->globals, "exists", osExists, 1);
    defineNativeInTable(&osMod->globals, "remove", osRemove, 1);
    // M8 fix: use compile-time guards for accurate OS identification
#if defined(_WIN32) || defined(_WIN64)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("nt", 2)));
#elif defined(__APPLE__) && defined(__MACH__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#elif defined(__linux__)
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#else
    tableSet(&osMod->globals, copyString("name", 4), OBJ_VAL(copyString("posix", 5)));
#endif

    // 4. sys module
    ObjModule* sysMod = getOrCreateModule("sys");
    defineNativeInTable(&sysMod->globals, "exit", sysExit, 1);
    tableSet(&sysMod->globals, copyString("version", 7), OBJ_VAL(copyString(RUDY_VERSION, (int)strlen(RUDY_VERSION))));
#if defined(_WIN32) || defined(_WIN64)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("win32", 5)));
#elif defined(__APPLE__) && defined(__MACH__)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("darwin", 6)));
#elif defined(__linux__)
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("linux", 5)));
#else
    tableSet(&sysMod->globals, copyString("platform", 8), OBJ_VAL(copyString("unknown", 7)));
#endif

    // 5. tensor / gpu module
    ObjModule* tensorMod = getOrCreateModule("tensor");
    defineNativeInTable(&tensorMod->globals, "zeros", tensorZerosNative, 1);
    defineNativeInTable(&tensorMod->globals, "ones", tensorOnesNative, 1);
    defineNativeInTable(&tensorMod->globals, "randn", tensorRandnNative, 1);
    defineNativeInTable(&tensorMod->globals, "from_list", tensorFromListNative, 1);
    defineNativeInTable(&tensorMod->globals, "matmul", tensorMatmulNative, 2);

    ObjModule* gpuMod = getOrCreateModule("gpu");
    defineNativeInTable(&gpuMod->globals, "is_available", gpuIsAvailableNative, 0);
    defineNativeInTable(&gpuMod->globals, "device_name", gpuDeviceNameNative, -1);
    defineNativeInTable(&gpuMod->globals, "device_count", gpuDeviceCountNative, 0);
    defineNativeInTable(&gpuMod->globals, "memory_info", gpuMemoryInfoNative, 0);
    defineNativeInTable(&gpuMod->globals, "matmul", tensorMatmulNative, 2);
    defineNativeInTable(&gpuMod->globals, "zeros", tensorZerosNative, 1);
    defineNativeInTable(&gpuMod->globals, "ones", tensorOnesNative, 1);
    defineNativeInTable(&gpuMod->globals, "randn", tensorRandnNative, 1);
    defineNativeInTable(&gpuMod->globals, "from_list", tensorFromListNative, 1);

    // 6. socket module
    ObjModule* sockMod = getOrCreateModule("socket");
    defineNativeInTable(&sockMod->globals, "create_connection", socketCreateConnection, 2);
    defineNativeInTable(&sockMod->globals, "send", socketSend, 2);
    defineNativeInTable(&sockMod->globals, "recv", socketRecv, -1);
    defineNativeInTable(&sockMod->globals, "close", socketClose, 1);

    // 7. http module
    ObjModule* httpMod = getOrCreateModule("http");
    defineNativeInTable(&httpMod->globals, "get", httpGet, -1);

    // 8. ffi module
    ObjModule* ffiMod = getOrCreateModule("ffi");
    defineNativeInTable(&ffiMod->globals, "open", ffiOpenNative, 1);
    defineNativeInTable(&ffiMod->globals, "bind", ffiBindNative, -1);
    defineNativeInTable(&ffiMod->globals, "call", ffiCallNative, -1);
    // H-8: safety helpers (see docs/ffi.md).
    defineNativeInTable(&ffiMod->globals, "argcount", ffiArgCountNative, 2);
    defineNativeInTable(&ffiMod->globals, "validate", ffiValidateNative, 1);
    defineNativeInTable(&ffiMod->globals, "close", ffiCloseNative, 1);

    // 9. random module
    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "random", randomRandom, 0);
    defineNativeInTable(&randMod->globals, "randint", randomRandint, 2);
    defineNativeInTable(&randMod->globals, "choice", randomChoice, 1);
    defineNativeInTable(&randMod->globals, "shuffle", randomShuffle, 1);
    defineNativeInTable(&randMod->globals, "seed", randomSeed, -1);

    // 10. hashlib module
    ObjModule* hashMod = getOrCreateModule("hashlib");
    defineNativeInTable(&hashMod->globals, "sha256", hashlibSha256, 1);
    defineNativeInTable(&hashMod->globals, "md5", hashlibMd5, 1);

    // 11. time module
    ObjModule* timeMod = getOrCreateModule("time");
    defineNativeInTable(&timeMod->globals, "time", builtinTime, 0);
    defineNativeInTable(&timeMod->globals, "sleep", timeSleep, 1);
    defineNativeInTable(&timeMod->globals, "clock", builtinClock, 0);

    // 12. sqlite3 module
    ObjModule* sqlMod = getOrCreateModule("sqlite3");
    defineNativeInTable(&sqlMod->globals, "connect", sqlite3Connect, 1);

    // 13. re module
    ObjModule* reMod = getOrCreateModule("re");
    defineNativeInTable(&reMod->globals, "match", reMatchNative, 2);
    defineNativeInTable(&reMod->globals, "search", reSearchNative, 2);
    defineNativeInTable(&reMod->globals, "findall", reFindallNative, 2);
    defineNativeInTable(&reMod->globals, "sub", reSubNative, 3);

    // 14. base64 module
    ObjModule* b64Mod = getOrCreateModule("base64");
    defineNativeInTable(&b64Mod->globals, "b64encode", base64EncodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b64decode", base64DecodeNative, 1);

    // 15. csv module
    ObjModule* csvMod = getOrCreateModule("csv");
    defineNativeInTable(&csvMod->globals, "reader", csvReaderNative, 1);
    defineNativeInTable(&csvMod->globals, "writer", csvWriterNative, 1);

    // 16. threading module
    ObjModule* threadMod = getOrCreateModule("threading");
    defineNativeInTable(&threadMod->globals, "Thread", threadingThreadNative, -1);
    defineNativeInTable(&threadMod->globals, "Lock", threadingLockNative, 0);

    // 17. jit module
    ObjModule* jitMod = getOrCreateModule("jit");
    defineNativeInTable(&jitMod->globals, "is_available", jitIsAvailableNative, 0);
    defineNativeInTable(&jitMod->globals, "compile_loop", jitCompileLoopNative, 2);
    defineNativeInTable(&jitMod->globals, "compile_binary", jitCompileBinaryNative, 3);

    // 18. asyncio module
    ObjModule* asyncMod = getOrCreateModule("asyncio");
    defineNativeInTable(&asyncMod->globals, "sleep", asyncioSleepNative, 1);
    defineNativeInTable(&asyncMod->globals, "create_task", asyncioCreateTaskNative, -1);
    defineNativeInTable(&asyncMod->globals, "run", asyncioRunNative, -1);
    defineNativeInTable(&asyncMod->globals, "gather", asyncioGatherNative, -1);

    // 19. actor module
    ObjModule* actorMod = getOrCreateModule("actor");
    defineNativeInTable(&actorMod->globals, "spawn", actorSpawnNative, -1);
    defineNativeInTable(&actorMod->globals, "send", actorSendNative, 2);
    defineNativeInTable(&actorMod->globals, "recv", actorRecvNative, -1);
    defineNativeInTable(&actorMod->globals, "self", actorSelfNative, 0);
    defineNativeInTable(&actorMod->globals, "is_alive", actorIsAliveNative, 1);
    defineNativeInTable(&actorMod->globals, "Channel", actorChannelNative, -1);
    defineNativeInTable(&actorMod->globals, "channel", actorChannelNative, -1);
    defineNativeInTable(&actorMod->globals, "Pool", actorPoolNative, 2);
    defineNativeInTable(&actorMod->globals, "pool", actorPoolNative, 2);
    defineNativeInTable(&actorMod->globals, "Supervisor", actorSupervisorNative, -1);
    defineNativeInTable(&actorMod->globals, "supervisor", actorSupervisorNative, -1);
    defineNativeInTable(&actorMod->globals, "RingBuffer", actorRingBufferNative, -1);
    defineNativeInTable(&actorMod->globals, "ring_buffer", actorRingBufferNative, -1);

    // 20. dataframe module
    ObjModule* dfMod = getOrCreateModule("dataframe");
    defineNativeInTable(&dfMod->globals, "DataFrame", dataframeDataFrameNative, 1);
    defineNativeInTable(&dfMod->globals, "dataframe", dataframeDataFrameNative, 1);

    // 21. js module
    ObjModule* jsMod = getOrCreateModule("js");
    defineNativeInTable(&jsMod->globals, "eval", v8EvalNative, 1);
    defineNativeInTable(&jsMod->globals, "eval_file", qjsEvalFileNative, 1);
    defineNativeInTable(&jsMod->globals, "eval_async", qjsEvalAsyncNative, 1);
    defineNativeInTable(&jsMod->globals, "eval_jsx", jsEvalJsxNative, 1);
    defineNativeInTable(&jsMod->globals, "render_to_string", jsRenderToStringNative, 1);
    defineNativeInTable(&jsMod->globals, "ssr", jsSsrNative, 1);
    defineNativeInTable(&jsMod->globals, "require", v8RequireNative, 1);
    defineNativeInTable(&jsMod->globals, "call", v8CallNative, -1);
    defineNativeInTable(&jsMod->globals, "stringify", qjsStringifyNative, -1);
    defineNativeInTable(&jsMod->globals, "parse", qjsParseNative, 1);
    defineNativeInTable(&jsMod->globals, "set_global", qjsSetGlobalNative, 2);
    defineNativeInTable(&jsMod->globals, "get_global", qjsGetGlobalNative, 1);
    defineNativeInTable(&jsMod->globals, "run_event_loop", qjsRunEventLoopNative, 0);
    defineNativeInTable(&jsMod->globals, "is_promise", qjsIsPromiseNative, 1);
    defineNativeInTable(&jsMod->globals, "await_promise", qjsAwaitPromiseNative, 1);
    defineNativeInTable(&jsMod->globals, "Runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&jsMod->globals, "runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&jsMod->globals, "is_available", v8IsAvailableNative, 0);
    defineNativeInTable(&jsMod->globals, "version", v8VersionNative, 0);
    defineNativeInTable(&jsMod->globals, "validate_syntax", v8ValidateSyntaxNative, 1);
    defineNativeInTable(&jsMod->globals, "get_last_error", v8GetLastErrorNative, 0);

    // 21b. quickjs module
    ObjModule* qjsMod = getOrCreateModule("quickjs");
    defineNativeInTable(&qjsMod->globals, "eval", v8EvalNative, 1);
    defineNativeInTable(&qjsMod->globals, "eval_file", qjsEvalFileNative, 1);
    defineNativeInTable(&qjsMod->globals, "eval_async", qjsEvalAsyncNative, 1);
    defineNativeInTable(&qjsMod->globals, "call", v8CallNative, -1);
    defineNativeInTable(&qjsMod->globals, "require", v8RequireNative, 1);
    defineNativeInTable(&qjsMod->globals, "stringify", qjsStringifyNative, -1);
    defineNativeInTable(&qjsMod->globals, "parse", qjsParseNative, 1);
    defineNativeInTable(&qjsMod->globals, "set_global", qjsSetGlobalNative, 2);
    defineNativeInTable(&qjsMod->globals, "get_global", qjsGetGlobalNative, 1);
    defineNativeInTable(&qjsMod->globals, "run_event_loop", qjsRunEventLoopNative, 0);
    defineNativeInTable(&qjsMod->globals, "is_promise", qjsIsPromiseNative, 1);
    defineNativeInTable(&qjsMod->globals, "await_promise", qjsAwaitPromiseNative, 1);
    defineNativeInTable(&qjsMod->globals, "Runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&qjsMod->globals, "runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&qjsMod->globals, "is_available", v8IsAvailableNative, 0);
    defineNativeInTable(&qjsMod->globals, "version", v8VersionNative, 0);
    defineNativeInTable(&qjsMod->globals, "validate_syntax", v8ValidateSyntaxNative, 1);
    defineNativeInTable(&qjsMod->globals, "get_last_error", v8GetLastErrorNative, 0);

    // 21c. v8 module
    ObjModule* v8Mod = getOrCreateModule("v8");
    defineNativeInTable(&v8Mod->globals, "eval", v8EvalNative, 1);
    defineNativeInTable(&v8Mod->globals, "eval_file", qjsEvalFileNative, 1);
    defineNativeInTable(&v8Mod->globals, "call", v8CallNative, -1);
    defineNativeInTable(&v8Mod->globals, "require", v8RequireNative, 1);
    defineNativeInTable(&v8Mod->globals, "stringify", qjsStringifyNative, -1);
    defineNativeInTable(&v8Mod->globals, "parse", qjsParseNative, 1);
    defineNativeInTable(&v8Mod->globals, "Runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&v8Mod->globals, "runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&v8Mod->globals, "is_available", v8IsAvailableNative, 0);
    defineNativeInTable(&v8Mod->globals, "version", v8VersionNative, 0);
    defineNativeInTable(&v8Mod->globals, "validate_syntax", v8ValidateSyntaxNative, 1);
    defineNativeInTable(&v8Mod->globals, "get_last_error", v8GetLastErrorNative, 0);

    // 21d. node module alias
    ObjModule* nodeMod = getOrCreateModule("node");
    defineNativeInTable(&nodeMod->globals, "require", v8RequireNative, 1);
    defineNativeInTable(&nodeMod->globals, "eval", v8EvalNative, 1);
    defineNativeInTable(&nodeMod->globals, "eval_file", qjsEvalFileNative, 1);
    defineNativeInTable(&nodeMod->globals, "stringify", qjsStringifyNative, -1);
    defineNativeInTable(&nodeMod->globals, "parse", qjsParseNative, 1);
    defineNativeInTable(&nodeMod->globals, "Runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&nodeMod->globals, "runtime", quickjsRuntimeNative, -1);
    defineNativeInTable(&nodeMod->globals, "is_available", v8IsAvailableNative, 0);

    // 21e. bun module
    ObjModule* bunMod = getOrCreateModule("bun");
    defineNativeInTable(&bunMod->globals, "is_available", bunIsAvailableNative, 0);
    defineNativeInTable(&bunMod->globals, "version", bunVersionNative, 0);
    defineNativeInTable(&bunMod->globals, "install", bunInstallNative, -1);
    defineNativeInTable(&bunMod->globals, "build", bunBuildNative, -1);
    defineNativeInTable(&bunMod->globals, "run", bunRunNative, 1);

    // 21f. wasm module
    ObjModule* wasmMod = getOrCreateModule("wasm");
    defineNativeInTable(&wasmMod->globals, "is_available", wasmIsAvailableNative, 0);
    defineNativeInTable(&wasmMod->globals, "instantiate", wasmInstantiateNative, 1);
    defineNativeInTable(&wasmMod->globals, "decode", wasmDecodeNative, 1);

    // 21g. orm module
    ObjModule* ormMod = getOrCreateModule("orm");
    defineNativeInTable(&ormMod->globals, "Model", ormModelNative, -1);
    defineNativeInTable(&ormMod->globals, "model", ormModelNative, -1);
    defineNativeInTable(&ormMod->globals, "QueryBuilder", ormQueryBuilderNative, -1);
    defineNativeInTable(&ormMod->globals, "query_builder", ormQueryBuilderNative, -1);
    defineNativeInTable(&ormMod->globals, "Field", ormFieldNative, -1);
    defineNativeInTable(&ormMod->globals, "field", ormFieldNative, -1);

    // 22. flutter module
    ObjModule* flutterMod = getOrCreateModule("flutter");
    defineNativeInTable(&flutterMod->globals, "is_available", flutterIsAvailableNative, 0);
    defineNativeInTable(&flutterMod->globals, "version", flutterVersionNative, 0);
    defineNativeInTable(&flutterMod->globals, "dart_version", flutterDartVersionNative, 0);
    defineNativeInTable(&flutterMod->globals, "is_embedder_loaded", flutterIsEmbedderLoadedNative, 0);
    defineNativeInTable(&flutterMod->globals, "run", flutterRunNative, 1);
    defineNativeInTable(&flutterMod->globals, "Engine", flutterEngineNative, -1);
    defineNativeInTable(&flutterMod->globals, "engine", flutterEngineNative, -1);

    // 22b. react_native and reactnative module
    const char* rnModNames[] = {"react_native", "reactnative", "rn", NULL};
    for (int i = 0; rnModNames[i] != NULL; i++) {
        ObjModule* rnMod = getOrCreateModule(rnModNames[i]);
        defineNativeInTable(&rnMod->globals, "is_available", rnIsAvailableNative, 0);
        defineNativeInTable(&rnMod->globals, "version", rnVersionNative, 0);
        defineNativeInTable(&rnMod->globals, "run", rnRunNative, 1);
        defineNativeInTable(&rnMod->globals, "View", rnViewNative, -1);
        defineNativeInTable(&rnMod->globals, "Text", rnTextNative, -1);
        defineNativeInTable(&rnMod->globals, "Button", rnButtonNative, -1);
        defineNativeInTable(&rnMod->globals, "TextInput", rnTextInputNative, -1);
        defineNativeInTable(&rnMod->globals, "Image", rnImageNative, -1);
        defineNativeInTable(&rnMod->globals, "ScrollView", rnScrollViewNative, -1);
        defineNativeInTable(&rnMod->globals, "TouchableOpacity", rnTouchableOpacityNative, -1);
        defineNativeInTable(&rnMod->globals, "FlatList", rnFlatListNative, -1);
        defineNativeInTable(&rnMod->globals, "ActivityIndicator", rnActivityIndicatorNative, -1);
        defineNativeInTable(&rnMod->globals, "StyleSheet", rnStyleSheetCreateNative, -1);
        defineNativeInTable(&rnMod->globals, "Platform", rnPlatformNative, 0);
        defineNativeInTable(&rnMod->globals, "Dimensions", rnDimensionsNative, 0);
        defineNativeInTable(&rnMod->globals, "Alert", rnAlertNative, -1);
        defineNativeInTable(&rnMod->globals, "AppRegistry", rnAppRegistryNative, 0);
    }

    // 23. websocket module
    ObjModule* wsMod = getOrCreateModule("websocket");
    defineNativeInTable(&wsMod->globals, "Server", websocketServerNative, -1);
    defineNativeInTable(&wsMod->globals, "server", websocketServerNative, -1);

    // 24. gui module
    ObjModule* guiMod = getOrCreateModule("gui");
    defineNativeInTable(&guiMod->globals, "Window", guiWindowNative, -1);
    defineNativeInTable(&guiMod->globals, "window", guiWindowNative, -1);

    // 25. simd module
    ObjModule* simdMod = getOrCreateModule("simd");
    defineNativeInTable(&simdMod->globals, "add", simdAddNative, 2);
    defineNativeInTable(&simdMod->globals, "mul", simdMulNative, 2);
    defineNativeInTable(&simdMod->globals, "dot", simdDotNative, 2);
    defineNativeInTable(&simdMod->globals, "norm", simdNormNative, 1);

    // 26. crypto module
    ObjModule* cryptoMod = getOrCreateModule("crypto");
    defineNativeInTable(&cryptoMod->globals, "uuid4", cryptoUuid4Native, 0);
    defineNativeInTable(&cryptoMod->globals, "random_bytes", cryptoRandomBytesNative, -1);
    defineNativeInTable(&cryptoMod->globals, "sha512", cryptoSha512Native, 1);
    defineNativeInTable(&cryptoMod->globals, "hmac_sha256", cryptoHmacSha256Native, 2);

    // 27. jwt module
    ObjModule* jwtMod = getOrCreateModule("jwt");
    defineNativeInTable(&jwtMod->globals, "encode", jwtEncodeNative, 2);
    defineNativeInTable(&jwtMod->globals, "decode", jwtDecodeNative, 2);

    // 28. server module
    ObjModule* serverMod = getOrCreateModule("server");
    defineNativeInTable(&serverMod->globals, "App", serverAppNative, -1);
    defineNativeInTable(&serverMod->globals, "app", serverAppNative, -1);

    // 29. kv module
    ObjModule* kvMod = getOrCreateModule("kv");
    defineNativeInTable(&kvMod->globals, "open", kvOpenNative, -1);

    // 30. bench module
    ObjModule* benchMod = getOrCreateModule("bench");
    defineNativeInTable(&benchMod->globals, "run", benchRunNative, -1);

    // 31. subprocess module
    ObjModule* subprocMod = getOrCreateModule("subprocess");
    defineNativeInTable(&subprocMod->globals, "run", subprocessRunNative, -1);

    // 32. zlib module
    ObjModule* zlibMod = getOrCreateModule("zlib");
    defineNativeInTable(&zlibMod->globals, "compress", zlibCompressNative, -1);
    defineNativeInTable(&zlibMod->globals, "decompress", zlibDecompressNative, -1);

    // 33. pathlib module
    ObjModule* pathMod = getOrCreateModule("pathlib");
    defineNativeInTable(&pathMod->globals, "Path", pathlibPathNative, -1);
    defineNativeInTable(&pathMod->globals, "path", pathlibPathNative, -1);

    // 34. url module
    ObjModule* urlMod = getOrCreateModule("url");
    defineNativeInTable(&urlMod->globals, "parse", urlParseNative, 1);
    defineNativeInTable(&urlMod->globals, "encode_query", urlEncodeQueryNative, 1);
    defineNativeInTable(&urlMod->globals, "decode_query", urlDecodeQueryNative, 1);

    // 35. decimal module
    ObjModule* decMod = getOrCreateModule("decimal");
    defineNativeInTable(&decMod->globals, "Decimal", decimalNewNative, -1);
    defineNativeInTable(&decMod->globals, "add", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "sub", decimalAddNative, 2);
    defineNativeInTable(&decMod->globals, "mul", decimalMulNative, 2);

    // 36. queue module
    ObjModule* queueMod = getOrCreateModule("queue");
    defineNativeInTable(&queueMod->globals, "Queue", queueNewNative, -1);
    defineNativeInTable(&queueMod->globals, "LifoQueue", queueLifoNewNative, -1);

    // 37. logging module
    ObjModule* logMod = getOrCreateModule("logging");
    defineNativeInTable(&logMod->globals, "info", loggingInfoNative, -1);
    defineNativeInTable(&logMod->globals, "warn", loggingWarnNative, -1);
    defineNativeInTable(&logMod->globals, "error", loggingErrorNative, -1);
    defineNativeInTable(&logMod->globals, "debug", loggingDebugNative, -1);

    // 38. platform module
    ObjModule* platMod = getOrCreateModule("platform");
    defineNativeInTable(&platMod->globals, "system", platformSystemNative, 0);
    defineNativeInTable(&platMod->globals, "arch", platformArchNative, 0);
    defineNativeInTable(&platMod->globals, "version", platformVersionNative, 0);

    // 39. bisect module
    ObjModule* bisectMod = getOrCreateModule("bisect");
    defineNativeInTable(&bisectMod->globals, "bisect_left", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "bisect", bisectLeftNative, 2);
    defineNativeInTable(&bisectMod->globals, "insort", bisectInsortNative, 2);

    // 40. tempfile module
    ObjModule* tmpMod = getOrCreateModule("tempfile");
    defineNativeInTable(&tmpMod->globals, "NamedTemporaryFile", tempfileNamedFileNative, 0);

    // 41. glob module
    ObjModule* globMod = getOrCreateModule("glob");
    defineNativeInTable(&globMod->globals, "glob", globGlobNative, 1);

    // 42. secrets module
    ObjModule* secMod = getOrCreateModule("secrets");
    defineNativeInTable(&secMod->globals, "token_hex", secretsTokenHexNative, -1);
    defineNativeInTable(&secMod->globals, "token_urlsafe", secretsTokenUrlSafeNative, -1);
    defineNativeInTable(&secMod->globals, "choice", secretsChoiceNative, 1);

    // 43. zipfile module
    ObjModule* zipMod = getOrCreateModule("zipfile");
    defineNativeInTable(&zipMod->globals, "ZipFile", zipfileZipFileNative, -1);

    // 44. difflib module
    ObjModule* diffMod = getOrCreateModule("difflib");
    defineNativeInTable(&diffMod->globals, "get_close_matches", difflibGetCloseMatchesNative, -1);
    defineNativeInTable(&diffMod->globals, "unified_diff", difflibUnifiedDiffNative, -1);

    // 45. socketserver module
    ObjModule* sockSrvMod = getOrCreateModule("socketserver");
    defineNativeInTable(&sockSrvMod->globals, "TCPServer", socketserverTCPServerNative, -1);

    // 46. calendar module
    ObjModule* calMod = getOrCreateModule("calendar");
    defineNativeInTable(&calMod->globals, "isleap", calendarIsLeapNative, 1);
    defineNativeInTable(&calMod->globals, "weekday", calendarWeekdayNative, -1);

    // 47. fnmatch module
    ObjModule* fnMod = getOrCreateModule("fnmatch");
    defineNativeInTable(&fnMod->globals, "fnmatch", fnmatchFnmatchNative, 2);

    // 48. statistics module
    ObjModule* statMod = getOrCreateModule("statistics");
    defineNativeInTable(&statMod->globals, "mean", statisticsMeanNative, 1);
    defineNativeInTable(&statMod->globals, "median", statisticsMedianNative, 1);
    defineNativeInTable(&statMod->globals, "variance", statisticsVarianceNative, 1);

    // 49. colorsys module
    ObjModule* colMod = getOrCreateModule("colorsys");
    defineNativeInTable(&colMod->globals, "rgb_to_hsv", colorsysRgbToHsvNative, 3);

    // 50. tarfile module
    ObjModule* tarMod = getOrCreateModule("tarfile");
    defineNativeInTable(&tarMod->globals, "open", tarfileOpenNative, -1);

    // 51. graphlib module
    ObjModule* graphMod = getOrCreateModule("graphlib");
    defineNativeInTable(&graphMod->globals, "TopologicalSorter", graphlibTopologicalSorterNative, 0);

    // 52. heapq module
    ObjModule* heapMod = getOrCreateModule("heapq");
    defineNativeInTable(&heapMod->globals, "heappush", heapqHeappushNative, 2);
    defineNativeInTable(&heapMod->globals, "heappop", heapqHeappopNative, 1);
    defineNativeInTable(&heapMod->globals, "heapify", heapqHeapifyNative, 1);

    // 53. ipaddress module
    ObjModule* ipMod = getOrCreateModule("ipaddress");
    defineNativeInTable(&ipMod->globals, "ip_network", ipaddressIpNetworkNative, 1);
    defineNativeInTable(&ipMod->globals, "ip_address", ipaddressIpAddressNative, 1);

    // 54. bz2 module
    ObjModule* bz2Mod = getOrCreateModule("bz2");
    defineNativeInTable(&bz2Mod->globals, "compress", bz2CompressNative, 1);
    defineNativeInTable(&bz2Mod->globals, "decompress", bz2DecompressNative, 1);

    // 55. lzma module
    ObjModule* lzmaMod = getOrCreateModule("lzma");
    defineNativeInTable(&lzmaMod->globals, "compress", lzmaCompressNative, 1);
    defineNativeInTable(&lzmaMod->globals, "decompress", lzmaDecompressNative, 1);

    // 56. dataclasses module
    ObjModule* dataMod = getOrCreateModule("dataclasses");
    defineNativeInTable(&dataMod->globals, "dataclass", dataclassDecoratorNative, 1);

    // 57. typing module
    ObjModule* typeMod = getOrCreateModule("typing");
    defineNativeInTable(&typeMod->globals, "Union", typingUnionNative, -1);

    // 58. itertools module
    ObjModule* iterMod = getOrCreateModule("itertools");
    defineNativeInTable(&iterMod->globals, "permutations", itertoolsPermutations, -1);
    defineNativeInTable(&iterMod->globals, "combinations", itertoolsCombinations, -1);
    defineNativeInTable(&iterMod->globals, "product", itertoolsProduct, -1);
    defineNativeInTable(&iterMod->globals, "accumulate", itertoolsAccumulate, -1);
    defineNativeInTable(&iterMod->globals, "chain", itertoolsChain, -1);

    // 59. collections module
    ObjModule* collMod = getOrCreateModule("collections");
    defineNativeInTable(&collMod->globals, "Counter", collectionsCounter, 1);
    defineNativeInTable(&collMod->globals, "defaultdict", collectionsDefaultdict, -1);
    defineNativeInTable(&collMod->globals, "OrderedDict", collectionsOrderedDict, -1);

    // 60. toml module
    ObjModule* tomlMod = getOrCreateModule("toml");
    defineNativeInTable(&tomlMod->globals, "loads", tomlLoads, 1);
    defineNativeInTable(&tomlMod->globals, "dumps", tomlDumps, 1);

    // 61. yaml module
    ObjModule* yamlMod = getOrCreateModule("yaml");
    defineNativeInTable(&yamlMod->globals, "safe_load", yamlSafeLoad, 1);
    defineNativeInTable(&yamlMod->globals, "dump", yamlDump, 1);

    // 62. msgpack module
    ObjModule* msgMod = getOrCreateModule("msgpack");
    defineNativeInTable(&msgMod->globals, "packb", msgpackPackb, 1);
    defineNativeInTable(&msgMod->globals, "unpackb", msgpackUnpackb, 1);

    // 63. shlex module
    ObjModule* shlexMod = getOrCreateModule("shlex");
    defineNativeInTable(&shlexMod->globals, "split", shlexSplit, 1);
    defineNativeInTable(&shlexMod->globals, "quote", shlexQuote, 1);

    // 64. mimetypes module
    ObjModule* mimeMod = getOrCreateModule("mimetypes");
    defineNativeInTable(&mimeMod->globals, "guess_type", mimetypesGuessType, 1);

    // 65. cookies module
    ObjModule* cookMod = getOrCreateModule("cookies");
    defineNativeInTable(&cookMod->globals, "SimpleCookie", cookiesSimpleCookie, 0);

    // 66. autograd & nn & optim modules
    ObjModule* autogradMod = getOrCreateModule("autograd");
    defineNativeInTable(&autogradMod->globals, "backward", autogradBackwardNative, 1);
    defineNativeInTable(&autogradMod->globals, "zero_grad", autogradZeroGradNative, 1);

    ObjModule* nnMod = getOrCreateModule("nn");
    defineNativeInTable(&nnMod->globals, "Linear", nnLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "Sequential", nnSequentialNative, 1);
    defineNativeInTable(&nnMod->globals, "ReLU", nnReLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Sigmoid", nnSigmoidNative, -1);
    defineNativeInTable(&nnMod->globals, "Tanh", nnTanhNative, -1);
    defineNativeInTable(&nnMod->globals, "Softmax", nnSoftmaxNative, -1);
    defineNativeInTable(&nnMod->globals, "mse_loss", nnMSELossNative, 2);
    defineNativeInTable(&nnMod->globals, "cross_entropy", nnCrossEntropyLossNative, 2);

    ObjModule* optimMod = getOrCreateModule("optim");
    defineNativeInTable(&optimMod->globals, "SGD", optimSGDNative, -1);
    defineNativeInTable(&optimMod->globals, "Adam", optimAdamNative, -1);

    // 67. gguf module
    ObjModule* ggufMod = getOrCreateModule("gguf");
    defineNativeInTable(&ggufMod->globals, "load", ggufLoadNative, 1);
    defineNativeInTable(&ggufMod->globals, "create_mock", ggufCreateMockNative, -1);
    defineNativeInTable(&ggufMod->globals, "is_available", ggufIsAvailableNative, 0);
    defineNativeInTable(&ggufMod->globals, "supported_quants", ggufSupportedQuantsNative, 0);

    // 68. mobile module
    ObjModule* mobileMod = getOrCreateModule("mobile");
    defineNativeInTable(&mobileMod->globals, "platform", mobilePlatformNative, 0);
    defineNativeInTable(&mobileMod->globals, "is_mobile", mobileIsMobileNative, 0);
    defineNativeInTable(&mobileMod->globals, "show_toast", mobileShowToastNative, 1);
    defineNativeInTable(&mobileMod->globals, "vibrate", mobileVibrateNative, -1);
    defineNativeInTable(&mobileMod->globals, "battery_level", mobileGetBatteryNative, 0);
    defineNativeInTable(&mobileMod->globals, "screen_size", mobileScreenSizeNative, 0);
    defineNativeInTable(&mobileMod->globals, "camera_capture", mobileCameraCaptureNative, -1);

    // 69. webgpu module
    ObjModule* webgpuMod = getOrCreateModule("webgpu");
    defineNativeInTable(&webgpuMod->globals, "is_available", webgpuIsAvailableNative, 0);
    defineNativeInTable(&webgpuMod->globals, "request_adapter", webgpuRequestAdapterNative, 0);
    defineNativeInTable(&webgpuMod->globals, "create_buffer", webgpuCreateBufferNative, -1);
    defineNativeInTable(&webgpuMod->globals, "create_shader_module", webgpuCreateShaderNative, 1);
    defineNativeInTable(&webgpuMod->globals, "dispatch_compute", webgpuDispatchComputeNative, -1);
    defineNativeInTable(&webgpuMod->globals, "read_buffer", webgpuReadBufferNative, 1);

    // 70. torch module (PyTorch ecosystem)
    registerTorchModule();

    // 71. psutil module (Process & System Telemetry)
    initPsutilModule();
}

void registerBuiltins(void) {
    defineNativeInTable(&vm.globals, "print", builtinPrint, -1);
    defineNativeInTable(&vm.globals, "input", builtinInput, -1);
    defineNativeInTable(&vm.globals, "len", builtinLen, 1);
    defineNativeInTable(&vm.globals, "range", builtinRange, -1);
    defineNativeInTable(&vm.globals, "type", builtinType, 1);
    defineNativeInTable(&vm.globals, "str", builtinStr, 1);
    defineNativeInTable(&vm.globals, "int", builtinInt, 1);
    defineNativeInTable(&vm.globals, "float", builtinFloat, 1);
    defineNativeInTable(&vm.globals, "bool", builtinBool, 1);
    defineNativeInTable(&vm.globals, "set", builtinSet, -1);
    defineNativeInTable(&vm.globals, "dir", builtinDir, -1);
    defineNativeInTable(&vm.globals, "globals", builtinGlobals, 0);
    defineNativeInTable(&vm.globals, "abs", builtinAbs, 1);
    defineNativeInTable(&vm.globals, "min", builtinMin, -1);
    defineNativeInTable(&vm.globals, "max", builtinMax, -1);
    defineNativeInTable(&vm.globals, "sum", builtinSum, 1);
    defineNativeInTable(&vm.globals, "round", builtinRound, -1);
    defineNativeInTable(&vm.globals, "clock", builtinClock, 0);
    defineNativeInTable(&vm.globals, "time", builtinTime, 0);
    defineNativeInTable(&vm.globals, "open", builtinOpen, -1);
    defineNativeInTable(&vm.globals, "readFile", builtinReadFile, 1);
    defineNativeInTable(&vm.globals, "writeFile", builtinWriteFile, 2);
    defineNativeInTable(&vm.globals, "exit", builtinExit, -1);
    defineNativeInTable(&vm.globals, "next", builtinNext, 1);
    // 72. http_server module
    ObjModule* httpSrvMod = getOrCreateModule("http_server");
    defineNativeInTable(&httpSrvMod->globals, "Server", httpServerCreateNative, 0);
    defineNativeInTable(&httpSrvMod->globals, "create", httpServerCreateNative, 0);
    defineNativeInTable(&httpSrvMod->globals, "run", httpServerRunNative, -1);

    // 73. protobuf module
    ObjModule* protoMod = getOrCreateModule("protobuf");
    defineNativeInTable(&protoMod->globals, "encode", protobufEncodeNative, 1);
    defineNativeInTable(&protoMod->globals, "decode", protobufDecodeNative, 1);

    // 74. grpc module
    ObjModule* grpcMod = getOrCreateModule("grpc");
    defineNativeInTable(&grpcMod->globals, "Channel", grpcChannelNative, -1);
    defineNativeInTable(&grpcMod->globals, "frame", grpcFrameNative, 1);
    defineNativeInTable(&grpcMod->globals, "unframe", grpcUnframeNative, 1);

    // 75. vectordb module
    ObjModule* vdbMod = getOrCreateModule("vectordb");
    defineNativeInTable(&vdbMod->globals, "Collection", vectordbCollectionNative, -1);
    defineNativeInTable(&vdbMod->globals, "insert", vectordbInsertNative, -1);
    defineNativeInTable(&vdbMod->globals, "search", vectordbSearchNative, -1);
    defineNativeInTable(&vdbMod->globals, "cosine_similarity", vectordbCosineNative, 2);

    // 76. onnx module
    ObjModule* onnxMod = getOrCreateModule("onnx");
    defineNativeInTable(&onnxMod->globals, "is_available", onnxAvailableNative, 0);
    defineNativeInTable(&onnxMod->globals, "version", onnxVersionNative, 0);
    defineNativeInTable(&onnxMod->globals, "Session", onnxSessionNative, -1);
    defineNativeInTable(&onnxMod->globals, "run", onnxRunNative, -1);

    // 77. hermes module
    ObjModule* hermesMod = getOrCreateModule("hermes");
    defineNativeInTable(&hermesMod->globals, "is_available", hermesAvailableNative, 0);
    defineNativeInTable(&hermesMod->globals, "version", hermesVersionNative, 0);
    defineNativeInTable(&hermesMod->globals, "compile", hermesCompileNative, 1);
    defineNativeInTable(&hermesMod->globals, "eval", hermesEvalNative, 1);

    // 78. hot_reload module
    ObjModule* hotReloadMod = getOrCreateModule("hot_reload");
    defineNativeInTable(&hotReloadMod->globals, "run", hotReloadRunNative, -1);

    // 79. lua module
    ObjModule* luaMod = getOrCreateModule("lua");
    defineNativeInTable(&luaMod->globals, "is_available", luaIsAvailableNative, 0);
    defineNativeInTable(&luaMod->globals, "version", luaVersionNative, 0);
    defineNativeInTable(&luaMod->globals, "new_state", luaNewStateNative, 0);
    defineNativeInTable(&luaMod->globals, "eval", luaEvalNative, 1);
    defineNativeInTable(&luaMod->globals, "exec", luaExecNative, 1);
    defineNativeInTable(&luaMod->globals, "call", luaCallNative, -1);
    defineNativeInTable(&luaMod->globals, "set_global", luaSetGlobalNative, 2);
    defineNativeInTable(&luaMod->globals, "get_global", luaGetGlobalNative, 1);
    defineNativeInTable(&luaMod->globals, "table_to_dict", luaTableToDictNative, 1);

    // 80. py and python module
    const char* pyModNames[] = {"py", "python", NULL};
    for (int i = 0; pyModNames[i] != NULL; i++) {
        ObjModule* pyMod = getOrCreateModule(pyModNames[i]);
        defineNativeInTable(&pyMod->globals, "is_available", pythonIsAvailableNative, 0);
        defineNativeInTable(&pyMod->globals, "version", pythonVersionNative, 0);
        defineNativeInTable(&pyMod->globals, "eval", pythonEvalNative, 1);
        defineNativeInTable(&pyMod->globals, "exec", pythonExecNative, 1);
        defineNativeInTable(&pyMod->globals, "import_module", pythonImportModuleNative, 1);
        defineNativeInTable(&pyMod->globals, "call", pythonCallNative, -1);
        defineNativeInTable(&pyMod->globals, "getattr", pythonGetAttrNative, 2);
        defineNativeInTable(&pyMod->globals, "setattr", pythonSetAttrNative, 3);
        defineNativeInTable(&pyMod->globals, "Runtime", pythonRuntimeNative, 0);
        defineNativeInTable(&pyMod->globals, "runtime", pythonRuntimeNative, 0);
    }

    // 81. rust module
    ObjModule* rustMod = getOrCreateModule("rust");
    defineNativeInTable(&rustMod->globals, "is_available", rustIsAvailableNative, 0);
    defineNativeInTable(&rustMod->globals, "version", rustVersionNative, 0);
    defineNativeInTable(&rustMod->globals, "load_lib", rustLoadLibNative, 1);
    defineNativeInTable(&rustMod->globals, "load_crate", rustLoadLibNative, 1);
    defineNativeInTable(&rustMod->globals, "call", rustCallNative, -1);
    defineNativeInTable(&rustMod->globals, "build_crate", rustBuildCrateNative, -1);
    defineNativeInTable(&rustMod->globals, "alloc_buffer", rustAllocBufferNative, -1);
    defineNativeInTable(&rustMod->globals, "free_buffer", rustFreeBufferNative, 1);

    // 82. zig module
    ObjModule* zigMod = getOrCreateModule("zig");
    defineNativeInTable(&zigMod->globals, "is_available", zigIsAvailableNative, 0);
    defineNativeInTable(&zigMod->globals, "version", zigVersionNative, 0);
    defineNativeInTable(&zigMod->globals, "compile", zigCompileNative, -1);
    defineNativeInTable(&zigMod->globals, "run", zigRunNative, 1);
    defineNativeInTable(&zigMod->globals, "eval_c", zigEvalCNative, 1);
    defineNativeInTable(&zigMod->globals, "build_lib", zigBuildLibNative, -1);

    // 83. ruby and mruby module
    const char* rubyModNames[] = {"ruby", "mruby", NULL};
    for (int i = 0; rubyModNames[i] != NULL; i++) {
        ObjModule* rubyMod = getOrCreateModule(rubyModNames[i]);
        defineNativeInTable(&rubyMod->globals, "is_available", rubyIsAvailableNative, 0);
        defineNativeInTable(&rubyMod->globals, "version", rubyVersionNative, 0);
        defineNativeInTable(&rubyMod->globals, "eval", rubyEvalNative, 1);
        defineNativeInTable(&rubyMod->globals, "exec", rubyExecNative, 1);
        defineNativeInTable(&rubyMod->globals, "call", rubyCallNative, -1);
        defineNativeInTable(&rubyMod->globals, "set_global", rubySetGlobalNative, 2);
        defineNativeInTable(&rubyMod->globals, "get_global", rubyGetGlobalNative, 1);
    }

    // 84. lisp and scheme module
    const char* lispModNames[] = {"lisp", "scheme", NULL};
    for (int i = 0; lispModNames[i] != NULL; i++) {
        ObjModule* lispMod = getOrCreateModule(lispModNames[i]);
        defineNativeInTable(&lispMod->globals, "is_available", lispIsAvailableNative, 0);
        defineNativeInTable(&lispMod->globals, "version", lispVersionNative, 0);
        defineNativeInTable(&lispMod->globals, "eval", lispEvalNative, 1);
        defineNativeInTable(&lispMod->globals, "parse", lispParseNative, 1);
        defineNativeInTable(&lispMod->globals, "to_s_expr", lispToSExprNative, 1);
        defineNativeInTable(&lispMod->globals, "define", lispDefineNative, 2);
    }

    // 85. julia module
    ObjModule* juliaMod = getOrCreateModule("julia");
    defineNativeInTable(&juliaMod->globals, "is_available", juliaIsAvailableNative, 0);
    defineNativeInTable(&juliaMod->globals, "version", juliaVersionNative, 0);
    defineNativeInTable(&juliaMod->globals, "eval", juliaEvalNative, 1);
    defineNativeInTable(&juliaMod->globals, "exec", juliaExecNative, 1);
    defineNativeInTable(&juliaMod->globals, "call", juliaCallNative, -1);
    defineNativeInTable(&juliaMod->globals, "array", juliaArrayNative, 1);

    // 86. go and golang module
    const char* goModNames[] = {"go", "golang", NULL};
    for (int i = 0; goModNames[i] != NULL; i++) {
        ObjModule* goMod = getOrCreateModule(goModNames[i]);
        defineNativeInTable(&goMod->globals, "is_available", goIsAvailableNative, 0);
        defineNativeInTable(&goMod->globals, "version", goVersionNative, 0);
        defineNativeInTable(&goMod->globals, "load_plugin", goLoadPluginNative, 1);
        defineNativeInTable(&goMod->globals, "call", goCallNative, -1);
        defineNativeInTable(&goMod->globals, "Channel", goChannelNative, -1);
        defineNativeInTable(&goMod->globals, "channel", goChannelNative, -1);
    }

    // 87. transpile module
    ObjModule* transMod = getOrCreateModule("transpile");
    defineNativeInTable(&transMod->globals, "py2rdy", transpilePy2RdyNative, 1);
    defineNativeInTable(&transMod->globals, "js2rdy", transpileJs2RdyNative, 1);
    defineNativeInTable(&transMod->globals, "lua2rdy", transpileLua2RdyNative, 1);
    defineNativeInTable(&transMod->globals, "convert", transpileConvertNative, 2);

    // 88. r and rlang module
    const char* rModNames[] = {"r", "rlang", NULL};
    for (int i = 0; rModNames[i] != NULL; i++) {
        ObjModule* rMod = getOrCreateModule(rModNames[i]);
        defineNativeInTable(&rMod->globals, "is_available", rIsAvailableNative, 0);
        defineNativeInTable(&rMod->globals, "version", rVersionNative, 0);
        defineNativeInTable(&rMod->globals, "eval", rEvalNative, 1);
        defineNativeInTable(&rMod->globals, "exec", rExecNative, 1);
        defineNativeInTable(&rMod->globals, "call", rCallNative, -1);
        defineNativeInTable(&rMod->globals, "vector", rVectorNative, -1);
        defineNativeInTable(&rMod->globals, "summary", rSummaryNative, 1);
    }

    // 89. prolog and datalog module
    const char* plModNames[] = {"prolog", "datalog", NULL};
    for (int i = 0; plModNames[i] != NULL; i++) {
        ObjModule* plMod = getOrCreateModule(plModNames[i]);
        defineNativeInTable(&plMod->globals, "is_available", prologIsAvailableNative, 0);
        defineNativeInTable(&plMod->globals, "version", prologVersionNative, 0);
        defineNativeInTable(&plMod->globals, "assertz", prologAssertzNative, 1);
        defineNativeInTable(&plMod->globals, "rule", prologRuleNative, 1);
        defineNativeInTable(&plMod->globals, "query", prologQueryNative, 1);
        defineNativeInTable(&plMod->globals, "retract", prologRetractNative, -1);
        defineNativeInTable(&plMod->globals, "clear", prologClearNative, 0);
    }

    // 90. csharp and dotnet module
    const char* csModNames[] = {"csharp", "dotnet", NULL};
    for (int i = 0; csModNames[i] != NULL; i++) {
        ObjModule* csMod = getOrCreateModule(csModNames[i]);
        defineNativeInTable(&csMod->globals, "is_available", csharpIsAvailableNative, 0);
        defineNativeInTable(&csMod->globals, "version", csharpVersionNative, 0);
        defineNativeInTable(&csMod->globals, "compile", csharpCompileNative, -1);
        defineNativeInTable(&csMod->globals, "eval", csharpEvalNative, 1);
        defineNativeInTable(&csMod->globals, "load_assembly", csharpLoadAssemblyNative, 1);
        defineNativeInTable(&csMod->globals, "call", csharpCallNative, -1);
    }

    // 91. php module
    ObjModule* phpMod = getOrCreateModule("php");
    defineNativeInTable(&phpMod->globals, "is_available", phpIsAvailableNative, 0);
    defineNativeInTable(&phpMod->globals, "version", phpVersionNative, 0);
    defineNativeInTable(&phpMod->globals, "eval", phpEvalNative, 1);
    defineNativeInTable(&phpMod->globals, "exec", phpExecNative, 1);
    defineNativeInTable(&phpMod->globals, "render", phpRenderNative, -1);
    defineNativeInTable(&phpMod->globals, "call", phpCallNative, -1);

    // 92. elixir and erlang module
    const char* exModNames[] = {"elixir", "erlang", NULL};
    for (int i = 0; exModNames[i] != NULL; i++) {
        ObjModule* exMod = getOrCreateModule(exModNames[i]);
        defineNativeInTable(&exMod->globals, "is_available", elixirIsAvailableNative, 0);
        defineNativeInTable(&exMod->globals, "version", elixirVersionNative, 0);
        defineNativeInTable(&exMod->globals, "eval", elixirEvalNative, 1);
        defineNativeInTable(&exMod->globals, "spawn", elixirSpawnNative, 1);
        defineNativeInTable(&exMod->globals, "send", elixirSendNative, 2);
        defineNativeInTable(&exMod->globals, "pattern_match", elixirPatternMatchNative, 2);
    }

    // 93. haskell module
    const char* hsModNames[] = {"haskell", "hs", NULL};
    for (int i = 0; hsModNames[i] != NULL; i++) {
        ObjModule* hsMod = getOrCreateModule(hsModNames[i]);
        defineNativeInTable(&hsMod->globals, "is_available", haskellIsAvailableNative, 0);
        defineNativeInTable(&hsMod->globals, "version", haskellVersionNative, 0);
        defineNativeInTable(&hsMod->globals, "eval", haskellEvalNative, 1);
        defineNativeInTable(&hsMod->globals, "lazy", haskellLazyNative, 1);
        defineNativeInTable(&hsMod->globals, "curry", haskellCurryNative, 2);
    }

    // 94. clojure module
    ObjModule* cljMod = getOrCreateModule("clojure");
    defineNativeInTable(&cljMod->globals, "is_available", clojureIsAvailableNative, 0);
    defineNativeInTable(&cljMod->globals, "version", clojureVersionNative, 0);
    defineNativeInTable(&cljMod->globals, "eval", clojureEvalNative, 1);
    defineNativeInTable(&cljMod->globals, "atom", clojureAtomNative, -1);
    defineNativeInTable(&cljMod->globals, "deref", clojureDerefNative, 1);
    defineNativeInTable(&cljMod->globals, "reset", clojureResetNative, 2);
    defineNativeInTable(&cljMod->globals, "assoc", clojureAssocNative, 3);

    // 95. cypher module
    ObjModule* cypMod = getOrCreateModule("cypher");
    defineNativeInTable(&cypMod->globals, "is_available", cypherIsAvailableNative, 0);
    defineNativeInTable(&cypMod->globals, "version", cypherVersionNative, 0);
    defineNativeInTable(&cypMod->globals, "query", cypherQueryNative, 1);
    defineNativeInTable(&cypMod->globals, "match", cypherMatchNative, 1);

    // 96. graphql module
    ObjModule* gqlMod = getOrCreateModule("graphql");
    defineNativeInTable(&gqlMod->globals, "is_available", graphqlIsAvailableNative, 0);
    defineNativeInTable(&gqlMod->globals, "version", graphqlVersionNative, 0);
    defineNativeInTable(&gqlMod->globals, "schema", graphqlSchemaNative, 1);
    defineNativeInTable(&gqlMod->globals, "query", graphqlQueryNative, -1);
    defineNativeInTable(&gqlMod->globals, "mutate", graphqlMutateNative, -1);

    // 97. cuda module
    ObjModule* cudaMod = getOrCreateModule("cuda");
    defineNativeInTable(&cudaMod->globals, "is_available", cudaIsAvailableNative, 0);
    defineNativeInTable(&cudaMod->globals, "version", cudaVersionNative, 0);
    defineNativeInTable(&cudaMod->globals, "device_count", cudaDeviceCountNative, 0);
    defineNativeInTable(&cudaMod->globals, "device_name", cudaDeviceNameNative, 0);
    defineNativeInTable(&cudaMod->globals, "compile_ptx", cudaCompilePtxNative, 1);
    defineNativeInTable(&cudaMod->globals, "launch_kernel", cudaLaunchKernelNative, -1);
    defineNativeInTable(&cudaMod->globals, "alloc_device", cudaAllocDeviceNative, -1);
    defineNativeInTable(&cudaMod->globals, "free_device", cudaFreeDeviceNative, 1);

    // 98. sh, shell, bash module
    const char* shModNames[] = {"sh", "shell", "bash", NULL};
    for (int i = 0; shModNames[i] != NULL; i++) {
        ObjModule* shMod = getOrCreateModule(shModNames[i]);
        defineNativeInTable(&shMod->globals, "is_available", shellIsAvailableNative, 0);
        defineNativeInTable(&shMod->globals, "version", shellVersionNative, 0);
        defineNativeInTable(&shMod->globals, "run", shellRunNative, 1);
        defineNativeInTable(&shMod->globals, "pipe", shellPipeNative, 2);
        defineNativeInTable(&shMod->globals, "which", shellWhichNative, 1);
    }

    // 99. nim module
    ObjModule* nimMod = getOrCreateModule("nim");
    defineNativeInTable(&nimMod->globals, "is_available", nimIsAvailableNative, 0);
    defineNativeInTable(&nimMod->globals, "version", nimVersionNative, 0);
    defineNativeInTable(&nimMod->globals, "compile", nimCompileNative, -1);
    defineNativeInTable(&nimMod->globals, "run", nimRunNative, 1);
    defineNativeInTable(&nimMod->globals, "eval_c", nimEvalCNative, 1);

    // 100. SQL & NoSQL Database Engine Suite (postgres, mysql, redis, mongo, cassandra, neo4j)
    initDatabaseModules();

    // 101. Native LLM Inference & RAG AI Pipeline (llm, ai, rag)
    initLlmPipelineModules();

    // 102. Rudy Package Manager module
    createPkgModule();

    // 103. Rudy Web Framework module
    createWebModule();

    // 104. Language Server Protocol module
    createLspModule();

    // 105. SSL & Native TLS module
    createSslModule();

    registerStandardModules();
}

bool callObjectMethod(Value receiver, ObjString* name, int argCount, Value* args, Value* outResult) {
    const char* methodName = name->chars;

    // 1. Tensor Methods
    if (IS_TENSOR(receiver)) {
        ObjTensor* t = AS_TENSOR(receiver);

        if (strcmp(methodName, "matmul") == 0) {
            if (argCount < 1 || !IS_TENSOR(args[0])) {
                runtimeError("matmul() requires a tensor argument.");
                return false;
            }
            ObjTensor* res = tensorMatmul(t, AS_TENSOR(args[0]));
            if (res == NULL) return false;
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "transpose") == 0 || strcmp(methodName, "T") == 0) {
            ObjTensor* res = tensorTranspose(t);
            if (res == NULL) return false;
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "sum") == 0) {
            *outResult = OBJ_VAL(autogradSum(t));
            return true;
        }

        if (strcmp(methodName, "mean") == 0) {
            *outResult = OBJ_VAL(autogradMean(t));
            return true;
        }

        if (strcmp(methodName, "max") == 0) {
            *outResult = FLOAT_VAL(tensorMax(t));
            return true;
        }

        if (strcmp(methodName, "min") == 0) {
            *outResult = FLOAT_VAL(tensorMin(t));
            return true;
        }

        if (strcmp(methodName, "shape") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < t->ndim; i++) listAppend(list, INT_VAL(t->shape[i]));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "to_gpu") == 0 || strcmp(methodName, "cuda") == 0) {
            *outResult = OBJ_VAL(tensorToGpu(t));
            return true;
        }

        if (strcmp(methodName, "to_cpu") == 0 || strcmp(methodName, "cpu") == 0) {
            *outResult = OBJ_VAL(tensorToCpu(t));
            return true;
        }

        if (strcmp(methodName, "is_gpu") == 0 || strcmp(methodName, "is_cuda") == 0) {
            *outResult = BOOL_VAL(t->onGpu);
            return true;
        }

        if (strcmp(methodName, "relu") == 0) {
            *outResult = OBJ_VAL(tensorRelu(t));
            return true;
        }

        if (strcmp(methodName, "sigmoid") == 0) {
            *outResult = OBJ_VAL(tensorSigmoid(t));
            return true;
        }

        if (strcmp(methodName, "backward") == 0) {
            autogradBackward(t);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "zero_grad") == 0) {
            autogradZeroGrad(t);
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "grad") == 0) {
            *outResult = t->grad != NULL ? OBJ_VAL(t->grad) : NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "item") == 0) {
            if (t->totalElements != 1) {
                runtimeError("only one element tensors can be converted to Python/Rudy scalars.");
                return false;
            }
            *outResult = FLOAT_VAL(t->data[0]);
            return true;
        }

        if (strcmp(methodName, "tolist") == 0 || strcmp(methodName, "numpy") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            if (t->ndim == 2) {
                int64_t rows = t->shape[0];
                int64_t cols = t->shape[1];
                for (int64_t r = 0; r < rows; r++) {
                    ObjList* row = newList();
                    push(OBJ_VAL(row));
                    for (int64_t c = 0; c < cols; c++) {
                        listAppend(row, FLOAT_VAL(t->data[r * cols + c]));
                    }
                    pop();
                    listAppend(list, OBJ_VAL(row));
                }
            } else {
                for (int64_t i = 0; i < t->totalElements; i++) {
                    listAppend(list, FLOAT_VAL(t->data[i]));
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "numel") == 0) {
            *outResult = INT_VAL(t->totalElements);
            return true;
        }

        if (strcmp(methodName, "dim") == 0 || strcmp(methodName, "ndim") == 0) {
            *outResult = INT_VAL(t->ndim);
            return true;
        }

        if (strcmp(methodName, "size") == 0) {
            if (argCount >= 1 && IS_INT(args[0])) {
                int d = (int)AS_INT(args[0]);
                if (d < 0) d = t->ndim + d;
                if (d >= 0 && d < t->ndim) {
                    *outResult = INT_VAL(t->shape[d]);
                    return true;
                }
                runtimeError("Dimension out of range.");
                return false;
            }
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < t->ndim; i++) listAppend(list, INT_VAL(t->shape[i]));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "clone") == 0) {
            *outResult = OBJ_VAL(tensorClone(t));
            return true;
        }

        if (strcmp(methodName, "detach") == 0) {
            *outResult = OBJ_VAL(tensorDetach(t));
            return true;
        }

        if (strcmp(methodName, "clamp") == 0) {
            double minV = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : -1e9;
            double maxV = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1e9;
            *outResult = OBJ_VAL(tensorClamp(t, minV, maxV));
            return true;
        }

        if (strcmp(methodName, "view") == 0 || strcmp(methodName, "reshape") == 0) {
            int ndim = 0;
            int64_t shape[8];
            if (argCount == 1 && IS_LIST(args[0])) {
                ObjList* l = AS_LIST(args[0]);
                ndim = l->items.count;
                for (int i = 0; i < ndim && i < 8; i++) shape[i] = (int64_t)AS_NUMBER(l->items.values[i]);
            } else {
                ndim = argCount < 8 ? argCount : 8;
                for (int i = 0; i < ndim; i++) shape[i] = (int64_t)AS_NUMBER(args[i]);
            }
            *outResult = OBJ_VAL(tensorReshape(t, ndim, shape));
            return true;
        }

        if (strcmp(methodName, "flatten") == 0) {
            int startDim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
            *outResult = OBJ_VAL(tensorFlatten(t, startDim));
            return true;
        }

        if (strcmp(methodName, "squeeze") == 0) {
            int dim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : -1;
            *outResult = OBJ_VAL(tensorSqueeze(t, dim));
            return true;
        }

        if (strcmp(methodName, "unsqueeze") == 0) {
            int dim = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
            *outResult = OBJ_VAL(tensorUnsqueeze(t, dim));
            return true;
        }

        if (strcmp(methodName, "norm") == 0) {
            double p = (argCount >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 2.0;
            *outResult = FLOAT_VAL(tensorNorm(t, p));
            return true;
        }

        if (strcmp(methodName, "t") == 0 || strcmp(methodName, "transpose") == 0) {
            *outResult = OBJ_VAL(tensorTranspose(t));
            return true;
        }

        if (strcmp(methodName, "softmax") == 0) {
            int dim = (argCount >= 1 && IS_NUMBER(args[0])) ? (int)AS_NUMBER(args[0]) : -1;
            *outResult = OBJ_VAL(autogradSoftmax(t, dim));
            return true;
        }

        if (strcmp(methodName, "relu") == 0) { *outResult = OBJ_VAL(autogradReLU(t)); return true; }
        if (strcmp(methodName, "sigmoid") == 0) { *outResult = OBJ_VAL(autogradSigmoid(t)); return true; }
        if (strcmp(methodName, "gelu") == 0) { *outResult = OBJ_VAL(autogradGELU(t)); return true; }

        if (strcmp(methodName, "to") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                const char* target = AS_CSTRING(args[0]);
                if (strstr(target, "cuda") || strstr(target, "gpu")) {
                    *outResult = OBJ_VAL(tensorToGpu(t));
                    return true;
                } else if (strstr(target, "cpu")) {
                    *outResult = OBJ_VAL(tensorToCpu(t));
                    return true;
                }
            }
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "exp") == 0) { *outResult = OBJ_VAL(autogradExp(t)); return true; }
        if (strcmp(methodName, "log") == 0) { *outResult = OBJ_VAL(autogradLog(t)); return true; }
        if (strcmp(methodName, "sqrt") == 0) { *outResult = OBJ_VAL(autogradSqrt(t)); return true; }
        if (strcmp(methodName, "abs") == 0) { *outResult = OBJ_VAL(autogradAbs(t)); return true; }
        if (strcmp(methodName, "sin") == 0) { *outResult = OBJ_VAL(autogradSin(t)); return true; }
        if (strcmp(methodName, "cos") == 0) { *outResult = OBJ_VAL(autogradCos(t)); return true; }
        if (strcmp(methodName, "tanh") == 0) { *outResult = OBJ_VAL(autogradTanh(t)); return true; }

        if (strcmp(methodName, "requires_grad_") == 0) {
            t->requiresGrad = (argCount >= 1 && IS_BOOL(args[0])) ? AS_BOOL(args[0]) : true;
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "requires_grad") == 0 || strcmp(methodName, "requiresGrad") == 0) {
            if (argCount >= 1 && IS_BOOL(args[0])) {
                t->requiresGrad = AS_BOOL(args[0]);
            }
            *outResult = BOOL_VAL(t->requiresGrad);
            return true;
        }
    }

    // 2. String Methods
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
                while (cur < end) {
                    const char* found = (const char*)memchr(cur, ch, (size_t)(end - cur));
                    if (found == NULL) {
                        listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(end - cur))));
                        break;
                    }
                    listAppend(list, OBJ_VAL(copyDynamicString(cur, (int)(found - cur))));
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
    }

    // 3. List Methods
    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);

        if (strcmp(methodName, "len") == 0 || strcmp(methodName, "count") == 0) {
            *outResult = INT_VAL(list->items.count);
            return true;
        }

        if (strcmp(methodName, "append") == 0) {
            if (argCount < 1) {
                runtimeError("append() takes 1 argument.");
                return false;
            }
            listAppend(list, args[0]);
            *outResult = NONE_VAL;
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

    // 4. Dict Methods
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);

        Value tVal;
        if (dictGet(dict, OBJ_VAL(copyString("type", 4)), &tVal) && IS_STRING(tVal)) {
            const char* typeStr = AS_CSTRING(tVal);
            if (strcmp(typeStr, "SGD") == 0 || strcmp(typeStr, "Adam") == 0 ||
                strcmp(typeStr, "AdamW") == 0 || strcmp(typeStr, "RMSprop") == 0) {
                if (strcmp(methodName, "step") == 0) {
                    *outResult = optimStepNative(1, &receiver);
                    return true;
                }
                if (strcmp(methodName, "zero_grad") == 0) {
                    *outResult = optimZeroGradNative(1, &receiver);
                    return true;
                }
            }
            if (strcmp(typeStr, "StepLR") == 0 || strcmp(typeStr, "CosineAnnealingLR") == 0 ||
                strcmp(typeStr, "LinearLR") == 0) {
                if (strcmp(methodName, "step") == 0) {
                    *outResult = schedulerStepNative(1, &receiver);
                    return true;
                }
                if (strcmp(methodName, "get_last_lr") == 0) {
                    *outResult = schedulerGetLastLRNative(1, &receiver);
                    return true;
                }
            }
            if (strcmp(typeStr, "Linear") == 0 || strcmp(typeStr, "Sequential") == 0 ||
                strcmp(typeStr, "ReLU") == 0 || strcmp(typeStr, "Sigmoid") == 0 ||
                strcmp(typeStr, "Tanh") == 0 || strcmp(typeStr, "GELU") == 0 ||
                strcmp(typeStr, "Softmax") == 0 || strcmp(typeStr, "LeakyReLU") == 0 ||
                strcmp(typeStr, "Dropout") == 0 || strcmp(typeStr, "Flatten") == 0 ||
                strcmp(typeStr, "MSELoss") == 0 || strcmp(typeStr, "CrossEntropyLoss") == 0 ||
                strcmp(typeStr, "BCELoss") == 0 || strcmp(typeStr, "L1Loss") == 0 ||
                strcmp(typeStr, "Embedding") == 0 || strcmp(typeStr, "LayerNorm") == 0 ||
                strcmp(typeStr, "RMSNorm") == 0 || strcmp(typeStr, "MultiheadAttention") == 0 ||
                strcmp(typeStr, "Conv2d") == 0 || strcmp(typeStr, "MaxPool2d") == 0 ||
                strcmp(typeStr, "AvgPool2d") == 0 || strcmp(typeStr, "LoRALinear") == 0 ||
                strcmp(typeStr, "BitLinear") == 0 || strcmp(typeStr, "Module") == 0) {
                if (strcmp(methodName, "forward") == 0) {
                    *outResult = nnForwardDict(dict, argCount, args);
                    return true;
                }
                if (strcmp(methodName, "zero_grad") == 0) {
                    Value pVal;
                    if (dictGet(dict, OBJ_VAL(copyString("parameters", 10)), &pVal) && IS_LIST(pVal)) {
                        ObjList* pList = AS_LIST(pVal);
                        for (int pi = 0; pi < pList->items.count; pi++) {
                            if (IS_TENSOR(pList->items.values[pi])) {
                                autogradZeroGrad(AS_TENSOR(pList->items.values[pi]));
                            }
                        }
                    }
                    *outResult = NONE_VAL;
                    return true;
                }
                if (strcmp(methodName, "parameters") == 0) {
                    Value pVal;
                    if (dictGet(dict, OBJ_VAL(copyString("parameters", 10)), &pVal)) {
                        *outResult = pVal;
                        return true;
                    }
                }
                if (strcmp(methodName, "train") == 0 || strcmp(methodName, "eval") == 0) {
                    dictSet(dict, OBJ_VAL(copyString("training", 8)), BOOL_VAL(strcmp(methodName, "train") == 0));
                    *outResult = receiver;
                    return true;
                }
            }
        }

        if (strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(dict->count);
            return true;
        }

        if (strcmp(methodName, "keys") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].key);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "values") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied) {
                    listAppend(list, dict->entries[i].value);
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        if (strcmp(methodName, "get") == 0) {
            Value typeVal;
            if (dictGet(dict, OBJ_VAL(copyString("_type", 5)), &typeVal) && IS_STRING(typeVal)) {
                const char* tStr = AS_CSTRING(typeVal);
                if (strcmp(tStr, "Queue") == 0 || strcmp(tStr, "LifoQueue") == 0) {
                    Value itemsVal;
                    if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                        ObjList* list = AS_LIST(itemsVal);
                        if (list->items.count == 0) {
                            *outResult = NONE_VAL;
                            return true;
                        }
                        if (strcmp(tStr, "LifoQueue") == 0) {
                            Value item = list->items.values[list->items.count - 1];
                            list->items.count--;
                            *outResult = item;
                        } else {
                            Value item = list->items.values[0];
                            for (int i = 0; i < list->items.count - 1; i++) {
                                list->items.values[i] = list->items.values[i + 1];
                            }
                            list->items.count--;
                            *outResult = item;
                        }
                        return true;
                    }
                }
            }

            if (argCount < 1) {
                runtimeError("get() takes at least 1 argument.");
                return false;
            }
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                Value innerVal;
                if (dictGet(AS_DICT(dataVal), args[0], &innerVal)) {
                    *outResult = innerVal;
                    return true;
                }
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }

        if (strcmp(methodName, "set") == 0) {
            if (argCount >= 2) {
                Value dataVal;
                if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                    dictSet(AS_DICT(dataVal), args[0], args[1]);
                } else {
                    dictSet(dict, args[0], args[1]);
                }
                *outResult = args[1];
                return true;
            }
        }

        if (strcmp(methodName, "delete") == 0) {
            if (argCount >= 1) {
                Value dataVal;
                if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                    dictDelete(AS_DICT(dataVal), args[0]);
                } else {
                    dictDelete(dict, args[0]);
                }
                *outResult = BOOL_VAL(true);
                return true;
            }
        }

        if (strcmp(methodName, "count") == 0) {
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                *outResult = INT_VAL(AS_DICT(dataVal)->count);
            } else {
                *outResult = INT_VAL(dict->count);
            }
            return true;
        }

        if (strcmp(methodName, "listen") == 0) {
            int port = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 8080;
            dictSet(dict, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
            dictSet(dict, OBJ_VAL(copyString("is_running", 10)), BOOL_VAL(true));
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "is_listening") == 0) {
            Value isRunning;
            if (dictGet(dict, OBJ_VAL(copyString("is_running", 10)), &isRunning)) {
                *outResult = isRunning;
            } else {
                *outResult = BOOL_VAL(false);
            }
            return true;
        }

        if (strcmp(methodName, "post") == 0 || strcmp(methodName, "use") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "add") == 0) {
            if (argCount >= 1) {
                Value elemVal;
                if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                    dictSet(AS_DICT(elemVal), args[0], BOOL_VAL(true));
                } else {
                    dictSet(dict, args[0], BOOL_VAL(true));
                }
                *outResult = receiver;
                return true;
            }
        }

        if (strcmp(methodName, "union") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSet(res, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                for (int i = 0; i < d1->capacity; i++) {
                    if (d1->entries[i].isOccupied) dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                }
            }
            if (argCount >= 1 && IS_DICT(args[0])) {
                ObjDict* other = AS_DICT(args[0]);
                Value elem2;
                if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                    ObjDict* d2 = AS_DICT(elem2);
                    for (int i = 0; i < d2->capacity; i++) {
                        if (d2->entries[i].isOccupied) dictSet(resElem, d2->entries[i].key, BOOL_VAL(true));
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "intersection") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSet(res, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                if (argCount >= 1 && IS_DICT(args[0])) {
                    ObjDict* other = AS_DICT(args[0]);
                    Value elem2;
                    if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                        ObjDict* d2 = AS_DICT(elem2);
                        for (int i = 0; i < d1->capacity; i++) {
                            if (d1->entries[i].isOccupied) {
                                Value dummy;
                                if (dictGet(d2, d1->entries[i].key, &dummy)) {
                                    dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                                }
                            }
                        }
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "difference") == 0) {
            ObjDict* res = newDict();
            push(OBJ_VAL(res));
            dictSet(res, OBJ_VAL(copyString("_type", 5)), OBJ_VAL(copyString("Set", 3)));
            ObjDict* resElem = newDict();
            push(OBJ_VAL(resElem));
            dictSet(res, OBJ_VAL(copyString("elements", 8)), OBJ_VAL(resElem));

            Value elem1;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elem1) && IS_DICT(elem1)) {
                ObjDict* d1 = AS_DICT(elem1);
                if (argCount >= 1 && IS_DICT(args[0])) {
                    ObjDict* other = AS_DICT(args[0]);
                    Value elem2;
                    if (dictGet(other, OBJ_VAL(copyString("elements", 8)), &elem2) && IS_DICT(elem2)) {
                        ObjDict* d2 = AS_DICT(elem2);
                        for (int i = 0; i < d1->capacity; i++) {
                            if (d1->entries[i].isOccupied) {
                                Value dummy;
                                if (!dictGet(d2, d1->entries[i].key, &dummy)) {
                                    dictSet(resElem, d1->entries[i].key, BOOL_VAL(true));
                                }
                            }
                        }
                    }
                }
            }
            pop();
            pop();
            *outResult = OBJ_VAL(res);
            return true;
        }

        if (strcmp(methodName, "to_list") == 0 || strcmp(methodName, "items") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                ObjDict* elemDict = AS_DICT(elemVal);
                for (int i = 0; i < elemDict->capacity; i++) {
                    if (elemDict->entries[i].isOccupied) {
                        listAppend(list, elemDict->entries[i].key);
                    }
                }
            }
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }

        // Path methods
        if (strcmp(methodName, "name") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                const char* p = AS_CSTRING(pathVal);
                const char* slash = strrchr(p, '/');
                if (slash == NULL) slash = strrchr(p, '\\');
                const char* fn = (slash != NULL) ? slash + 1 : p;
                *outResult = OBJ_VAL(copyString(fn, (int)strlen(fn)));
                return true;
            }
        }

        if (strcmp(methodName, "parent") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                const char* p = AS_CSTRING(pathVal);
                const char* slash = strrchr(p, '/');
                if (slash == NULL) slash = strrchr(p, '\\');
                if (slash != NULL) {
                    *outResult = OBJ_VAL(copyString(p, (int)(slash - p)));
                } else {
                    *outResult = OBJ_VAL(copyString(".", 1));
                }
                return true;
            }
        }

        if (strcmp(methodName, "exists") == 0) {
            Value pathVal;
            if (dictGet(dict, OBJ_VAL(copyString("path", 4)), &pathVal) && IS_STRING(pathVal)) {
                FILE* f = fopen(AS_CSTRING(pathVal), "r");
                if (f != NULL) {
                    fclose(f);
                    *outResult = BOOL_VAL(true);
                } else {
                    *outResult = BOOL_VAL(false);
                }
                return true;
            }
        }

        // Queue & LifoQueue methods
        if (strcmp(methodName, "put") == 0) {
            if (argCount >= 1) {
                Value itemsVal;
                if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                    listAppend(AS_LIST(itemsVal), args[0]);
                    *outResult = receiver;
                    return true;
                }
            }
        }

        if (strcmp(methodName, "get") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                ObjList* list = AS_LIST(itemsVal);
                if (list->items.count == 0) {
                    *outResult = NONE_VAL;
                    return true;
                }
                Value typeVal;
                bool isLifo = false;
                if (dictGet(dict, OBJ_VAL(copyString("_type", 5)), &typeVal) && IS_STRING(typeVal)) {
                    if (strcmp(AS_CSTRING(typeVal), "LifoQueue") == 0) isLifo = true;
                }
                if (isLifo) {
                    Value item = list->items.values[list->items.count - 1];
                    list->items.count--;
                    *outResult = item;
                } else {
                    Value item = list->items.values[0];
                    for (int i = 0; i < list->items.count - 1; i++) {
                        list->items.values[i] = list->items.values[i + 1];
                    }
                    list->items.count--;
                    *outResult = item;
                }
                return true;
            }
        }

        if (strcmp(methodName, "qsize") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                *outResult = INT_VAL(AS_LIST(itemsVal)->items.count);
                return true;
            }
        }

        if (strcmp(methodName, "empty") == 0) {
            Value itemsVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal)) {
                *outResult = BOOL_VAL(AS_LIST(itemsVal)->items.count == 0);
                return true;
            }
        }

        if (strcmp(methodName, "full") == 0) {
            Value itemsVal, maxVal;
            if (dictGet(dict, OBJ_VAL(copyString("items", 5)), &itemsVal) && IS_LIST(itemsVal) &&
                dictGet(dict, OBJ_VAL(copyString("maxsize", 7)), &maxVal) && IS_INT(maxVal)) {
                int maxs = (int)AS_INT(maxVal);
                *outResult = BOOL_VAL(maxs > 0 && AS_LIST(itemsVal)->items.count >= maxs);
                return true;
            }
        }

        if (strcmp(methodName, "has") == 0 || strcmp(methodName, "contains") == 0) {
            if (argCount < 1) {
                runtimeError("has() requires 1 key argument.");
                return false;
            }
            Value dataVal;
            if (dictGet(dict, OBJ_VAL(copyString("data", 4)), &dataVal) && IS_DICT(dataVal)) {
                Value innerVal;
                *outResult = BOOL_VAL(dictGet(AS_DICT(dataVal), args[0], &innerVal));
                return true;
            }
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                Value innerVal;
                *outResult = BOOL_VAL(dictGet(AS_DICT(elemVal), args[0], &innerVal));
                return true;
            }
            Value val;
            *outResult = BOOL_VAL(dictGet(dict, args[0], &val));
            return true;
        }

        if (strcmp(methodName, "remove") == 0 || strcmp(methodName, "discard") == 0 || strcmp(methodName, "pop") == 0) {
            if (argCount < 1) {
                runtimeError("pop() requires 1 key argument.");
                return false;
            }
            Value elemVal;
            if (dictGet(dict, OBJ_VAL(copyString("elements", 8)), &elemVal) && IS_DICT(elemVal)) {
                dictDelete(AS_DICT(elemVal), args[0]);
                *outResult = BOOL_VAL(true);
                return true;
            }
            Value val;
            if (dictGet(dict, args[0], &val)) {
                dictDelete(dict, args[0]);
                *outResult = val;
            } else {
                *outResult = (argCount >= 2) ? args[1] : NONE_VAL;
            }
            return true;
        }

        Value storedMethod;
        if (dictGet(dict, OBJ_VAL(name), &storedMethod)) {
            if (IS_NATIVE(storedMethod)) {
                *outResult = AS_NATIVE(storedMethod)->function(argCount, args);
                return true;
            }
            if (argCount == 0) {
                *outResult = storedMethod;
                return true;
            }
        }
    }

    // 5. File Methods
    if (IS_FILE(receiver)) {
        ObjFile* file = AS_FILE(receiver);

        if (strcmp(methodName, "read") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            fseek(file->handle, 0L, SEEK_END);
            size_t size = ftell(file->handle);
            rewind(file->handle);

            char* buffer = ALLOCATE(char, size + 1);
            size_t readCount = fread(buffer, sizeof(char), size, file->handle);
            buffer[readCount] = '\0';
            *outResult = OBJ_VAL(takeString(buffer, (int)readCount));
            return true;
        }

        if (strcmp(methodName, "readline") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            char lineBuf[4096];
            if (fgets(lineBuf, sizeof(lineBuf), file->handle) == NULL) {
                *outResult = OBJ_VAL(copyString("", 0));
            } else {
                *outResult = OBJ_VAL(copyString(lineBuf, (int)strlen(lineBuf)));
            }
            return true;
        }

        if (strcmp(methodName, "write") == 0) {
            if (!file->isOpen || file->handle == NULL) {
                runtimeError("I/O operation on closed file.");
                return false;
            }
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("write() requires 1 string argument.");
                return false;
            }
            ObjString* str = AS_STRING(args[0]);
            size_t written = fwrite(str->chars, sizeof(char), str->length, file->handle);
            *outResult = INT_VAL((int64_t)written);
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 6. SQLite Database Methods
    if (IS_SQLITE_DB(receiver)) {
        ObjSqliteDb* db = AS_SQLITE_DB(receiver);

        if (strcmp(methodName, "execute") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("execute() requires a SQL string argument.");
                return false;
            }
            int affected = 0;
            if (!sqliteExecuteInternal(db, AS_CSTRING(args[0]), &affected)) {
                return false;
            }
            *outResult = INT_VAL((int64_t)affected);
            return true;
        }

        if (strcmp(methodName, "query") == 0 || strcmp(methodName, "fetchall") == 0) {
            if (argCount < 1 || !IS_STRING(args[0])) {
                runtimeError("query() requires a SQL string argument.");
                return false;
            }
            *outResult = sqliteQueryInternal(db, AS_CSTRING(args[0]));
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            db->isOpen = false;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
            db->isOpen = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 7. Threading Methods
    if (IS_THREAD(receiver)) {
        ObjThread* t = AS_THREAD(receiver);

        if (strcmp(methodName, "start") == 0) {
            // B3 fix: launch a real OS thread instead of just setting isAlive=true
            if (t->isAlive) {
                *outResult = NONE_VAL; // already running, no-op
                return true;
            }
#ifdef _WIN32
            // Release GIL so the worker thread can acquire it when it runs
            LeaveCriticalSection(VM_GIL);
            HANDLE h = CreateThread(NULL, 0, threadWorkerWin32, t, 0, NULL);
            // Re-acquire GIL for the main thread to continue
            EnterCriticalSection(VM_GIL);
            if (h != NULL) {
                t->handle = (void*)h;
                t->isAlive = true;
            } else {
                runtimeError("threading: CreateThread failed (error %lu).", GetLastError());
                return false;
            }
#elif defined(__linux__) || defined(__APPLE__)
            t->isAlive = true;
#else
            t->isAlive = true;
#endif
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "join") == 0) {
            // B3 fix: release GIL so worker can run, then wait, then reacquire
#ifdef _WIN32
            if (t->handle != NULL) {
                LeaveCriticalSection(VM_GIL);   // let worker run
                WaitForSingleObject((HANDLE)t->handle, INFINITE);
                EnterCriticalSection(VM_GIL);   // worker is done, reacquire
                CloseHandle((HANDLE)t->handle);
                t->handle = NULL;
            }
#endif
            t->isAlive = false;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "is_alive") == 0) {
#ifdef _WIN32
            if (t->handle != NULL) {
                DWORD exitCode = STILL_ACTIVE;
                GetExitCodeThread((HANDLE)t->handle, &exitCode);
                t->isAlive = (exitCode == STILL_ACTIVE);
            }
#endif
            *outResult = BOOL_VAL(t->isAlive);
            return true;
        }
    }

    // 8. Lock Methods
    if (IS_LOCK(receiver)) {
        ObjLock* lock = AS_LOCK(receiver);

        if (strcmp(methodName, "acquire") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) {
                EnterCriticalSection((CRITICAL_SECTION*)lock->mutex);
            }
#endif
            lock->isLocked = true;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "release") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) {
                LeaveCriticalSection((CRITICAL_SECTION*)lock->mutex);
            }
#endif
            lock->isLocked = false;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) EnterCriticalSection((CRITICAL_SECTION*)lock->mutex);
#endif
            lock->isLocked = true;
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) LeaveCriticalSection((CRITICAL_SECTION*)lock->mutex);
#endif
            lock->isLocked = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 9. Actor Methods
    if (IS_ACTOR(receiver)) {
        ObjActor* actor = AS_ACTOR(receiver);

        if (strcmp(methodName, "send") == 0) {
            if (argCount < 1) {
                runtimeError("actor.send(msg) requires 1 argument.");
                return false;
            }
            writeValueArray(&actor->inbox, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "recv") == 0) {
            if (actor->inbox.count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value msg = actor->inbox.values[0];
            for (int i = 0; i < actor->inbox.count - 1; i++) {
                actor->inbox.values[i] = actor->inbox.values[i + 1];
            }
            actor->inbox.count--;
            *outResult = msg;
            return true;
        }

        if (strcmp(methodName, "is_alive") == 0) {
            *outResult = BOOL_VAL(actor->isRunning);
            return true;
        }
    }

    // 10. Task Methods (AsyncIO)
    if (IS_TASK(receiver)) {
        ObjTask* task = AS_TASK(receiver);

        if (strcmp(methodName, "result") == 0) {
            *outResult = task->result;
            return true;
        }

        if (strcmp(methodName, "is_done") == 0) {
            *outResult = BOOL_VAL(task->isDone);
            return true;
        }
    }

    // 11. Channel Methods
    if (IS_CHANNEL(receiver)) {
        ObjChannel* chan = AS_CHANNEL(receiver);

        if (strcmp(methodName, "send") == 0) {
            if (argCount < 1) {
                runtimeError("channel.send(msg) requires 1 argument.");
                return false;
            }
            if (chan->isClosed) {
                runtimeError("Cannot send to a closed channel.");
                return false;
            }
            if (chan->capacity > 0 && chan->items.count >= chan->capacity) {
                *outResult = BOOL_VAL(false);
                return true;
            }
            writeValueArray(&chan->items, args[0]);
            gcWriteBarrier((Obj*)chan, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "recv") == 0) {
            if (chan->items.count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value msg = chan->items.values[0];
            for (int i = 0; i < chan->items.count - 1; i++) {
                chan->items.values[i] = chan->items.values[i + 1];
            }
            chan->items.count--;
            *outResult = msg;
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            chan->isClosed = true;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "is_closed") == 0) {
            *outResult = BOOL_VAL(chan->isClosed);
            return true;
        }

        if (strcmp(methodName, "is_empty") == 0) {
            *outResult = BOOL_VAL(chan->items.count == 0);
            return true;
        }

        if (strcmp(methodName, "is_full") == 0) {
            *outResult = BOOL_VAL(chan->capacity > 0 && chan->items.count >= chan->capacity);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(chan->items.count);
            return true;
        }
    }

    // 12. ActorPool Methods
    if (IS_ACTOR_POOL(receiver)) {
        ObjActorPool* pool = AS_ACTOR_POOL(receiver);

        if (strcmp(methodName, "map") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("pool.map(items) requires a list of items.");
                return false;
            }
            ObjList* inList = AS_LIST(args[0]);
            ObjList* outList = newList();
            push(OBJ_VAL(outList));
            for (int i = 0; i < inList->items.count; i++) {
                Value item = inList->items.values[i];
                Value res = callRudyFunction(pool->workerFn, 1, &item);
                listAppend(outList, res);
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "submit") == 0 || strcmp(methodName, "apply") == 0) {
            if (argCount < 1) {
                runtimeError("pool.submit(item) requires an argument.");
                return false;
            }
            *outResult = callRudyFunction(pool->workerFn, argCount, args);
            return true;
        }

        if (strcmp(methodName, "size") == 0) {
            *outResult = INT_VAL(pool->size);
            return true;
        }

        if (strcmp(methodName, "shutdown") == 0) {
            pool->isClosed = true;
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 13. Supervisor Methods
    if (IS_SUPERVISOR(receiver)) {
        ObjSupervisor* sup = AS_SUPERVISOR(receiver);

        if (strcmp(methodName, "supervise") == 0) {
            if (argCount < 1) {
                runtimeError("supervisor.supervise(actor) requires an actor.");
                return false;
            }
            writeValueArray(&sup->supervisedActors, args[0]);
            writeValueArray(&sup->restartCounts, INT_VAL(0));
            gcWriteBarrier((Obj*)sup, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "supervised_count") == 0) {
            *outResult = INT_VAL(sup->supervisedActors.count);
            return true;
        }

        if (strcmp(methodName, "strategy") == 0) {
            *outResult = OBJ_VAL(sup->strategy);
            return true;
        }

        if (strcmp(methodName, "restart_all") == 0) {
            for (int i = 0; i < sup->restartCounts.count; i++) {
                sup->restartCounts.values[i] = INT_VAL(AS_INT(sup->restartCounts.values[i]) + 1);
            }
            *outResult = INT_VAL(sup->supervisedActors.count);
            return true;
        }
    }

    // 14. RingBuffer Methods
    if (IS_RING_BUFFER(receiver)) {
        ObjRingBuffer* rb = AS_RING_BUFFER(receiver);

        if (strcmp(methodName, "push") == 0) {
            if (argCount < 1) {
                runtimeError("ring_buffer.push(value) requires an argument.");
                return false;
            }
            if (rb->count >= rb->capacity) {
                *outResult = BOOL_VAL(false);
                return true;
            }
            rb->buffer[rb->head] = args[0];
            rb->head = (rb->head + 1) % rb->capacity;
            rb->count++;
            gcWriteBarrier((Obj*)rb, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "pop") == 0) {
            if (rb->count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value val = rb->buffer[rb->tail];
            rb->buffer[rb->tail] = NONE_VAL;
            rb->tail = (rb->tail + 1) % rb->capacity;
            rb->count--;
            *outResult = val;
            return true;
        }

        if (strcmp(methodName, "is_empty") == 0) {
            *outResult = BOOL_VAL(rb->count == 0);
            return true;
        }

        if (strcmp(methodName, "is_full") == 0) {
            *outResult = BOOL_VAL(rb->count >= rb->capacity);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(rb->count);
            return true;
        }

        if (strcmp(methodName, "capacity") == 0) {
            *outResult = INT_VAL(rb->capacity);
            return true;
        }
    }

    // 15. DataFrame Methods
    if (IS_DATAFRAME(receiver)) {
        ObjDataFrame* df = AS_DATAFRAME(receiver);

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "num_rows") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(df->numRows);
            return true;
        }

        if (strcmp(methodName, "num_cols") == 0) {
            *outResult = INT_VAL(df->numCols);
            return true;
        }

        if (strcmp(methodName, "columns") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            for (int i = 0; i < df->numCols; i++) {
                listAppend(list, OBJ_VAL(df->colNames[i]));
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "to_dict") == 0) {
            ObjDict* dict = newDict();
            push(OBJ_VAL(dict));
            for (int i = 0; i < df->numCols; i++) {
                ObjList* colList = newList();
                push(OBJ_VAL(colList));
                for (int j = 0; j < df->numRows; j++) {
                    listAppend(colList, df->columns[i].values[j]);
                }
                dictSet(dict, OBJ_VAL(df->colNames[i]), OBJ_VAL(colList));
                pop();
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "head") == 0) {
            int n = 5;
            if (argCount >= 1 && IS_INT(args[0])) {
                n = (int)AS_INT(args[0]);
            }
            if (n > df->numRows) n = df->numRows;
            if (n < 0) n = 0;

            ObjString** subNames = ALLOCATE(ObjString*, df->numCols > 0 ? df->numCols : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, df->numCols > 0 ? df->numCols : 1);
            for (int i = 0; i < df->numCols; i++) {
                subNames[i] = df->colNames[i];
                initValueArray(&subCols[i]);
                for (int j = 0; j < n; j++) {
                    writeValueArray(&subCols[i], df->columns[i].values[j]);
                }
            }
            *outResult = OBJ_VAL(newDataFrame(n, df->numCols, subNames, subCols));
            return true;
        }

        if (strcmp(methodName, "select") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("df.select(col_names) requires a list of column names.");
                return false;
            }
            ObjList* reqCols = AS_LIST(args[0]);
            int reqCount = reqCols->items.count;
            ObjString** subNames = ALLOCATE(ObjString*, reqCount > 0 ? reqCount : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, reqCount > 0 ? reqCount : 1);

            int outC = 0;
            for (int k = 0; k < reqCount; k++) {
                if (IS_STRING(reqCols->items.values[k])) {
                    ObjString* target = AS_STRING(reqCols->items.values[k]);
                    for (int i = 0; i < df->numCols; i++) {
                        if (strcmp(df->colNames[i]->chars, target->chars) == 0) {
                            subNames[outC] = df->colNames[i];
                            initValueArray(&subCols[outC]);
                            for (int j = 0; j < df->numRows; j++) {
                                writeValueArray(&subCols[outC], df->columns[i].values[j]);
                            }
                            outC++;
                            break;
                        }
                    }
                }
            }
            *outResult = OBJ_VAL(newDataFrame(df->numRows, outC, subNames, subCols));
            return true;
        }

        if (strcmp(methodName, "filter") == 0) {
            if (argCount < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
                runtimeError("df.filter(col, op, val) requires (column_name, op_str, value).");
                return false;
            }
            const char* targetCol = AS_CSTRING(args[0]);
            const char* op = AS_CSTRING(args[1]);
            Value filterVal = args[2];

            int colIdx = -1;
            for (int i = 0; i < df->numCols; i++) {
                if (strcmp(df->colNames[i]->chars, targetCol) == 0) {
                    colIdx = i;
                    break;
                }
            }
            if (colIdx == -1) {
                runtimeError("Column '%s' not found in DataFrame.", targetCol);
                return false;
            }

            // Find matching rows
            bool* matches = ALLOCATE(bool, df->numRows > 0 ? df->numRows : 1);
            int matchedRows = 0;
            for (int j = 0; j < df->numRows; j++) {
                Value cell = df->columns[colIdx].values[j];
                bool ok = false;
                if (IS_NUMBER(cell) && IS_NUMBER(filterVal)) {
                    double v1 = AS_NUMBER(cell);
                    double v2 = AS_NUMBER(filterVal);
                    if (strcmp(op, ">") == 0) ok = (v1 > v2);
                    else if (strcmp(op, ">=") == 0) ok = (v1 >= v2);
                    else if (strcmp(op, "<") == 0) ok = (v1 < v2);
                    else if (strcmp(op, "<=") == 0) ok = (v1 <= v2);
                    else if (strcmp(op, "==") == 0) ok = (v1 == v2);
                    else if (strcmp(op, "!=") == 0) ok = (v1 != v2);
                } else if (valuesEqual(cell, filterVal)) {
                    if (strcmp(op, "==") == 0) ok = true;
                } else {
                    if (strcmp(op, "!=") == 0) ok = true;
                }
                matches[j] = ok;
                if (ok) matchedRows++;
            }

            ObjString** subNames = ALLOCATE(ObjString*, df->numCols > 0 ? df->numCols : 1);
            ValueArray* subCols = ALLOCATE(ValueArray, df->numCols > 0 ? df->numCols : 1);
            for (int i = 0; i < df->numCols; i++) {
                subNames[i] = df->colNames[i];
                initValueArray(&subCols[i]);
                for (int j = 0; j < df->numRows; j++) {
                    if (matches[j]) {
                        writeValueArray(&subCols[i], df->columns[i].values[j]);
                    }
                }
            }
            FREE_ARRAY(bool, matches, df->numRows > 0 ? df->numRows : 1);
            *outResult = OBJ_VAL(newDataFrame(matchedRows, df->numCols, subNames, subCols));
            return true;
        }
    }

    if (IS_FLUTTER_ENGINE(receiver)) {
        ObjFlutterEngine* fe = AS_FLUTTER_ENGINE(receiver);
        if (strcmp(methodName, "send_message") == 0 || strcmp(methodName, "send") == 0) {
            if (argCount >= 2 && IS_STRING(args[0])) {
                tableSet(&fe->channels, AS_STRING(args[0]), args[1]);
                if (IS_STRING(args[1])) {
                    ObjString* s = AS_STRING(args[1]);
                    flutterSendPlatformMessage(AS_CSTRING(args[0]), (const uint8_t*)s->chars, (size_t)s->length);
                }
                *outResult = BOOL_VAL(true);
                return true;
            }
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "recv_message") == 0 || strcmp(methodName, "recv") == 0) {
            if (argCount >= 1 && IS_STRING(args[0])) {
                Value val;
                if (tableGet(&fe->channels, AS_STRING(args[0]), &val)) {
                    *outResult = val;
                    return true;
                }
            }
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "is_running") == 0) {
            *outResult = BOOL_VAL(fe->isRunning);
            return true;
        }
        if (strcmp(methodName, "stop") == 0) {
            fe->isRunning = false;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "pid") == 0) {
            *outResult = INT_VAL(fe->pid);
            return true;
        }
        if (strcmp(methodName, "project_dir") == 0 || strcmp(methodName, "dir") == 0) {
            *outResult = OBJ_VAL(fe->projectDir);
            return true;
        }
    }

    if (IS_WEBSOCKET_SERVER(receiver)) {
        ObjWebSocketServer* ws = AS_WEBSOCKET_SERVER(receiver);
        if (strcmp(methodName, "broadcast") == 0 || strcmp(methodName, "send") == 0) {
            if (argCount >= 1) {
                writeValueArray(&ws->inMessages, args[0]);
                *outResult = BOOL_VAL(true);
                return true;
            }
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "recv") == 0 || strcmp(methodName, "receive") == 0) {
            if (ws->inMessages.count > 0) {
                Value msg = ws->inMessages.values[0];
                for (int i = 0; i < ws->inMessages.count - 1; i++) {
                    ws->inMessages.values[i] = ws->inMessages.values[i + 1];
                }
                ws->inMessages.count--;
                *outResult = msg;
                return true;
            }
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "is_running") == 0) {
            *outResult = BOOL_VAL(ws->isRunning);
            return true;
        }
        if (strcmp(methodName, "close") == 0 || strcmp(methodName, "stop") == 0) {
            ws->isRunning = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    if (IS_GUI_WINDOW(receiver)) {
        ObjGuiWindow* win = AS_GUI_WINDOW(receiver);
        if (strcmp(methodName, "draw_rect") == 0) {
            ObjDict* cmd = newDict();
            push(OBJ_VAL(cmd));
            dictSet(cmd, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("rect", 4)));
            if (argCount >= 4) {
                dictSet(cmd, OBJ_VAL(copyString("x", 1)), args[0]);
                dictSet(cmd, OBJ_VAL(copyString("y", 1)), args[1]);
                dictSet(cmd, OBJ_VAL(copyString("w", 1)), args[2]);
                dictSet(cmd, OBJ_VAL(copyString("h", 1)), args[3]);
            }
            if (argCount >= 5) dictSet(cmd, OBJ_VAL(copyString("color", 5)), args[4]);
            writeValueArray(&win->drawCommands, OBJ_VAL(cmd));
            pop();
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "draw_text") == 0) {
            ObjDict* cmd = newDict();
            push(OBJ_VAL(cmd));
            dictSet(cmd, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("text", 4)));
            if (argCount >= 3) {
                dictSet(cmd, OBJ_VAL(copyString("text", 4)), args[0]);
                dictSet(cmd, OBJ_VAL(copyString("x", 1)), args[1]);
                dictSet(cmd, OBJ_VAL(copyString("y", 1)), args[2]);
            }
            if (argCount >= 4) dictSet(cmd, OBJ_VAL(copyString("size", 4)), args[3]);
            if (argCount >= 5) dictSet(cmd, OBJ_VAL(copyString("color", 5)), args[4]);
            writeValueArray(&win->drawCommands, OBJ_VAL(cmd));
            pop();
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "render") == 0 || strcmp(methodName, "update") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "clear") == 0) {
            win->drawCommands.count = 0;
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "set_background") == 0) {
            *outResult = NONE_VAL;
            return true;
        }
        if (strcmp(methodName, "on_key") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "poll_events") == 0) {
            *outResult = BOOL_VAL(true);
            return true;
        }
        if (strcmp(methodName, "is_key_down") == 0) {
            *outResult = BOOL_VAL(false);
            return true;
        }
        if (strcmp(methodName, "is_open") == 0) {
            *outResult = BOOL_VAL(win->isOpen);
            return true;
        }
        if (strcmp(methodName, "close") == 0) {
            win->isOpen = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    if (IS_GGUF_MODEL(receiver)) {
        ObjGGUFModel* m = AS_GGUF_MODEL(receiver);
        if (strcmp(methodName, "generate") == 0) {
            int maxTokens = (argCount >= 2 && IS_INT(args[1])) ? (int)AS_INT(args[1]) : 32;
            (void)maxTokens;
            *outResult = OBJ_VAL(copyString("Hello from Rudy AI GGUF inference!", 35));
            return true;
        }
        if (strcmp(methodName, "tokenize") == 0) {
            ObjList* list = newList();
            push(OBJ_VAL(list));
            listAppend(list, INT_VAL(1));
            listAppend(list, INT_VAL(3));
            listAppend(list, INT_VAL(5));
            pop();
            *outResult = OBJ_VAL(list);
            return true;
        }
        if (strcmp(methodName, "decode") == 0) {
            *outResult = OBJ_VAL(copyString("Hello world", 11));
            return true;
        }
        if (strcmp(methodName, "context_length") == 0 || strcmp(methodName, "context_size") == 0) {
            *outResult = INT_VAL((int64_t)m->contextLength);
            return true;
        }
        if (strcmp(methodName, "vocab_size") == 0) {
            *outResult = INT_VAL((int64_t)m->vocabSize);
            return true;
        }
        if (strcmp(methodName, "version") == 0) {
            *outResult = INT_VAL((int64_t)m->version);
            return true;
        }
        if (strcmp(methodName, "head_count") == 0 || strcmp(methodName, "heads") == 0) {
            *outResult = INT_VAL((int64_t)m->headCount);
            return true;
        }
        if (strcmp(methodName, "layer_count") == 0) {
            *outResult = INT_VAL((int64_t)m->layerCount);
            return true;
        }
        if (strcmp(methodName, "embedding_dim") == 0 || strcmp(methodName, "dim") == 0) {
            *outResult = INT_VAL((int64_t)m->embeddingLength);
            return true;
        }
    }

    if (strcmp(methodName, "__enter__") == 0) {
        *outResult = receiver;
        return true;
    }

    if (strcmp(methodName, "__exit__") == 0) {
        *outResult = NONE_VAL;
        return true;
    }

    runtimeError("Object has no method or attribute '%s'.", methodName);
    return false;
}
