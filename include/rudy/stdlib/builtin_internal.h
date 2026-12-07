#ifndef RUDY_BUILTIN_INTERNAL_H
#define RUDY_BUILTIN_INTERNAL_H

#include "rudy/stdlib/builtin.h"
#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/gpu.h"
#include "rudy/runtime/jit.h"
#include "rudy/ai/autograd.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/gguf.h"
#include "rudy/tooling/flutter_engine.h"
#include "rudy/core/table.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>
#include <stdint.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <direct.h>
#include <io.h>
#define getcwd _getcwd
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

// Stable keyed list sort shared by sorted() and list.sort().
bool rudySortList(ObjList* list, Value keyFn, bool reverse);

// Shared helper functions
ObjModule* getOrCreateModule(const char* name);
void defineNativeInTable(Table* table, const char* name, NativeFn function, int arity);
void defineNative(const char* name, NativeFn function, int arity);
Value builtinClock(int argCount, Value* args);
Value builtinTime(int argCount, Value* args);
Value builtinNext(int argc, Value* args);
Value builtinGeneratorSend(int argc, Value* args);
Value builtinList(int argCount, Value* args);
Value dataframeDataFrameNative(int argc, Value* args);
Value callRudyFunction(Value target, int argc, Value* args);
bool sqliteExecuteInternal(ObjSqliteDb* db, const char* sql, int* outAffected);
Value sqliteQueryInternal(ObjSqliteDb* db, const char* sql);

/* Engine-agnostic entry points: use the runtime-loaded native library when the
 * handle is native, otherwise the in-memory subset. */
bool sqliteDbExecute(ObjSqliteDb* db, const char* sql, int argc, Value* argv, int* outAffected);
Value sqliteDbQuery(ObjSqliteDb* db, const char* sql, int argc, Value* argv);
void sqliteDbClose(ObjSqliteDb* db);
Value jwtDecodeNative(int argCount, Value* args);

// Cryptographic and hashing primitives shared across runtime & enterprise
void compute_sha256_raw(const uint8_t* data, size_t len, uint8_t out[32]);
void compute_sha256(const uint8_t* data, size_t len, char* outHex);
void compute_hmac_sha256_raw(const uint8_t* key, size_t keyLen, const uint8_t* data, size_t dataLen, uint8_t out[32]);
bool timing_safe_compare(const char* a, size_t aLen, const char* b, size_t bLen);
void base64url_encode(const uint8_t* in, size_t inLen, char* out, size_t outSize);
bool base64url_decode(const char* in, size_t inLen, uint8_t* out, size_t maxOut, size_t* outLen);

static inline ObjList* newListWithCapacity(int capacity) {
    ObjList* list = newList();
    if (capacity > 0) {
        push(OBJ_VAL(list));
        list->items.capacity = capacity;
        list->items.values = ALLOCATE(Value, capacity);
        list->items.count = capacity;
        pop();
    }
    return list;
}

void registerBuiltinStdlibSimd(ObjModule* simdMod);
void registerBuiltinStdlibSimdNeural(ObjModule* simdMod);
void registerBuiltinStdlibQuant(ObjModule* simdMod, ObjModule* cudaMod);
void registerBuiltinStdlibDataset(ObjModule* simdMod);
void registerBuiltinStdlibBitlora(ObjModule* simdMod, ObjModule* cudaMod);
void registerBuiltinStdlibIO(void);

// SIMD kernels shared across stdlib modules
Value simdMulNative(int argCount, Value* args);
Value simdRmsNormNative(int argCount, Value* args);
Value simdSiluNative(int argCount, Value* args);
Value simdGeluNative(int argCount, Value* args);
Value simdMatmul2dNative(int argCount, Value* args);
Value simdRoPENative(int argCount, Value* args);
#ifdef _WIN32
DWORD WINAPI threadWorkerWin32(LPVOID param);
#endif

// Registrars for built-in modules
void registerBuiltinCore(void);
void registerBuiltinMath(void);
void registerBuiltinJson(void);
void registerBuiltinOsSys(void);
void registerBuiltinTensorGpu(void);
void registerBuiltinNet(void);
void registerBuiltinFfi(void);
void registerBuiltinCrypto(void);
void registerBuiltinSqlite(void);
void registerBuiltinText(void);
void registerBuiltinConcurrency(void);
void registerBuiltinBridges(void);
void registerBuiltinPolyglot(void);
void registerBuiltinStdlibSys(void);
void registerBuiltinStdlibData(void);
void registerBuiltinStdlibFormats(void);
void registerBuiltinEnterprise(void);
void registerBuiltinExtra(void);
void registerBuiltinStdlibExt(void);
void registerBuiltinReflect(void);
void registerBuiltinRe(void);
void registerBuiltinArgparse(void);
void registerBuiltinUrl(void);
void registerBuiltinGlob(void);
void registerBuiltinTraceback(void);

// Method dispatchers
bool callStringMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callBytesMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callMemoryViewMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
Value memoryViewCreate(Value source);
bool memoryViewCopyBytes(Value receiver, uint8_t* dest);
bool memoryViewElementRead(Value receiver, int64_t index, Value* out);
bool memoryViewElementWrite(Value receiver, int64_t index, Value value);
Value formatValueWithSpec(Value value, const char* spec);
char* asciiEscapeAlloc(const char* text);
void builtinZipSetStrictNext(bool strict);
Value builtinExtremeWithKey(Value iterable, Value keyFn, Value defaultValue, bool wantMax);
bool callBuiltinTypeMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callListMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callSetMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callTensorMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callFileMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callSqliteMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callConcurrencyMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callExtraMethods(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callRandomDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callDequeDictMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool datetimeDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callRegexMatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool callArgParserMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool pathlibDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool ioDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool contextlibDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool completedProcessDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool tempDirDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool responseDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
bool loggerDispatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult);
Value makePathObj(ObjString* pathStr);
Value jsonLoads(int argc, Value* args);

#endif // RUDY_BUILTIN_INTERNAL_H

