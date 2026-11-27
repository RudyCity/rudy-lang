#include "rudy/ai/onnx_engine.h"
#include "rudy/core/dynlib.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"
#include "onnxruntime_c_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE RudyOrtDll;
#define ORT_LOAD(name) rudyLoadLibrarySafe(name, 0)
#define ORT_SYM(h, name) GetProcAddress((h), (name))
#define ORT_FREE(h) FreeLibrary(h)
#else
#include <dlfcn.h>
typedef void* RudyOrtDll;
#define ORT_LOAD(name) rudyLoadLibrarySafe((name), RTLD_NOW | RTLD_LOCAL)
#define ORT_SYM(h, name) dlsym((h), (name))
#define ORT_FREE(h) dlclose(h)
#endif

static RudyOrtDll ortDll = NULL;
static const OrtApi* ortApi = NULL;
static OrtEnv* ortEnv = NULL;
static bool ortInitialized = false;
static char ortVersion[96] = "unavailable";
static char ortError[512] = "ONNX Runtime backend is unavailable";

static bool ortStatus(OrtStatus* status, const char* operation) {
    if (!status) return true;
    const char* detail = ortApi ? ortApi->GetErrorMessage(status) : "unknown error";
    snprintf(ortError, sizeof(ortError), "%s: %s", operation, detail ? detail : "unknown error");
    fprintf(stderr, "[ONNX] %s\n", ortError);
    if (ortApi) ortApi->ReleaseStatus(status);
    return false;
}
static bool ortFail(const char* detail) {
    snprintf(ortError, sizeof(ortError), "%s", detail);
    fprintf(stderr, "[ONNX] %s\n", ortError);
    return false;
}
const char* getOnnxLastError(void) { return ortError; }

void initOnnxEngine(void) {
    if (ortInitialized) return;
    ortInitialized = true;
#ifdef _WIN32
    const char* candidates[] = {"onnxruntime.dll", NULL};
#elif defined(__APPLE__)
    const char* candidates[] = {"libonnxruntime.dylib", NULL};
#else
    const char* candidates[] = {"libonnxruntime.so", "libonnxruntime.so.1", NULL};
#endif
    /* B-6: a copy that ships beside rudy.exe is trusted and is tried first;
     * the bare-name candidates below resolve only from the OS directories. */
#ifdef _WIN32
    ortDll = rudyLoadLibraryBesideExecutable(candidates[0], 0);
#else
    ortDll = rudyLoadLibraryBesideExecutable(candidates[0], RTLD_NOW | RTLD_LOCAL);
#endif
    for (int i = 0; candidates[i] && !ortDll; ++i) ortDll = ORT_LOAD(candidates[i]);
    if (!ortDll) { ortFail("ONNX Runtime shared library not found"); return; }
    const OrtApiBase* (ORT_API_CALL *getApiBase)(void) =
        (const OrtApiBase* (ORT_API_CALL *)(void))ORT_SYM(ortDll, "OrtGetApiBase");
    if (!getApiBase) { ortFail("ONNX Runtime missing OrtGetApiBase"); return; }
    const OrtApiBase* base = getApiBase();
    if (!base || !(ortApi = base->GetApi(ORT_API_VERSION))) {
        ortFail("ONNX Runtime incompatible C API version (need v17)"); return;
    }
    const char* v = base->GetVersionString();
    if (v) snprintf(ortVersion, sizeof(ortVersion), "%s (C API v%d)", v, ORT_API_VERSION);
    if (!ortStatus(ortApi->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "rudy", &ortEnv), "CreateEnv")) {
        ortEnv = NULL;
    } else {
        snprintf(ortError, sizeof(ortError), "OK");
    }
}
bool isOnnxAvailable(void) {
    initOnnxEngine();
    return ortApi != NULL && ortEnv != NULL;
}
const char* getOnnxVersion(void) { initOnnxEngine(); return ortVersion; }
void freeOnnxEngine(void) {
    if (ortApi && ortEnv) ortApi->ReleaseEnv(ortEnv);
    ortEnv = NULL;
    ortApi = NULL;
    if (ortDll) ORT_FREE(ortDll);
    ortDll = NULL;
    ortInitialized = false;
}

static OrtAllocator* ortAllocator(void) {
    OrtAllocator* allocator = NULL;
    if (!ortStatus(ortApi->GetAllocatorWithDefaultOptions(&allocator), "GetAllocatorWithDefaultOptions"))
        return NULL;
    return allocator;
}

OnnxSession* onnxSessionCreate(const char* modelPath) {
    if (!modelPath || !*modelPath) { ortFail("ONNX model path is required"); return NULL; }
    if (!isOnnxAvailable()) return NULL;
    if (strlen(modelPath) >= sizeof(((OnnxSession*)0)->modelPath)) {
        ortFail("ONNX model path exceeds 511 bytes"); return NULL;
    }
    OnnxSession* session = (OnnxSession*)calloc(1, sizeof(OnnxSession));
    if (!session) { ortFail("Out of memory creating ONNX session"); return NULL; }
    memcpy(session->modelPath, modelPath, strlen(modelPath) + 1);
    OrtSessionOptions* options = NULL;
    if (!ortStatus(ortApi->CreateSessionOptions(&options), "CreateSessionOptions")) goto fail;
#ifdef _WIN32
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, modelPath, -1, NULL, 0);
    if (len <= 0) { ortFail("ONNX model path is not valid UTF-8"); goto fail; }
    wchar_t* widePath = (wchar_t*)malloc((size_t)len * sizeof(wchar_t));
    if (!widePath) { ortFail("Out of memory converting ONNX path"); goto fail; }
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, modelPath, -1, widePath, len);
    OrtStatus* createStatus = ortApi->CreateSession(ortEnv, widePath, options, (OrtSession**)&session->nativeSession);
    free(widePath);
    if (!ortStatus(createStatus, "CreateSession")) goto fail;
#else
    if (!ortStatus(ortApi->CreateSession(ortEnv, modelPath, options, (OrtSession**)&session->nativeSession),
                   "CreateSession")) goto fail;
#endif
    OrtAllocator* allocator = ortAllocator();
    if (!allocator) goto fail;
    size_t inputs = 0, outputs = 0;
    if (!ortStatus(ortApi->SessionGetInputCount((OrtSession*)session->nativeSession, &inputs),
                   "SessionGetInputCount") ||
        !ortStatus(ortApi->SessionGetOutputCount((OrtSession*)session->nativeSession, &outputs),
                   "SessionGetOutputCount")) goto fail;
    if (inputs == 0 || outputs == 0 || inputs > 8 || outputs > 8) {
        ortFail("ONNX model must have 1..8 inputs and 1..8 outputs"); goto fail;
    }
    session->numInputs = (int)inputs;
    session->numOutputs = (int)outputs;
    for (size_t i = 0; i < inputs; ++i) {
        char* name = NULL;
        if (!ortStatus(ortApi->SessionGetInputName((OrtSession*)session->nativeSession, i, allocator, &name),
                       "SessionGetInputName")) goto fail;
        if (!name || strlen(name) >= sizeof(session->inputNames[0])) {
            if (name) allocator->Free(allocator, name);
            ortFail("ONNX input name too long or empty"); goto fail;
        }
        strcpy(session->inputNames[i], name);
        allocator->Free(allocator, name);
    }
    for (size_t i = 0; i < outputs; ++i) {
        char* name = NULL;
        if (!ortStatus(ortApi->SessionGetOutputName((OrtSession*)session->nativeSession, i, allocator, &name),
                       "SessionGetOutputName")) goto fail;
        if (!name || strlen(name) >= sizeof(session->outputNames[0])) {
            if (name) allocator->Free(allocator, name);
            ortFail("ONNX output name too long or empty"); goto fail;
        }
        strcpy(session->outputNames[i], name);
        allocator->Free(allocator, name);
    }
    session->isLoaded = true;
    ortApi->ReleaseSessionOptions(options);
    return session;
fail:
    if (options) ortApi->ReleaseSessionOptions(options);
    onnxSessionFree(session);
    return NULL;
}

void onnxSessionFree(OnnxSession* session) {
    if (!session) return;
    if (session->nativeSession && ortApi) ortApi->ReleaseSession((OrtSession*)session->nativeSession);
    free(session);
}

/* Accept rectangular Rudy list tensors (up to rank 8), never silently
 * reshape or truncate elements. Scalar input is a rank-0 tensor. */
static bool collectRudyNumbers(Value value, int depth, int64_t dims[8],
                               int* leafDepth, double** values,
                               size_t* count, size_t* capacity) {
    if (IS_LIST(value)) {
        if (depth >= 8) return ortFail("ONNX input rank exceeds 8");
        ObjList* list = AS_LIST(value);
        if (list->items.count <= 0) return ortFail("ONNX input empty list not supported");
        if (dims[depth] == 0) dims[depth] = list->items.count;
        else if (dims[depth] != list->items.count) return ortFail("ONNX input has ragged dimensions");
        for (int i = 0; i < list->items.count; ++i) {
            if (!collectRudyNumbers(list->items.values[i], depth + 1, dims,
                                    leafDepth, values, count, capacity)) return false;
        }
        return true;
    }
    if (!IS_NUMBER(value)) return ortFail("ONNX input values must be numeric tensors");
    if (*leafDepth < 0) *leafDepth = depth;
    if (*leafDepth != depth) return ortFail("ONNX input has mixed ranks");
    if (*count >= 10000000) return ortFail("ONNX input tensor exceeds 10 million elements");
    if (*count == *capacity) {
        size_t newCapacity = *capacity ? *capacity * 2 : 16;
        double* p = (double*)realloc(*values, newCapacity * sizeof(double));
        if (!p) return ortFail("Out of memory allocating ONNX input");
        *values = p; *capacity = newCapacity;
    }
    (*values)[(*count)++] = AS_NUMBER(value);
    return true;
}
static bool fillInput(OrtSession* ortSession, size_t index, Value val,
                      OrtAllocator* allocator, OrtValue** result) {
    int64_t actualDims[8] = {0}, targetDims[8] = {0};
    int leafDepth = -1;
    size_t count = 0, cap = 0;
    double* numbers = NULL;
    OrtTypeInfo* typeInfo = NULL;
    OrtTensorTypeAndShapeInfo* tensorInfo = NULL;
    bool ok = false;
    if (!collectRudyNumbers(val, 0, actualDims, &leafDepth, &numbers, &count, &cap)) goto end;
    if (!ortStatus(ortApi->SessionGetInputTypeInfo(ortSession, index, &typeInfo),
                   "SessionGetInputTypeInfo")) goto end;
    const OrtTensorTypeAndShapeInfo* typeShape = NULL;
    if (!ortStatus(ortApi->CastTypeInfoToTensorInfo(typeInfo, &typeShape),
                   "CastTypeInfoToTensorInfo") || !typeShape) {
        ortFail("ONNX non-tensor inputs unsupported"); goto end;
    }
    size_t rank = 0;
    if (!ortStatus(ortApi->GetDimensionsCount(typeShape, &rank), "GetDimensionsCount")) goto end;
    if (rank > 8 || (int)rank < leafDepth || (int)rank > leafDepth + 1) {
        ortFail("ONNX input rank does not match model"); goto end;
    }
    if (rank && !ortStatus(ortApi->GetDimensions(typeShape, targetDims, rank),
                           "GetDimensions")) goto end;
    int prepend = (int)rank - leafDepth;
    size_t total = 1;
    for (size_t i = 0; i < rank; ++i) {
        int64_t dim = (int)i < prepend ? 1 : actualDims[i - prepend];
        if (dim <= 0 || (targetDims[i] > 0 && targetDims[i] != dim) ||
            total > SIZE_MAX / (size_t)dim) {
            ortFail("ONNX input dimension does not match model"); goto end;
        }
        targetDims[i] = dim;
        total *= (size_t)dim;
    }
    if (total != count) { ortFail("ONNX input element count does not match shape"); goto end; }
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (!ortStatus(ortApi->GetTensorElementType(typeShape, &dtype), "GetTensorElementType")) goto end;
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        ortFail("ONNX input dtype unsupported (supports float32/64 and int32/64)"); goto end;
    }
    if (!ortStatus(ortApi->CreateTensorAsOrtValue(allocator, targetDims, rank, dtype, result),
                   "CreateTensorAsOrtValue")) goto end;
    void* raw = NULL;
    if (!ortStatus(ortApi->GetTensorMutableData(*result, &raw), "GetTensorMutableData")) goto end;
    for (size_t i = 0; i < count; ++i) {
        if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) ((float*)raw)[i] = (float)numbers[i];
        else if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) ((double*)raw)[i] = numbers[i];
        else if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) ((int32_t*)raw)[i] = (int32_t)numbers[i];
        else ((int64_t*)raw)[i] = (int64_t)numbers[i];
    }
    ok = true;
end:
    free(numbers);
    if (typeInfo) ortApi->ReleaseTypeInfo(typeInfo);
    if (!ok && *result) { ortApi->ReleaseValue(*result); *result = NULL; }
    (void)tensorInfo;
    return ok;
}
Value onnxSessionRun(OnnxSession* session, Value inputDict) {
    if (!session || !session->isLoaded || !session->nativeSession || !IS_DICT(inputDict)) {
        ortFail("onnx.run requires a loaded model and input dictionary");
        return NONE_VAL;
    }
    if (!isOnnxAvailable()) return NONE_VAL;
    OrtAllocator* allocator = ortAllocator();
    if (!allocator) return NONE_VAL;
    const char* inputNames[8], *outputNames[8];
    OrtValue* inValues[8] = {0}, *outValues[8] = {0};
    bool ok = true;
    OrtSession* ortSession = (OrtSession*)session->nativeSession;
    for (int i = 0; i < session->numInputs && ok; ++i) {
        inputNames[i] = session->inputNames[i];
        Value data = NONE_VAL;
        if (!dictGetByCString(AS_DICT(inputDict), session->inputNames[i], &data)) {
            ok = ortFail("ONNX input dictionary missing a required named tensor");
            break;
        }
        ok = fillInput(ortSession, (size_t)i, data, allocator, &inValues[i]);
    }
    for (int i = 0; i < session->numOutputs; ++i) outputNames[i] = session->outputNames[i];
    if (ok) ok = ortStatus(ortApi->Run(ortSession, NULL, inputNames,
                                       (const OrtValue* const*)inValues, (size_t)session->numInputs,
                                       outputNames, (size_t)session->numOutputs, outValues), "OrtRun");
    Value result = NONE_VAL;
    if (ok) {
        ObjDict* outputs = newDict();
        push(OBJ_VAL(outputs));
        for (int i = 0; i < session->numOutputs && ok; ++i) {
            OrtTensorTypeAndShapeInfo* info = NULL;
            if (!ortStatus(ortApi->GetTensorTypeAndShape(outValues[i], &info),
                           "GetTensorTypeAndShape")) { ok = false; break; }
            size_t count = 0, rank = 0;
            ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            ok = ortStatus(ortApi->GetTensorShapeElementCount(info, &count), "GetTensorShapeElementCount") &&
                 ortStatus(ortApi->GetDimensionsCount(info, &rank), "GetDimensionsCount") &&
                 ortStatus(ortApi->GetTensorElementType(info, &dtype), "GetTensorElementType");
            if (!ok || count > 10000000 || rank > 8 ||
                (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                 dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE &&
                 dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 &&
                 dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)) {
                ortFail("ONNX output tensor shape or dtype unsupported");
                ortApi->ReleaseTensorTypeAndShapeInfo(info);
                ok = false; break;
            }
            int64_t shape[8] = {0};
            if (rank) ok = ortStatus(ortApi->GetDimensions(info, shape, rank), "GetDimensions");
            ortApi->ReleaseTensorTypeAndShapeInfo(info);
            void* raw = NULL;
            if (ok) ok = ortStatus(ortApi->GetTensorMutableData(outValues[i], &raw), "GetTensorMutableData");
            if (!ok) break;
            ObjList* numbers = newList();
            push(OBJ_VAL(numbers));
            for (size_t j = 0; j < count; ++j) {
                double n = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? ((float*)raw)[j] :
                           dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE ? ((double*)raw)[j] :
                           dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ? ((int32_t*)raw)[j] :
                           (double)((int64_t*)raw)[j];
                listAppend(numbers, FLOAT_VAL(n));
            }
            dictSetByCString(outputs, session->outputNames[i], OBJ_VAL(numbers));
            pop();
            ObjList* shapeList = newList();
            push(OBJ_VAL(shapeList));
            for (size_t j = 0; j < rank; ++j) listAppend(shapeList, INT_VAL(shape[j]));
            char shapeKey[96];
            snprintf(shapeKey, sizeof(shapeKey), "%s_shape", session->outputNames[i]);
            dictSetByCString(outputs, shapeKey, OBJ_VAL(shapeList));
            pop();
        }
        result = ok ? OBJ_VAL(outputs) : NONE_VAL;
        pop();
    }
    for (int i = 0; i < session->numInputs; ++i) if (inValues[i]) ortApi->ReleaseValue(inValues[i]);
    for (int i = 0; i < session->numOutputs; ++i) if (outValues[i]) ortApi->ReleaseValue(outValues[i]);
    return result;
}

Value createOnnxModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));
    dictSetByCString(mod, "name", OBJ_VAL(copyString("onnx", 4)));
    dictSetByCString(mod, "version", OBJ_VAL(copyString(getOnnxVersion(), (int)strlen(getOnnxVersion()))));
    dictSetByCString(mod, "is_available", BOOL_VAL(isOnnxAvailable()));
    return pop();
}
