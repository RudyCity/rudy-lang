#ifndef RUDY_OBJECT_H
#define RUDY_OBJECT_H

#include "rudy/common.h"
#include "rudy/core/chunk.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"

typedef enum {
    OBJ_STRING,
    OBJ_LIST,
    OBJ_DICT,
    OBJ_TUPLE,
    OBJ_SET,
    OBJ_BYTES,
    OBJ_BYTEARRAY,
    OBJ_COMPLEX,
    OBJ_FUNCTION,
    OBJ_CLOSURE,
    OBJ_UPVALUE,
    OBJ_NATIVE,
    OBJ_FILE,
    OBJ_CLASS,
    OBJ_INSTANCE,
    OBJ_BOUND_METHOD,
    OBJ_MODULE,
    OBJ_TENSOR,
    OBJ_GENERATOR,
    OBJ_FFI_LIB,
    OBJ_FFI_FUNC,
    OBJ_SQLITE_DB,
    OBJ_THREAD,
    OBJ_LOCK,
    OBJ_ACTOR,
    OBJ_TASK,
    OBJ_RECORD_DEF,
    OBJ_RECORD,
    OBJ_CHANNEL,
    OBJ_ACTOR_POOL,
    OBJ_ENUM,
    OBJ_SUPERVISOR,
    OBJ_RING_BUFFER,
    OBJ_DATAFRAME,
    OBJ_FLUTTER_ENGINE,
    OBJ_WEBSOCKET_SERVER,
    OBJ_GUI_WINDOW,
    OBJ_GGUF_MODEL,
    OBJ_LLAMA_MODEL,
    OBJ_LLAMA_CONTEXT,
    OBJ_PROPERTY,
    OBJ_REGEX_MATCH,
    OBJ_ARG_PARSER,
    OBJ_BIGINT,
    OBJ_ITERATOR,
    OBJ_SENTINEL,
    OBJ_TYPE_ALIAS,
    OBJ_LAZY_MODULE,
    OBJ_MEMORYVIEW
} ObjType;

typedef struct ObjBigInt ObjBigInt;

struct Obj {
    ObjType type;
    bool isMarked;
    uint8_t generation; // 0 = Gen 0 (Nursery/Young), 1 = Gen 1 (Old)
    struct Obj* next;
};

#define RUDY_SSO_MAX 15
/* KI-3 (P1-7 full): concat results at or below this size are materialized
   eagerly (flat); larger results become cons cells. Keeps SSO and small
   strings allocation-flat while accumulation loops go linear. */
#define RUDY_CONS_EAGER_MAX 64

struct ObjString {
    Obj obj;
    int length;
    uint32_t hash;
    char* chars;
    /* KI-3 (P1-7 full): cons-cell (rope) representation. A string produced by
       string+string accumulation may be an immutable two-child node whose
       bytes are materialized lazily by objStringFlattenSlow() on first byte
       access. Flat strings keep chars != NULL; cons cells keep chars == NULL
       (a raw dereference crashes loudly instead of reading garbage). */
    ObjString* consLeft;   /* valid only when isCons */
    ObjString* consRight;  /* valid only when isCons */
    void* cachedGlobalEntry;
    uint32_t cachedGlobalVersion;
    bool isInterned;
    bool isCons;           /* false = flat: chars is the byte buffer */
    char ssoBuffer[16];
};

typedef struct {
    Obj obj;
    ValueArray items;
} ObjList;

typedef struct {
    Value key;
    Value value;
    uint32_t hash;
    bool isOccupied;
    bool isTombstone;
} DictEntry;

typedef struct {
    Obj obj;
    int count;          /* live key-value pairs */
    int used;           /* KI-11 (P2-8): dense slots consumed (live + holes) */
    int capacity;       /* dense entries + indices allocation (power of 2) */
    DictEntry* entries; /* KI-11 (P2-8): DENSE array in insertion order */
    int32_t* indices;   /* KI-11 (P2-8): 0=empty -1=tombstone n=entries[n-1]+1 */
    bool isPyHandle;
    bool isFrozen;        /* CPython 3.15 frozendict: immutable after construction */
    Value defaultFactory; /* collections.defaultdict factory (NONE otherwise) */
    uint8_t dequeState; /* P1-7: memoized _type=="deque" check; 0=unknown 1=no 2=yes */
} ObjDict;

typedef struct {
    Value key;
    uint32_t hash;
    bool isOccupied;
    bool isTombstone;
} SetEntry;

typedef struct {
    Obj obj;
    int count;
    int capacity;
    SetEntry* entries;
} ObjSet;

typedef struct {
    Obj obj;
    double real;
    double imag;
} ObjComplex;

typedef struct {
    Obj obj;
    ValueArray items;
} ObjTuple;

typedef struct {
    Obj obj;
    int length;
    uint8_t* bytes;
} ObjBytes;

typedef struct {
    Obj obj;
    int count;
    int capacity;
    uint8_t* bytes;
} ObjByteArray;

/* Read-only/writable view over a bytes or bytearray buffer. Formats are the
 * native-endian one-byte (B b ? c), two-byte (H h), four-byte (I i L l f),
 * and eight-byte (Q q d) scalar types. `stride` makes step slices views too. */
typedef struct {
    Obj obj;
    Value source;     /* bytes or bytearray (never another memoryview) */
    int64_t start;    /* byte offset inside source */
    int64_t nbytes;   /* visible bytes (count * itemsize) */
    int64_t itemsize; /* element size in bytes */
    int64_t stride;   /* byte distance between elements (step slices) */
    char format;      /* struct-style format character */
    bool readonly;
    bool released;
} ObjMemoryView;


ObjTuple* newTuple(int count);
ObjSet* newSet(void);
bool setSet(ObjSet* set, Value key);
bool setGet(ObjSet* set, Value key);
bool setDelete(ObjSet* set, Value key);

#define MAX_FUNCTION_PARAMS 128

typedef struct {
    Obj obj;
    int arity;
    int minArity;
    int upvalueCount;
    Chunk chunk;
    ObjString* name;
    bool isGenerator;
    /* Builtin dispatch must distinguish .py semantics from legacy .rdy. */
    bool isPythonDialect;
    /* KI-19: false = class-body method (self arrives via slots[0]);
     * true = plain function whose arity includes an explicit self.
     * Dispatch sites prepend the receiver for true when called as
     * a method through an instance. */
    bool includesSelf;
    bool hasVarargs;
    bool hasKwargs;
    Value defaults[MAX_FUNCTION_PARAMS];
    int defaultCount;
    ObjString* paramNames[MAX_FUNCTION_PARAMS];
    int paramNameCount;
    int posOnlyCount;
    /* -1 means legacy parameter binding. Nonnegative indicates where
       lambda keyword-only parameters begin; -1 map index = no default. */
    int kwOnlyStart;
    int16_t defaultForParam[MAX_FUNCTION_PARAMS];
} ObjFunction;

typedef struct ObjUpvalue {
    Obj obj;
    Value* location;
    Value closed;
    struct ObjUpvalue* next;
} ObjUpvalue;

typedef struct ObjModule ObjModule;

typedef struct {
    Obj obj;
    ObjFunction* function;
    ObjUpvalue** upvalues;
    int upvalueCount;
    ObjModule* module;
} ObjClosure;

typedef Value (*NativeFn)(int argCount, Value* args);

typedef struct {
    Obj obj;
    NativeFn function;
    ObjString* name;
    int arity; // -1 for variadic
} ObjNative;

typedef struct {
    Obj obj;
    FILE* handle;
    bool isOpen;
    char* path;
    char* mode;
    char* encoding;
    bool deleteOnClose; /* KI-5: tempfile.NamedTemporaryFile removes on close */
} ObjFile;

typedef struct ObjClass {
    Obj obj;
    ObjString* name;
    Table methods;
    struct ObjClass* superclass; // First superclass (for fast-paths)
    struct ObjClass** bases;     // Direct base classes
    int baseCount;
    struct ObjClass** mro;       // Method Resolution Order (C3 Linearization)
    int mroCount;
    ObjClosure* initializer;
} ObjClass;

#define MAX_INSTANCE_FIELDS 64

typedef struct {
    Obj obj;
    ObjClass* klass;
    Table fields;
    /* P1-4 (hidden-classes-lite): exact-fit heap storage grown on demand.
       Replaces the fixed 64-slot inline blob (~1.6KB per instance) that was
       only ever used up to 4 slots by the define path. */
    ObjString** fieldKeys;
    Value* fieldVals;
    int fieldCount;
    int fieldCap;
} ObjInstance;

typedef struct {
    Obj obj;
    Value receiver;
    ObjClosure* method;
} ObjBoundMethod;

struct ObjModule {
    Obj obj;
    ObjString* name;
    Table globals;
};

/* PEP 810: the import statement binds a deferred proxy.
 * Actual loading is triggered on first attribute access. */
typedef struct {
    Obj obj;
    ObjString* name;
    ObjModule* loaded;
    bool loading;
} ObjLazyModule;

typedef enum {
    AUTOGRAD_NONE,
    AUTOGRAD_ADD,
    AUTOGRAD_SUB,
    AUTOGRAD_MUL,
    AUTOGRAD_DIV,
    AUTOGRAD_MATMUL,
    AUTOGRAD_RELU,
    AUTOGRAD_SIGMOID,
    AUTOGRAD_TANH,
    AUTOGRAD_POW,
    AUTOGRAD_SUM,
    AUTOGRAD_MEAN,
    AUTOGRAD_MSE_LOSS,
    AUTOGRAD_CROSS_ENTROPY,
    AUTOGRAD_EXP,
    AUTOGRAD_LOG,
    AUTOGRAD_SQRT,
    AUTOGRAD_ABS,
    AUTOGRAD_SIN,
    AUTOGRAD_COS,
    AUTOGRAD_NEG,
    AUTOGRAD_SCALAR_ADD,
    AUTOGRAD_SCALAR_SUB,
    AUTOGRAD_SCALAR_MUL,
    AUTOGRAD_SCALAR_DIV,
    AUTOGRAD_GELU,
    AUTOGRAD_LEAKY_RELU,
    AUTOGRAD_BCE_LOSS,
    AUTOGRAD_L1_LOSS,
    AUTOGRAD_EMBEDDING,
    AUTOGRAD_LAYERNORM,
    AUTOGRAD_RMSNORM,
    AUTOGRAD_CONV2D,
    AUTOGRAD_MAXPOOL2D,
    AUTOGRAD_ATTENTION,
    AUTOGRAD_TRANSPOSE,
    AUTOGRAD_SOFTMAX,
    AUTOGRAD_RESHAPE,
    AUTOGRAD_TERNARY_STE,
    AUTOGRAD_SMOOTH_L1_LOSS,
    AUTOGRAD_KL_DIV_LOSS,
    AUTOGRAD_NLL_LOSS
} AutogradOp;

typedef struct ObjTensor {
    Obj obj;
    int ndim;
    int64_t* shape;
    int64_t* strides;
    int64_t totalElements;
    double* data;
    bool onGpu;
    void* gpuPointer;   // Host quantized buffer (RMDL) or FP64 device mirror
    void* gpuDevice;    // CUDA device pointer for RMDL Q4_0/Q8_0 weights (NULL = on CPU)
    bool requiresGrad;
    struct ObjTensor* grad;
    AutogradOp op;
    struct ObjTensor* prev1;
    struct ObjTensor* prev2;
    struct ObjTensor* prev3;
    double scalarParam;
    int intParam1;
    int intParam2;
    int intParam3;
} ObjTensor;

typedef struct {
    Obj obj;
    ObjClosure* closure;
    int ipOffset;
    Value* frameSlots;
    int slotCount;
    bool isCompleted;
} ObjGenerator;

/* Native lazy iterator: GC owns the underlying source references.
 * COLLECTION tracks its own cursor; ENUMERATE and ZIP wrap child iterators.
 * Never infer exhaustion from None, which is a legal yielded value. */
typedef enum {
    RUDY_ITER_COLLECTION,
    RUDY_ITER_ENUMERATE,
    RUDY_ITER_ZIP,
    RUDY_ITER_MAP,
    RUDY_ITER_FILTER
} RudyIteratorKind;

typedef struct {
    Obj obj;
    RudyIteratorKind kind;
    ValueArray sources;
    int64_t cursor;
    int64_t ordinal;
    bool completed;
} ObjIterator;

typedef struct {
    Obj obj;
    ObjString* name;
} ObjSentinel;

/* PEP 695 type alias: value is resolved lazily on __value__ access.
 * This subset does not yet support generic type parameters or annotation
 * scopes, but forward refs and once-only thunk caching are native. */
typedef struct {
    Obj obj;
    ObjString* name;
    Value resolver;
    Value cached;
    bool evaluated;
    bool evaluating;
} ObjTypeAlias;

typedef struct {
    Obj obj;
    void* handle;
    char* path;
} ObjFfiLib;

typedef struct {
    Obj obj;
    void* funcPtr;
    char* name;
    char* returnType;
    ObjList* argTypes;
} ObjFfiFunc;

typedef struct {
    Obj obj;
    char* path;
    bool isOpen;
    /* Non-NULL when the handle is backed by the runtime-loaded native SQLite
     * library; NULL means the in-memory SQL subset simulation. */
    void* nativeDb;
    Table tables;
} ObjSqliteDb;

typedef struct {
    Obj obj;
    void* handle;
    Value target;
    Value args;
    bool isAlive;
} ObjThread;

typedef struct {
    Obj obj;
    void* mutex;
    bool isLocked;
} ObjLock;

typedef struct {
    Obj obj;
    Value getter;
    Value setter;
    Value deleter;
} ObjProperty;

static inline bool isObjType(Value value, ObjType type) {
    return IS_OBJ(value) && AS_OBJ(value)->type == type;
}

#define OBJ_TYPE(value)          (AS_OBJ(value)->type)

#define IS_STRING(value)         isObjType(value, OBJ_STRING)
#define IS_LIST(value)           isObjType(value, OBJ_LIST)
#define IS_DICT(value)           isObjType(value, OBJ_DICT)
#define IS_TUPLE(value)          isObjType(value, OBJ_TUPLE)
#define IS_SET(value)            isObjType(value, OBJ_SET)
#define IS_BYTES(value)          isObjType(value, OBJ_BYTES)
#define IS_BYTEARRAY(value)      isObjType(value, OBJ_BYTEARRAY)
#define IS_MEMORYVIEW(value)     isObjType(value, OBJ_MEMORYVIEW)
#define IS_COMPLEX(value)        isObjType(value, OBJ_COMPLEX)
#define IS_FUNCTION(value)       isObjType(value, OBJ_FUNCTION)
#define IS_CLOSURE(value)        isObjType(value, OBJ_CLOSURE)
#define IS_UPVALUE(value)        isObjType(value, OBJ_UPVALUE)
#define IS_NATIVE(value)         isObjType(value, OBJ_NATIVE)
#define IS_FILE(value)           isObjType(value, OBJ_FILE)
#define IS_CLASS(value)          isObjType(value, OBJ_CLASS)
#define IS_INSTANCE(value)       isObjType(value, OBJ_INSTANCE)
#define IS_BOUND_METHOD(value)   isObjType(value, OBJ_BOUND_METHOD)
#define IS_MODULE(value)         isObjType(value, OBJ_MODULE)
#define IS_TENSOR(value)         isObjType(value, OBJ_TENSOR)
#define IS_GENERATOR(value)      isObjType(value, OBJ_GENERATOR)
#define IS_ITERATOR(value)       isObjType(value, OBJ_ITERATOR)
#define IS_SENTINEL(value)       isObjType(value, OBJ_SENTINEL)
#define IS_TYPE_ALIAS(value)     isObjType(value, OBJ_TYPE_ALIAS)
#define IS_LAZY_MODULE(value)    isObjType(value, OBJ_LAZY_MODULE)
#define IS_FFI_LIB(value)        isObjType(value, OBJ_FFI_LIB)
#define IS_FFI_FUNC(value)       isObjType(value, OBJ_FFI_FUNC)
#define IS_SQLITE_DB(value)      isObjType(value, OBJ_SQLITE_DB)
#define IS_THREAD(value)         isObjType(value, OBJ_THREAD)
#define IS_LOCK(value)           isObjType(value, OBJ_LOCK)
#define IS_ENUM(value)           isObjType(value, OBJ_ENUM)
#define IS_GGUF_MODEL(value)     isObjType(value, OBJ_GGUF_MODEL)
#define IS_BIGINT(value)         isObjType(value, OBJ_BIGINT)
#define AS_BIGINT(value)         ((ObjBigInt*)AS_OBJ(value))

#define AS_STRING(value)         ((ObjString*)AS_OBJ(value))
/* KI-3 (P1-7 full): AS_CSTRING materializes cons cells on demand; for flat
   strings it compiles to the same field load as before. */
ObjString* objStringFlattenSlow(ObjString* string);
static inline ObjString* objStringFlatten(ObjString* string) {
    return string->isCons ? objStringFlattenSlow(string) : string;
}
static inline char* objStringChars(ObjString* string) {
    return string->isCons ? objStringFlattenSlow(string)->chars : string->chars;
}
#define AS_CSTRING(value)        (objStringFlatten(AS_STRING(value))->chars)
#define AS_LIST(value)           ((ObjList*)AS_OBJ(value))
#define AS_DICT(value)           ((ObjDict*)AS_OBJ(value))
#define AS_TUPLE(value)          ((ObjTuple*)AS_OBJ(value))
#define AS_SET(value)            ((ObjSet*)AS_OBJ(value))
#define AS_BYTES(value)          ((ObjBytes*)AS_OBJ(value))
#define AS_BYTEARRAY(value)      ((ObjByteArray*)AS_OBJ(value))
#define AS_MEMORYVIEW(value)     ((ObjMemoryView*)AS_OBJ(value))
#define AS_CBYTES(value)         (((ObjBytes*)AS_OBJ(value))->bytes)
#define AS_CBYTEARRAY(value)     (((ObjByteArray*)AS_OBJ(value))->bytes)
#define AS_COMPLEX(value)        ((ObjComplex*)AS_OBJ(value))
#define AS_FUNCTION(value)       ((ObjFunction*)AS_OBJ(value))
#define AS_CLOSURE(value)        ((ObjClosure*)AS_OBJ(value))
#define AS_UPVALUE(value)        ((ObjUpvalue*)AS_OBJ(value))
#define AS_NATIVE(value)         ((ObjNative*)AS_OBJ(value))
#define AS_FILE(value)           ((ObjFile*)AS_OBJ(value))
#define AS_CLASS(value)          ((ObjClass*)AS_OBJ(value))
#define AS_INSTANCE(value)       ((ObjInstance*)AS_OBJ(value))
#define AS_BOUND_METHOD(value)   ((ObjBoundMethod*)AS_OBJ(value))
#define AS_MODULE(value)         ((ObjModule*)AS_OBJ(value))
#define AS_TENSOR(value)         ((ObjTensor*)AS_OBJ(value))
#define AS_GENERATOR(value)      ((ObjGenerator*)AS_OBJ(value))
#define AS_ITERATOR(value)       ((ObjIterator*)AS_OBJ(value))
#define AS_SENTINEL(value)       ((ObjSentinel*)AS_OBJ(value))
#define AS_TYPE_ALIAS(value)     ((ObjTypeAlias*)AS_OBJ(value))
#define AS_LAZY_MODULE(value)    ((ObjLazyModule*)AS_OBJ(value))
#define AS_FFI_LIB(value)        ((ObjFfiLib*)AS_OBJ(value))
#define AS_FFI_FUNC(value)       ((ObjFfiFunc*)AS_OBJ(value))
#define AS_SQLITE_DB(value)      ((ObjSqliteDb*)AS_OBJ(value))
#define AS_THREAD(value)         ((ObjThread*)AS_OBJ(value))
#define AS_LOCK(value)           ((ObjLock*)AS_OBJ(value))
#define AS_ENUM(value)           ((ObjEnum*)AS_OBJ(value))
#define AS_GGUF_MODEL(value)     ((struct ObjGGUFModel*)AS_OBJ(value))

Obj* allocateObject(size_t size, ObjType type);
#define ALLOCATE_OBJ(type, objectType) \
    ((type*)allocateObject(sizeof(type), objectType))

ObjString* copyString(const char* chars, int length);
ObjString* newConsString(ObjString* left, ObjString* right); /* KI-3 (P1-7 full) */
ObjString* takeString(char* chars, int length);
ObjString* copyDynamicString(const char* chars, int length);
ObjString* takeDynamicString(char* chars, int length);
/* P1-7: lazily compute and cache a string's hash (dynamic strings start at 0). */
uint32_t objStringHash(ObjString* string);
uint32_t hashString(const char* key, int length);

static inline ObjString* copyCString(const char* chars) {
    if (!chars) return NULL;
    return copyString(chars, (int)strlen(chars));
}

uint32_t hashObjectComplex(Obj* obj);
uint32_t bigIntHash(ObjBigInt* bi);

static inline uint32_t hashValue(Value value) {
    if (value.type == VAL_OBJ) {
        Obj* obj = value.as.obj;
        if (obj != NULL) {
            if (obj->type == OBJ_BIGINT) {
                return bigIntHash((ObjBigInt*)obj);
            } else if (obj->type == OBJ_STRING) {
                /* P1-7 follow-up: dynamic strings hash lazily; hashValue must
                   resolve on first use or every dict/set probe degenerates to
                   index 0 with hash 0 (O(n) per lookup - see KI-1 session log). */
                ObjString* s = (ObjString*)obj;
                /* KI-3 (P1-7 full): cons cells have chars == NULL until
                   flattened; route through the flatten-aware accessor so
                   hashing a rope materializes it instead of dereferencing
                   NULL (this exact bug: dict insert with a cons key). */
                if (s->hash == 0) s->hash = hashString(objStringChars(s), s->length);
                return s->hash;
            } else if (obj->type == OBJ_LIST) {
                ObjList* list = (ObjList*)obj;
                uint32_t hash = 2166136261u;
                for (int i = 0; i < list->items.count; i++) {
                    hash ^= hashValue(list->items.values[i]);
                    hash *= 16777619u;
                }
                return hash;
            }
            return hashObjectComplex(obj);
        }
        uintptr_t ptr = (uintptr_t)obj;
        return (uint32_t)(ptr ^ (ptr >> 16));
    }
    if (value.type == VAL_INT) {
        uint64_t v = (uint64_t)value.as.integer;
        return (uint32_t)(v ^ (v >> 32));
    }
    if (value.type == VAL_FLOAT) {
        double d = value.as.number;
        if (floor(d) == d && d >= (double)INT64_MIN && d <= (double)INT64_MAX) {
            uint64_t v = (uint64_t)(int64_t)d;
            return (uint32_t)(v ^ (v >> 32));
        }
        union { double d; uint64_t u; } u;
        u.d = d;
        return (uint32_t)(u.u ^ (u.u >> 32));
    }
    if (value.type == VAL_BOOL) {
        return value.as.boolean ? 1 : 0;
    }
    return 0;
}

ObjBytes* allocateBytes(const uint8_t* bytes, int length);
ObjMemoryView* allocateMemoryView(Value source, int64_t start, int64_t nbytes, char format);
ObjByteArray* allocateByteArray(int capacity);
ObjComplex* allocateComplex(double real, double imag);
ObjList* newList(void);
ObjTuple* newTuple(int count);
ObjSet* newSet(void);
void listAppend(ObjList* list, Value value);
bool listPop(ObjList* list, Value* outValue);
bool listInsert(ObjList* list, int index, Value value);
bool listRemove(ObjList* list, int index, Value* outValue);

ObjDict* newDict(void);
bool dictSet(ObjDict* dict, Value key, Value value);
bool dictGet(ObjDict* dict, Value key, Value* outValue);
bool dictGetByCString(ObjDict* dict, const char* strKey, Value* outValue);
bool dictSetByCString(ObjDict* dict, const char* strKey, Value value);
bool dictDelete(ObjDict* dict, Value key);

bool setSet(ObjSet* set, Value key);
bool setGet(ObjSet* set, Value key);
bool setDelete(ObjSet* set, Value key);

ObjFunction* newFunction(void);
ObjClosure* newClosure(ObjFunction* function);
ObjUpvalue* newUpvalue(Value* slot);
ObjNative* newNative(NativeFn function, const char* name, int arity);
ObjFile* newFile(FILE* handle, const char* path, const char* mode);

ObjClass* newClass(ObjString* name);
ObjInstance* newInstance(ObjClass* klass);
/* P1-4: define one field, growing the exact-fit storage as needed; returns
   false when the inline layout is exhausted (caller falls back to the
   instance->fields table, i.e. dictionary mode). */
bool instanceDefineField(ObjInstance* inst, ObjString* name, Value value);
ObjBoundMethod* newBoundMethod(Value receiver, ObjClosure* method);
ObjModule* newModule(ObjString* name);

// Tensor Object
ObjTensor* newTensor(int ndim, const int64_t* shape);
ObjTensor* newQuantizedTensor(int ndim, const int64_t* shape, uint32_t quantFlags, float scale, void* rawBytes, int ownData);
ObjTensor* tensorZeros(int ndim, const int64_t* shape);
ObjTensor* tensorZerosGpu(int ndim, const int64_t* shape);
ObjTensor* tensorOnes(int ndim, const int64_t* shape);
ObjTensor* tensorRandn(int ndim, const int64_t* shape);
ObjTensor* tensorRand(int ndim, const int64_t* shape);
ObjTensor* tensorArange(double start, double end, double step);
ObjTensor* tensorLinspace(double start, double end, int64_t steps);
ObjTensor* tensorEye(int64_t n);
ObjTensor* tensorFull(int ndim, const int64_t* shape, double fillVal);
ObjTensor* tensorFromList(ObjList* list);
ObjTensor* tensorMatmul(ObjTensor* a, ObjTensor* b);
ObjTensor* tensorAdd(ObjTensor* a, ObjTensor* b);
ObjTensor* tensorSubtract(ObjTensor* a, ObjTensor* b);
ObjTensor* tensorMultiply(ObjTensor* a, ObjTensor* b);
ObjTensor* tensorDivide(ObjTensor* a, ObjTensor* b);
ObjTensor* tensorTranspose(ObjTensor* a);
ObjTensor* tensorClone(ObjTensor* t);
ObjTensor* tensorDetach(ObjTensor* t);
ObjTensor* tensorClamp(ObjTensor* t, double minVal, double maxVal);
ObjTensor* tensorReshape(ObjTensor* t, int ndim, const int64_t* shape);
ObjTensor* tensorFlatten(ObjTensor* t, int startDim);
ObjTensor* tensorSqueeze(ObjTensor* t, int dim);
ObjTensor* tensorUnsqueeze(ObjTensor* t, int dim);
ObjTensor* tensorToGpu(ObjTensor* t);
ObjTensor* tensorToCpu(ObjTensor* t);
ObjTensor* tensorRelu(ObjTensor* t);
ObjTensor* tensorSigmoid(ObjTensor* t);
double tensorSum(ObjTensor* a);
double tensorMean(ObjTensor* a);
double tensorMax(ObjTensor* a);
double tensorMin(ObjTensor* a);
double tensorNorm(ObjTensor* a, double p);

// Generator & FFI Objects
ObjGenerator* newGenerator(ObjClosure* closure);
ObjIterator* newIterator(RudyIteratorKind kind);
ObjSentinel* newSentinel(ObjString* name);
ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver);
ObjLazyModule* newLazyModule(ObjString* name);
ObjFfiLib* newFfiLib(void* handle, const char* path);
ObjFfiFunc* newFfiFunc(void* funcPtr, const char* name, const char* returnType, ObjList* argTypes);

// SQLite, Thread, Lock, Actor & Task Objects
typedef struct {
    Obj obj;
    int actorId;
    Value target;
    Value args;
    ValueArray inbox;
    int head; // O(1) Ring-buffer read index
    int tail; // O(1) Ring-buffer write index
    bool isRunning;
    void* handle;
    void* mutex;
} ObjActor;

typedef struct {
    Obj obj;
    Value target;
    Value args;
    Value result;
    bool isDone;
} ObjTask;

typedef struct {
    Obj obj;
    ObjString* name;
    int fieldCount;
    ObjString** fieldNames;
} ObjRecordDef;

typedef struct {
    Obj obj;
    ObjRecordDef* def;
    int fieldCount;
    Value* fields;
} ObjRecord;

typedef struct {
    Obj obj;
    int capacity;
    ValueArray items;
    bool isClosed;
} ObjChannel;

typedef struct {
    Obj obj;
    int size;
    Value workerFn;
    bool isClosed;
} ObjActorPool;

typedef struct {
    Obj obj;
    ObjString* name;
    Table values;
} ObjEnum;

typedef struct {
    Obj obj;
    ObjString* strategy;
    ValueArray supervisedActors;
    ValueArray restartCounts;
} ObjSupervisor;

typedef struct {
    Obj obj;
    int capacity;
    int head;
    int tail;
    int count;
    Value* buffer;
} ObjRingBuffer;

typedef struct {
    Obj obj;
    int numRows;
    int numCols;
    ObjString** colNames;
    ValueArray* columns;
} ObjDataFrame;

typedef struct {
    Obj obj;
    ObjString* projectDir;
    bool isRunning;
    int pid;
    Table channels;
    void* embedderHandle;
} ObjFlutterEngine;

typedef struct {
    Obj obj;
    ObjString* host;
    int port;
    bool isRunning;
    ValueArray inMessages;
} ObjWebSocketServer;

typedef struct {
    Obj obj;
    ObjString* title;
    int width;
    int height;
    bool isOpen;
    ValueArray drawCommands;
} ObjGuiWindow;

typedef struct ObjLlamaModel {
    Obj obj;
    ObjString* path;
    int nGpuLayers;
    int64_t vocabSize;
    int64_t contextLength;
    int64_t embeddingLength;
    int64_t layerCount;
    int64_t headCount;
    void* nativeModel;
    void* nativeVocab;
    bool isClosed;
    ObjList* vocabulary;
    void* fallbackModel;
    /* Optional Rudy edge scheduler capability/inventory bridge. The stock
     * llama ABI does not expose model tensors, so this remains fail-closed
     * unless an ABI-matched Rudy llama extension is present. */
    void* schedulerBridge;
} ObjLlamaModel;

typedef struct ObjLlamaContext {
    Obj obj;
    ObjLlamaModel* model;
    int nCtx;
    int nBatch;
    int nThreads;
    double temperature;
    double topP;
    int topK;
    double minP;
    double repeatPenalty;
    void* nativeContext;
    void* nativeSampler;
    bool isClosed;
    int totalTokensGenerated;
    double lastEvalLatencyMs;
    double lastSampleLatencyMs;
    int32_t* prevPromptTokens;
    int nPrevPrompt;
    int prevPromptCap;
} ObjLlamaContext;

#define IS_ACTOR(value)            isObjType(value, OBJ_ACTOR)
#define AS_ACTOR(value)            ((ObjActor*)AS_OBJ(value))
#define IS_TASK(value)             isObjType(value, OBJ_TASK)
#define AS_TASK(value)             ((ObjTask*)AS_OBJ(value))
#define IS_RECORD_DEF(value)       isObjType(value, OBJ_RECORD_DEF)
#define AS_RECORD_DEF(value)       ((ObjRecordDef*)AS_OBJ(value))
#define IS_RECORD(value)           isObjType(value, OBJ_RECORD)
#define AS_RECORD(value)           ((ObjRecord*)AS_OBJ(value))
#define IS_CHANNEL(value)          isObjType(value, OBJ_CHANNEL)
#define AS_CHANNEL(value)          ((ObjChannel*)AS_OBJ(value))
#define IS_ACTOR_POOL(value)       isObjType(value, OBJ_ACTOR_POOL)
#define AS_ACTOR_POOL(value)       ((ObjActorPool*)AS_OBJ(value))
#define IS_ENUM(value)             isObjType(value, OBJ_ENUM)
#define AS_ENUM(value)             ((ObjEnum*)AS_OBJ(value))
#define IS_SUPERVISOR(value)       isObjType(value, OBJ_SUPERVISOR)
#define AS_SUPERVISOR(value)       ((ObjSupervisor*)AS_OBJ(value))
#define IS_RING_BUFFER(value)      isObjType(value, OBJ_RING_BUFFER)
#define AS_RING_BUFFER(value)      ((ObjRingBuffer*)AS_OBJ(value))
#define IS_DATAFRAME(value)        isObjType(value, OBJ_DATAFRAME)
#define AS_DATAFRAME(value)        ((ObjDataFrame*)AS_OBJ(value))
#define IS_FLUTTER_ENGINE(value)   isObjType(value, OBJ_FLUTTER_ENGINE)
#define AS_FLUTTER_ENGINE(value)   ((ObjFlutterEngine*)AS_OBJ(value))
#define IS_WEBSOCKET_SERVER(value) isObjType(value, OBJ_WEBSOCKET_SERVER)
#define AS_WEBSOCKET_SERVER(value) ((ObjWebSocketServer*)AS_OBJ(value))
#define IS_GUI_WINDOW(value)       isObjType(value, OBJ_GUI_WINDOW)
#define AS_GUI_WINDOW(value)       ((ObjGuiWindow*)AS_OBJ(value))
#define IS_LLAMA_MODEL(value)      isObjType(value, OBJ_LLAMA_MODEL)
#define AS_LLAMA_MODEL(value)      ((ObjLlamaModel*)AS_OBJ(value))
#define IS_LLAMA_CONTEXT(value)    isObjType(value, OBJ_LLAMA_CONTEXT)
#define AS_LLAMA_CONTEXT(value)    ((ObjLlamaContext*)AS_OBJ(value))
#define IS_PROPERTY(value)         isObjType(value, OBJ_PROPERTY)
#define AS_PROPERTY(value)         ((ObjProperty*)AS_OBJ(value))

typedef struct {
    Obj obj;
    ObjString* string;
    int groupCount;
    ObjString** groups;
    int* starts;
    int* ends;
} ObjRegexMatch;

#define IS_REGEX_MATCH(value)      isObjType(value, OBJ_REGEX_MATCH)
#define AS_REGEX_MATCH(value)      ((ObjRegexMatch*)AS_OBJ(value))

typedef struct {
    char name[64];
    char shortFlag[8];
    char longFlag[64];
    char help[128];
    char action[32];
    char typeName[16];
    Value defaultVal;
    bool required;
    bool isPositional;
    ObjList* choices;
    char nargs[8];
} ArgDef;

typedef struct {
    Obj obj;
    ObjString* prog;
    ObjString* description;
    ObjString* epilog;
    ArgDef* args;
    int argCount;
    int argCapacity;
} ObjArgParser;

#define IS_ARG_PARSER(value)       isObjType(value, OBJ_ARG_PARSER)
#define AS_ARG_PARSER(value)       ((ObjArgParser*)AS_OBJ(value))

ObjProperty* newProperty(Value getter, Value setter, Value deleter);
ObjRegexMatch* newRegexMatch(ObjString* string, int groupCount);
ObjArgParser* newArgParser(ObjString* prog, ObjString* description, ObjString* epilog);

ObjSqliteDb* newSqliteDb(const char* path);
ObjThread* newThread(Value target, Value args);
ObjLock* newLock(void);
ObjActor* newActor(int actorId, Value target, Value args);
ObjTask* newTask(Value target, Value args);
ObjRecordDef* newRecordDef(ObjString* name, int fieldCount, ObjString** fieldNames);
ObjRecord* newRecord(ObjRecordDef* def);
ObjChannel* newChannel(int capacity);
ObjActorPool* newActorPool(int size, Value workerFn);
ObjEnum* newEnum(ObjString* name);
ObjSupervisor* newSupervisor(ObjString* strategy);
ObjRingBuffer* newRingBuffer(int capacity);
ObjDataFrame* newDataFrame(int numRows, int numCols, ObjString** colNames, ValueArray* columns);
ObjFlutterEngine* newFlutterEngine(ObjString* projectDir);
ObjWebSocketServer* newWebSocketServer(ObjString* host, int port);
ObjGuiWindow* newGuiWindow(ObjString* title, int width, int height);

void printObject(Value value);
char* objectToStringAlloc(Value value);

#endif // RUDY_OBJECT_H
