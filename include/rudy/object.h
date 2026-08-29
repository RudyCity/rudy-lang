#ifndef RUDY_OBJECT_H
#define RUDY_OBJECT_H

#include "rudy/common.h"
#include "rudy/chunk.h"
#include "rudy/value.h"

typedef enum {
    OBJ_STRING,
    OBJ_LIST,
    OBJ_DICT,
    OBJ_FUNCTION,
    OBJ_CLOSURE,
    OBJ_UPVALUE,
    OBJ_NATIVE,
    OBJ_FILE
} ObjType;

struct Obj {
    ObjType type;
    bool isMarked;
    struct Obj* next;
};

struct ObjString {
    Obj obj;
    int length;
    uint32_t hash;
    char* chars;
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
    int count;
    int capacity;
    DictEntry* entries;
} ObjDict;

typedef struct {
    Obj obj;
    int arity;
    int upvalueCount;
    Chunk chunk;
    ObjString* name;
} ObjFunction;

typedef struct ObjUpvalue {
    Obj obj;
    Value* location;
    Value closed;
    struct ObjUpvalue* next;
} ObjUpvalue;

typedef struct {
    Obj obj;
    ObjFunction* function;
    ObjUpvalue** upvalues;
    int upvalueCount;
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
} ObjFile;

static inline bool isObjType(Value value, ObjType type) {
    return IS_OBJ(value) && AS_OBJ(value)->type == type;
}

#define OBJ_TYPE(value)       (AS_OBJ(value)->type)

#define IS_STRING(value)      isObjType(value, OBJ_STRING)
#define IS_LIST(value)        isObjType(value, OBJ_LIST)
#define IS_DICT(value)        isObjType(value, OBJ_DICT)
#define IS_FUNCTION(value)    isObjType(value, OBJ_FUNCTION)
#define IS_CLOSURE(value)     isObjType(value, OBJ_CLOSURE)
#define IS_UPVALUE(value)     isObjType(value, OBJ_UPVALUE)
#define IS_NATIVE(value)      isObjType(value, OBJ_NATIVE)
#define IS_FILE(value)        isObjType(value, OBJ_FILE)

#define AS_STRING(value)      ((ObjString*)AS_OBJ(value))
#define AS_CSTRING(value)     (((ObjString*)AS_OBJ(value))->chars)
#define AS_LIST(value)        ((ObjList*)AS_OBJ(value))
#define AS_DICT(value)        ((ObjDict*)AS_OBJ(value))
#define AS_FUNCTION(value)    ((ObjFunction*)AS_OBJ(value))
#define AS_CLOSURE(value)     ((ObjClosure*)AS_OBJ(value))
#define AS_UPVALUE(value)     ((ObjUpvalue*)AS_OBJ(value))
#define AS_NATIVE(value)      ((ObjNative*)AS_OBJ(value))
#define AS_FILE(value)        ((ObjFile*)AS_OBJ(value))

ObjString* copyString(const char* chars, int length);
ObjString* takeString(char* chars, int length);
uint32_t hashString(const char* key, int length);
uint32_t hashValue(Value value);

ObjList* newList(void);
void listAppend(ObjList* list, Value value);
bool listPop(ObjList* list, Value* outValue);
bool listInsert(ObjList* list, int index, Value value);
bool listRemove(ObjList* list, int index, Value* outValue);

ObjDict* newDict(void);
bool dictSet(ObjDict* dict, Value key, Value value);
bool dictGet(ObjDict* dict, Value key, Value* outValue);
bool dictDelete(ObjDict* dict, Value key);

ObjFunction* newFunction(void);
ObjClosure* newClosure(ObjFunction* function);
ObjUpvalue* newUpvalue(Value* slot);
ObjNative* newNative(NativeFn function, const char* name, int arity);
ObjFile* newFile(FILE* handle, const char* path, const char* mode);

void printObject(Value value);
char* objectToStringAlloc(Value value);

#endif // RUDY_OBJECT_H
