#ifndef RUDY_VALUE_H
#define RUDY_VALUE_H

#include "rudy/common.h"

typedef struct Obj Obj;
typedef struct ObjString ObjString;

typedef enum {
    VAL_NONE,
    VAL_BOOL,
    VAL_INT,
    VAL_FLOAT,
    VAL_OBJ
} ValueType;

typedef struct {
    ValueType type;
    union {
        bool boolean;
        int64_t integer;
        double number;
        Obj* obj;
    } as;
} Value;

#define IS_NONE(value)    ((value).type == VAL_NONE)
#define IS_BOOL(value)    ((value).type == VAL_BOOL)
#define IS_INT(value)     ((value).type == VAL_INT)
#define IS_FLOAT(value)   ((value).type == VAL_FLOAT)
#define IS_NUMBER(value)  (IS_INT(value) || IS_FLOAT(value))
#define IS_OBJ(value)     ((value).type == VAL_OBJ)

#define AS_BOOL(value)    ((value).as.boolean)
#define AS_INT(value)     ((value).as.integer)
#define AS_FLOAT(value)   ((value).as.number)
#define AS_NUMBER(value)  (IS_INT(value) ? (double)(value).as.integer : (value).as.number)
#define AS_OBJ(value)     ((value).as.obj)

#define NONE_VAL          ((Value){VAL_NONE, {.integer = 0}})
#define NIL_VAL           NONE_VAL
#define BOOL_VAL(val)     ((Value){VAL_BOOL, {.boolean = val}})
#define TRUE_VAL          BOOL_VAL(true)
#define FALSE_VAL         BOOL_VAL(false)
#define INT_VAL(val)      ((Value){VAL_INT, {.integer = (int64_t)(val)}})
#define FLOAT_VAL(val)    ((Value){VAL_FLOAT, {.number = (double)(val)}})
#define NUMBER_VAL(val)   FLOAT_VAL(val)
#define OBJ_VAL(object)   ((Value){VAL_OBJ, {.obj = (Obj*)(object)}})

typedef struct {
    int capacity;
    int count;
    Value* values;
} ValueArray;

void initValueArray(ValueArray* array);
void writeValueArray(ValueArray* array, Value value);
void freeValueArray(ValueArray* array);

bool valuesEqual(Value a, Value b);
bool isTruthy(Value value);
void printValue(Value value);
char* valueToStringAlloc(Value value);

static inline int fastIntToStr(int64_t val, char* buf) {
    if (val == 0) {
        buf[0] = '0';
        buf[1] = '\0';
        return 1;
    }
    char temp[32];
    int p = 0;
    bool neg = val < 0;
    uint64_t u = neg ? (uint64_t)(-val) : (uint64_t)val;
    while (u > 0) {
        temp[p++] = (char)('0' + (u % 10));
        u /= 10;
    }
    int len = 0;
    if (neg) buf[len++] = '-';
    while (p > 0) {
        buf[len++] = temp[--p];
    }
    buf[len] = '\0';
    return len;
}

#endif // RUDY_VALUE_H
