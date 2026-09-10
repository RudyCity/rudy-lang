#include "rudy/core/value.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"

void initValueArray(ValueArray* array) {
    array->values = NULL;
    array->capacity = 0;
    array->count = 0;
}

void writeValueArray(ValueArray* array, Value value) {
    if (array->capacity < array->count + 1) {
        int oldCapacity = array->capacity;
        array->capacity = GROW_CAPACITY(oldCapacity);
        array->values = GROW_ARRAY(Value, array->values, oldCapacity, array->capacity);
    }
    array->values[array->count] = value;
    array->count++;
}

void freeValueArray(ValueArray* array) {
    FREE_ARRAY(Value, array->values, array->capacity);
    initValueArray(array);
}

bool valuesEqual(Value a, Value b) {
    if (a.type != b.type) {
        // Allow cross int-float comparison like Python: 2 == 2.0
        if (IS_NUMBER(a) && IS_NUMBER(b)) {
            return AS_NUMBER(a) == AS_NUMBER(b);
        }
        return false;
    }

    switch (a.type) {
        case VAL_NONE: return true;
        case VAL_BOOL: return AS_BOOL(a) == AS_BOOL(b);
        case VAL_INT: return AS_INT(a) == AS_INT(b);
        case VAL_FLOAT: return AS_FLOAT(a) == AS_FLOAT(b);
        case VAL_OBJ: {
            Obj* objA = AS_OBJ(a);
            Obj* objB = AS_OBJ(b);
            if (objA == objB) return true;
            if (objA->type != objB->type) return false;

            if (objA->type == OBJ_STRING) {
                ObjString* strA = (ObjString*)objA;
                ObjString* strB = (ObjString*)objB;
                if (strA == strB) return true;
                if (strA->length != strB->length || strA->hash != strB->hash) return false;
                return memcmp(strA->chars, strB->chars, strA->length) == 0;
            }

            if (objA->type == OBJ_LIST) {
                ObjList* listA = (ObjList*)objA;
                ObjList* listB = (ObjList*)objB;
                if (listA->items.count != listB->items.count) return false;
                for (int i = 0; i < listA->items.count; i++) {
                    if (!valuesEqual(listA->items.values[i], listB->items.values[i])) {
                        return false;
                    }
                }
                return true;
            }

            if (objA->type == OBJ_DICT) {
                ObjDict* dictA = (ObjDict*)objA;
                ObjDict* dictB = (ObjDict*)objB;
                if (dictA->count != dictB->count) return false;
                for (int i = 0; i < dictA->capacity; i++) {
                    if (dictA->entries[i].isOccupied && !dictA->entries[i].isTombstone) {
                        Value valB;
                        if (!dictGet(dictB, dictA->entries[i].key, &valB)) return false;
                        if (!valuesEqual(dictA->entries[i].value, valB)) return false;
                    }
                }
                return true;
            }

            return false;
        }
        default: return false;
    }
}

bool isTruthy(Value value) {
    switch (value.type) {
        case VAL_NONE: return false;
        case VAL_BOOL: return AS_BOOL(value);
        case VAL_INT: return AS_INT(value) != 0;
        case VAL_FLOAT: return AS_FLOAT(value) != 0.0;
        case VAL_OBJ: {
            Obj* obj = AS_OBJ(value);
            if (obj->type == OBJ_STRING) {
                return ((ObjString*)obj)->length > 0;
            }
            if (obj->type == OBJ_LIST) {
                return ((ObjList*)obj)->items.count > 0;
            }
            if (obj->type == OBJ_DICT) {
                return ((ObjDict*)obj)->count > 0;
            }
            return true;
        }
        default: return true;
    }
}

void printValue(Value value) {
    switch (value.type) {
        case VAL_NONE:
            printf("None");
            break;
        case VAL_BOOL:
            printf(AS_BOOL(value) ? "True" : "False");
            break;
        case VAL_INT:
            printf("%lld", (long long)AS_INT(value));
            break;
        case VAL_FLOAT: {
            double num = AS_FLOAT(value);
            char buffer[64];
            snprintf(buffer, sizeof(buffer), "%.14g", num);
            // If there is no decimal point or exponent, append .0
            if (strchr(buffer, '.') == NULL && strchr(buffer, 'e') == NULL && strchr(buffer, 'E') == NULL) {
                strcat(buffer, ".0");
            }
            printf("%s", buffer);
            break;
        }
        case VAL_OBJ:
            printObject(value);
            break;
    }
}

char* valueToStringAlloc(Value value) {
    char buffer[128];
    switch (value.type) {
        case VAL_NONE: {
            char* str = (char*)malloc(5);
            strcpy(str, "None");
            return str;
        }
        case VAL_BOOL: {
            const char* b = AS_BOOL(value) ? "True" : "False";
            char* str = (char*)malloc(strlen(b) + 1);
            strcpy(str, b);
            return str;
        }
        case VAL_INT: {
            snprintf(buffer, sizeof(buffer), "%lld", (long long)AS_INT(value));
            char* str = (char*)malloc(strlen(buffer) + 1);
            strcpy(str, buffer);
            return str;
        }
        case VAL_FLOAT: {
            double num = AS_FLOAT(value);
            snprintf(buffer, sizeof(buffer), "%.14g", num);
            if (strchr(buffer, '.') == NULL && strchr(buffer, 'e') == NULL && strchr(buffer, 'E') == NULL) {
                strcat(buffer, ".0");
            }
            char* str = (char*)malloc(strlen(buffer) + 1);
            strcpy(str, buffer);
            return str;
        }
        case VAL_OBJ:
            return objectToStringAlloc(value);
        default: {
            char* str = (char*)malloc(8);
            strcpy(str, "<value>");
            return str;
        }
    }
}
