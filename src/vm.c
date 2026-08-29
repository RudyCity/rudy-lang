#include "rudy/vm.h"
#include "rudy/builtin.h"
#include "rudy/compiler.h"
#include "rudy/memory.h"
#include "rudy/opcode.h"
#include <stdarg.h>

VM vm;

static void resetStack(void) {
    vm.stackTop = vm.stack;
    vm.frameCount = 0;
    vm.openUpvalues = NULL;
}

void runtimeError(const char* format, ...) {
    va_list args;
    va_start(args, format);
    fprintf(stderr, "RuntimeError: ");
    vfprintf(stderr, format, args);
    va_end(args);
    fputs("\n", stderr);

    for (int i = vm.frameCount - 1; i >= 0; i--) {
        CallFrame* frame = &vm.frames[i];
        ObjFunction* function = frame->closure->function;
        size_t instruction = frame->ip - function->chunk.code - 1;
        int line = function->chunk.lines[instruction];
        fprintf(stderr, "  [line %d] in ", line);
        if (function->name == NULL) {
            fprintf(stderr, "script\n");
        } else {
            fprintf(stderr, "%s()\n", function->name->chars);
        }
    }

    resetStack();
}

void defineNative(const char* name, NativeFn function, int arity) {
    push(OBJ_VAL(copyString(name, (int)strlen(name))));
    push(OBJ_VAL(newNative(function, name, arity)));
    tableSet(&vm.globals, AS_STRING(vm.stack[0]), vm.stack[1]);
    pop();
    pop();
}

void initVM(void) {
    resetStack();
    vm.objects = NULL;
    vm.bytesAllocated = 0;
    vm.nextGC = 1024 * 1024;
    vm.grayCount = 0;
    vm.grayCapacity = 0;
    vm.grayStack = NULL;
    vm.isRepl = false;

    initTable(&vm.globals);
    initTable(&vm.strings);

    registerBuiltins();
}

void freeVM(void) {
    freeTable(&vm.globals);
    freeTable(&vm.strings);
    freeObjects();
}

void push(Value value) {
    *vm.stackTop = value;
    vm.stackTop++;
}

Value pop(void) {
    vm.stackTop--;
    return *vm.stackTop;
}

Value peek(int distance) {
    return vm.stackTop[-1 - distance];
}

static bool call(ObjClosure* closure, int argCount) {
    if (argCount != closure->function->arity) {
        runtimeError("Expected %d arguments but got %d.",
                     closure->function->arity, argCount);
        return false;
    }

    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow (maximum call recursion depth reached).");
        return false;
    }

    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = closure;
    frame->ip = closure->function->chunk.code;
    frame->slots = vm.stackTop - argCount - 1;
    return true;
}

static bool callValue(Value callee, int argCount) {
    if (IS_OBJ(callee)) {
        switch (OBJ_TYPE(callee)) {
            case OBJ_CLOSURE:
                return call(AS_CLOSURE(callee), argCount);
            case OBJ_NATIVE: {
                ObjNative* native = AS_NATIVE(callee);
                if (native->arity != -1 && argCount != native->arity) {
                    runtimeError("Expected %d arguments but got %d.", native->arity, argCount);
                    return false;
                }
                Value result = native->function(argCount, vm.stackTop - argCount);
                vm.stackTop -= argCount + 1;
                push(result);
                return true;
            }
            default:
                break; // Not a callable object
        }
    }

    runtimeError("Can only call functions and classes.");
    return false;
}

static ObjUpvalue* captureUpvalue(Value* local) {
    ObjUpvalue* prevUpvalue = NULL;
    ObjUpvalue* upvalue = vm.openUpvalues;
    while (upvalue != NULL && upvalue->location > local) {
        prevUpvalue = upvalue;
        upvalue = upvalue->next;
    }

    if (upvalue != NULL && upvalue->location == local) {
        return upvalue;
    }

    ObjUpvalue* createdUpvalue = newUpvalue(local);
    createdUpvalue->next = upvalue;

    if (prevUpvalue == NULL) {
        vm.openUpvalues = createdUpvalue;
    } else {
        prevUpvalue->next = createdUpvalue;
    }

    return createdUpvalue;
}

static void closeUpvalues(Value* last) {
    while (vm.openUpvalues != NULL && vm.openUpvalues->location >= last) {
        ObjUpvalue* upvalue = vm.openUpvalues;
        upvalue->closed = *upvalue->location;
        upvalue->location = &upvalue->closed;
        vm.openUpvalues = upvalue->next;
    }
}

static void concatenateStrings(ObjString* a, ObjString* b) {
    int length = a->length + b->length;
    char* chars = ALLOCATE(char, length + 1);
    memcpy(chars, a->chars, a->length);
    memcpy(chars + a->length, b->chars, b->length);
    chars[length] = '\0';

    ObjString* result = takeString(chars, length);
    push(OBJ_VAL(result));
}

static InterpretResult run(void) {
    CallFrame* frame = &vm.frames[vm.frameCount - 1];

#define READ_BYTE() (*frame->ip++)
#define READ_SHORT() \
    (frame->ip += 2, (uint16_t)((frame->ip[-2] << 8) | frame->ip[-1]))
#define READ_CONSTANT() \
    (frame->closure->function->chunk.constants.values[READ_BYTE()])
#define READ_STRING() AS_STRING(READ_CONSTANT())

    for (;;) {
#ifdef DEBUG_TRACE_EXECUTION
        printf("          ");
        for (Value* slot = vm.stack; slot < vm.stackTop; slot++) {
            printf("[ ");
            printValue(*slot);
            printf(" ]");
        }
        printf("\n");
#endif

        uint8_t instruction;
        switch (instruction = READ_BYTE()) {
            case OP_CONSTANT: {
                Value constant = READ_CONSTANT();
                push(constant);
                break;
            }
            case OP_NONE:  push(NONE_VAL); break;
            case OP_TRUE:  push(BOOL_VAL(true)); break;
            case OP_FALSE: push(BOOL_VAL(false)); break;
            case OP_POP:   pop(); break;
            case OP_DUP:   push(peek(0)); break;

            case OP_GET_LOCAL: {
                uint8_t slot = READ_BYTE();
                push(frame->slots[slot]);
                break;
            }
            case OP_SET_LOCAL: {
                uint8_t slot = READ_BYTE();
                frame->slots[slot] = peek(0);
                break;
            }
            case OP_GET_GLOBAL: {
                ObjString* name = READ_STRING();
                Value value;
                if (!tableGet(&vm.globals, name, &value)) {
                    runtimeError("Undefined variable '%s'.", name->chars);
                    return INTERPRET_RUNTIME_ERROR;
                }
                push(value);
                break;
            }
            case OP_DEFINE_GLOBAL: {
                ObjString* name = READ_STRING();
                tableSet(&vm.globals, name, peek(0));
                pop();
                break;
            }
            case OP_SET_GLOBAL: {
                ObjString* name = READ_STRING();
                if (tableSet(&vm.globals, name, peek(0))) {
                    // In Python assigning to an undeclared global creates it, so this is valid.
                }
                break;
            }
            case OP_GET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                push(*frame->closure->upvalues[slot]->location);
                break;
            }
            case OP_SET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                *frame->closure->upvalues[slot]->location = peek(0);
                break;
            }

            case OP_EQUAL: {
                Value b = pop();
                Value a = pop();
                push(BOOL_VAL(valuesEqual(a, b)));
                break;
            }
            case OP_NOT_EQUAL: {
                Value b = pop();
                Value a = pop();
                push(BOOL_VAL(!valuesEqual(a, b)));
                break;
            }
            case OP_GREATER: {
                Value b = pop();
                Value a = pop();
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(BOOL_VAL(AS_NUMBER(a) > AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) > 0));
                } else {
                    runtimeError("'>' not supported between instances of '%s' and '%s'.",
                                 IS_OBJ(a) ? "obj" : "val", IS_OBJ(b) ? "obj" : "val");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_GREATER_EQUAL: {
                Value b = pop();
                Value a = pop();
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(BOOL_VAL(AS_NUMBER(a) >= AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) >= 0));
                } else {
                    runtimeError("'>=' not supported.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_LESS: {
                Value b = pop();
                Value a = pop();
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(BOOL_VAL(AS_NUMBER(a) < AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) < 0));
                } else {
                    runtimeError("'<' not supported.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_LESS_EQUAL: {
                Value b = pop();
                Value a = pop();
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(BOOL_VAL(AS_NUMBER(a) <= AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    push(BOOL_VAL(strcmp(AS_CSTRING(a), AS_CSTRING(b)) <= 0));
                } else {
                    runtimeError("'<=' not supported.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_ADD: {
                Value b = peek(0);
                Value a = peek(1);

                if (IS_INT(a) && IS_INT(b)) {
                    pop(); pop();
                    push(INT_VAL(AS_INT(a) + AS_INT(b)));
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    pop(); pop();
                    push(FLOAT_VAL(AS_NUMBER(a) + AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_STRING(b)) {
                    pop(); pop();
                    concatenateStrings(AS_STRING(a), AS_STRING(b));
                } else if (IS_STRING(a)) {
                    pop(); pop();
                    char* strB = valueToStringAlloc(b);
                    ObjString* objB = copyString(strB, (int)strlen(strB));
                    free(strB);
                    concatenateStrings(AS_STRING(a), objB);
                } else if (IS_LIST(a) && IS_LIST(b)) {
                    pop(); pop();
                    ObjList* listA = AS_LIST(a);
                    ObjList* listB = AS_LIST(b);
                    ObjList* res = newList();
                    push(OBJ_VAL(res));
                    for (int i = 0; i < listA->items.count; i++) listAppend(res, listA->items.values[i]);
                    for (int i = 0; i < listB->items.count; i++) listAppend(res, listB->items.values[i]);
                } else {
                    runtimeError("Unsupported operand type(s) for +.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_SUBTRACT: {
                Value b = pop();
                Value a = pop();
                if (IS_INT(a) && IS_INT(b)) {
                    push(INT_VAL(AS_INT(a) - AS_INT(b)));
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(FLOAT_VAL(AS_NUMBER(a) - AS_NUMBER(b)));
                } else {
                    runtimeError("Unsupported operand type(s) for -.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_MULTIPLY: {
                Value b = pop();
                Value a = pop();
                if (IS_INT(a) && IS_INT(b)) {
                    push(INT_VAL(AS_INT(a) * AS_INT(b)));
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(FLOAT_VAL(AS_NUMBER(a) * AS_NUMBER(b)));
                } else if (IS_STRING(a) && IS_INT(b)) {
                    // String multiplication: 'abc' * 3
                    ObjString* s = AS_STRING(a);
                    int64_t count = AS_INT(b);
                    if (count <= 0) {
                        push(OBJ_VAL(copyString("", 0)));
                    } else {
                        size_t totalLen = s->length * count;
                        char* buf = ALLOCATE(char, totalLen + 1);
                        for (int64_t i = 0; i < count; i++) {
                            memcpy(buf + (i * s->length), s->chars, s->length);
                        }
                        buf[totalLen] = '\0';
                        push(OBJ_VAL(takeString(buf, (int)totalLen)));
                    }
                } else if (IS_LIST(a) && IS_INT(b)) {
                    ObjList* list = AS_LIST(a);
                    int64_t count = AS_INT(b);
                    ObjList* res = newList();
                    push(OBJ_VAL(res));
                    if (count > 0) {
                        for (int64_t c = 0; c < count; c++) {
                            for (int i = 0; i < list->items.count; i++) {
                                listAppend(res, list->items.values[i]);
                            }
                        }
                    }
                } else {
                    runtimeError("Unsupported operand type(s) for *.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_DIVIDE: {
                Value b = pop();
                Value a = pop();
                if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    double numB = AS_NUMBER(b);
                    if (numB == 0.0) {
                        runtimeError("ZeroDivisionError: division by zero.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(FLOAT_VAL(AS_NUMBER(a) / numB));
                } else {
                    runtimeError("Unsupported operand type(s) for /.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_MODULO: {
                Value b = pop();
                Value a = pop();
                if (IS_INT(a) && IS_INT(b)) {
                    int64_t intB = AS_INT(b);
                    if (intB == 0) {
                        runtimeError("ZeroDivisionError: modulo by zero.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(INT_VAL(AS_INT(a) % intB));
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    double numB = AS_NUMBER(b);
                    if (numB == 0.0) {
                        runtimeError("ZeroDivisionError: modulo by zero.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(FLOAT_VAL(fmod(AS_NUMBER(a), numB)));
                } else {
                    runtimeError("Unsupported operand type(s) for %.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_POWER: {
                Value b = pop();
                Value a = pop();
                if (IS_INT(a) && IS_INT(b) && AS_INT(b) >= 0) {
                    int64_t base = AS_INT(a);
                    int64_t exp = AS_INT(b);
                    int64_t res = 1;
                    while (exp > 0) {
                        if (exp % 2 == 1) res *= base;
                        base *= base;
                        exp /= 2;
                    }
                    push(INT_VAL(res));
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) {
                    push(FLOAT_VAL(pow(AS_NUMBER(a), AS_NUMBER(b))));
                } else {
                    runtimeError("Unsupported operand type(s) for **.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_NOT:
                push(BOOL_VAL(!isTruthy(pop())));
                break;

            case OP_NEGATE: {
                Value val = peek(0);
                if (IS_INT(val)) {
                    pop();
                    push(INT_VAL(-AS_INT(val)));
                } else if (IS_FLOAT(val)) {
                    pop();
                    push(FLOAT_VAL(-AS_FLOAT(val)));
                } else {
                    runtimeError("Operand must be a number.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_JUMP: {
                uint16_t offset = READ_SHORT();
                frame->ip += offset;
                break;
            }
            case OP_JUMP_IF_FALSE: {
                uint16_t offset = READ_SHORT();
                if (!isTruthy(peek(0))) frame->ip += offset;
                break;
            }
            case OP_JUMP_IF_TRUE: {
                uint16_t offset = READ_SHORT();
                if (isTruthy(peek(0))) frame->ip += offset;
                break;
            }
            case OP_LOOP: {
                uint16_t offset = READ_SHORT();
                frame->ip -= offset;
                break;
            }

            case OP_CALL: {
                int argCount = READ_BYTE();
                if (!callValue(peek(argCount), argCount)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CLOSURE: {
                ObjFunction* function = AS_FUNCTION(READ_CONSTANT());
                ObjClosure* closure = newClosure(function);
                push(OBJ_VAL(closure));

                for (int i = 0; i < closure->upvalueCount; i++) {
                    uint8_t isLocal = READ_BYTE();
                    uint8_t index = READ_BYTE();
                    if (isLocal) {
                        closure->upvalues[i] = captureUpvalue(frame->slots + index);
                    } else {
                        closure->upvalues[i] = frame->closure->upvalues[index];
                    }
                }
                break;
            }
            case OP_CLOSE_UPVALUE:
                closeUpvalues(vm.stackTop - 1);
                pop();
                break;
            case OP_RETURN: {
                Value result = pop();
                closeUpvalues(frame->slots);
                vm.frameCount--;
                if (vm.frameCount == 0) {
                    pop();
                    return INTERPRET_OK;
                }

                vm.stackTop = frame->slots;
                push(result);
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }

            case OP_BUILD_LIST: {
                int count = READ_BYTE();
                ObjList* list = newList();
                push(OBJ_VAL(list));

                for (int i = count; i > 0; i--) {
                    listAppend(list, peek(i));
                }

                // Remove elements from stack and leave list
                Value listVal = pop();
                vm.stackTop -= count;
                push(listVal);
                break;
            }
            case OP_BUILD_DICT: {
                int count = READ_BYTE();
                ObjDict* dict = newDict();
                push(OBJ_VAL(dict));

                for (int i = count; i > 0; i--) {
                    Value k = peek(i * 2);
                    Value v = peek(i * 2 - 1);
                    dictSet(dict, k, v);
                }

                Value dictVal = pop();
                vm.stackTop -= count * 2;
                push(dictVal);
                break;
            }

            case OP_GET_INDEX: {
                Value indexVal = pop();
                Value receiver = pop();

                if (IS_LIST(receiver)) {
                    if (!IS_INT(indexVal)) {
                        runtimeError("List indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjList* list = AS_LIST(receiver);
                    int64_t idx = AS_INT(indexVal);
                    if (idx < 0) idx += list->items.count;

                    if (idx < 0 || idx >= list->items.count) {
                        runtimeError("IndexError: list index out of range (index: %lld, size: %d).",
                                     (long long)idx, list->items.count);
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(list->items.values[idx]);
                } else if (IS_STRING(receiver)) {
                    if (!IS_INT(indexVal)) {
                        runtimeError("String indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjString* str = AS_STRING(receiver);
                    int64_t idx = AS_INT(indexVal);
                    if (idx < 0) idx += str->length;

                    if (idx < 0 || idx >= str->length) {
                        runtimeError("IndexError: string index out of range.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(OBJ_VAL(copyString(&str->chars[idx], 1)));
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    Value outVal;
                    if (!dictGet(dict, indexVal, &outVal)) {
                        char* kStr = valueToStringAlloc(indexVal);
                        runtimeError("KeyError: '%s'.", kStr);
                        free(kStr);
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    push(outVal);
                } else {
                    runtimeError("Object is not subscriptable.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_SET_INDEX: {
                Value value = pop();
                Value indexVal = pop();
                Value receiver = pop();

                if (IS_LIST(receiver)) {
                    if (!IS_INT(indexVal)) {
                        runtimeError("List indices must be integers.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    ObjList* list = AS_LIST(receiver);
                    int64_t idx = AS_INT(indexVal);
                    if (idx < 0) idx += list->items.count;

                    if (idx < 0 || idx >= list->items.count) {
                        runtimeError("IndexError: list assignment index out of range.");
                        return INTERPRET_RUNTIME_ERROR;
                    }
                    list->items.values[idx] = value;
                    push(value);
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    dictSet(dict, indexVal, value);
                    push(value);
                } else {
                    runtimeError("Object does not support item assignment.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_SLICE: {
                Value stopVal = pop();
                Value startVal = pop();
                Value receiver = pop();

                if (IS_LIST(receiver)) {
                    ObjList* list = AS_LIST(receiver);
                    int count = list->items.count;
                    int start = IS_NONE(startVal) ? 0 : (int)AS_INT(startVal);
                    int stop = IS_NONE(stopVal) ? count : (int)AS_INT(stopVal);

                    if (start < 0) start += count;
                    if (stop < 0) stop += count;
                    if (start < 0) start = 0;
                    if (stop > count) stop = count;
                    if (start > stop) start = stop;

                    ObjList* result = newList();
                    push(OBJ_VAL(result));
                    for (int i = start; i < stop; i++) {
                        listAppend(result, list->items.values[i]);
                    }
                } else if (IS_STRING(receiver)) {
                    ObjString* str = AS_STRING(receiver);
                    int length = str->length;
                    int start = IS_NONE(startVal) ? 0 : (int)AS_INT(startVal);
                    int stop = IS_NONE(stopVal) ? length : (int)AS_INT(stopVal);

                    if (start < 0) start += length;
                    if (stop < 0) stop += length;
                    if (start < 0) start = 0;
                    if (stop > length) stop = length;
                    if (start > stop) start = stop;

                    push(OBJ_VAL(copyString(str->chars + start, stop - start)));
                } else {
                    runtimeError("Object is not sliceable.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_GET_ATTR: {
                ObjString* name = READ_STRING();
                Value receiver = peek(0);
                Value result;
                if (!callObjectMethod(receiver, name, 0, NULL, &result)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                pop(); // receiver
                push(result);
                break;
            }

            case OP_CALL_METHOD: {
                ObjString* name = READ_STRING();
                int argCount = READ_BYTE();
                Value receiver = peek(argCount);
                Value result;
                if (!callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                vm.stackTop -= argCount + 1; // pop receiver + args
                push(result);
                break;
            }

            case OP_IN: {
                Value container = pop();
                Value item = pop();

                if (IS_LIST(container)) {
                    ObjList* list = AS_LIST(container);
                    bool found = false;
                    for (int i = 0; i < list->items.count; i++) {
                        if (valuesEqual(list->items.values[i], item)) {
                            found = true;
                            break;
                        }
                    }
                    push(BOOL_VAL(found));
                } else if (IS_STRING(container) && IS_STRING(item)) {
                    ObjString* c = AS_STRING(container);
                    ObjString* it = AS_STRING(item);
                    push(BOOL_VAL(strstr(c->chars, it->chars) != NULL));
                } else if (IS_DICT(container)) {
                    ObjDict* dict = AS_DICT(container);
                    Value dummy;
                    push(BOOL_VAL(dictGet(dict, item, &dummy)));
                } else {
                    runtimeError("'in' operator not supported for this type.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }

            case OP_PRINT: {
                printValue(pop());
                printf("\n");
                break;
            }

            case OP_IMPORT: {
                ObjString* modName = READ_STRING();
                char filename[256];
                snprintf(filename, sizeof(filename), "%s.rdy", modName->chars);

                FILE* f = fopen(filename, "rb");
                if (f == NULL) {
                    snprintf(filename, sizeof(filename), "%s.py", modName->chars);
                    f = fopen(filename, "rb");
                }

                if (f == NULL) {
                    runtimeError("ModuleNotFoundError: No module named '%s'.", modName->chars);
                    return INTERPRET_RUNTIME_ERROR;
                }

                fseek(f, 0L, SEEK_END);
                size_t fileSize = ftell(f);
                rewind(f);

                char* source = ALLOCATE(char, fileSize + 1);
                fread(source, sizeof(char), fileSize, f);
                source[fileSize] = '\0';
                fclose(f);

                ObjFunction* modFunc = compile(source);
                FREE_ARRAY(char, source, fileSize + 1);

                if (modFunc == NULL) {
                    return INTERPRET_COMPILE_ERROR;
                }

                push(OBJ_VAL(modFunc));
                ObjClosure* modClosure = newClosure(modFunc);
                pop();
                push(OBJ_VAL(modClosure));
                call(modClosure, 0);
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
        }
    }

#undef READ_BYTE
#undef READ_SHORT
#undef READ_CONSTANT
#undef READ_STRING
}

InterpretResult interpret(const char* source) {
    ObjFunction* function = compile(source);
    if (function == NULL) return INTERPRET_COMPILE_ERROR;

    push(OBJ_VAL(function));
    ObjClosure* closure = newClosure(function);
    pop();
    push(OBJ_VAL(closure));
    call(closure, 0);

    return run();
}
