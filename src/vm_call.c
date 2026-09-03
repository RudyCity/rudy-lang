#include "rudy/vm_internal.h"


Value pop(void) {
    vm.stackTop--;
    return *vm.stackTop;
}

Value peek(int distance) {
    return vm.stackTop[-1 - distance];
}

bool vmCall(ObjClosure* closure, int argCount) {
    if (argCount < closure->function->minArity) {
        runtimeError("Expected at least %d arguments but got %d.",
                     closure->function->minArity, argCount);
        return false;
    }
    if (argCount > closure->function->arity) {
        runtimeError("Expected at most %d arguments but got %d.",
                     closure->function->arity, argCount);
        return false;
    }
    if (argCount < closure->function->arity) {
        int missing = closure->function->arity - argCount;
        int defaultStart = closure->function->defaultCount - missing;
        for (int i = 0; i < missing; i++) {
            push(closure->function->defaults[defaultStart + i]);
        }
        argCount = closure->function->arity;
    }

    if (closure->function->isGenerator) {
        ObjGenerator* gen = newGenerator(closure);
        gen->slotCount = argCount + 1;
        gen->frameSlots = ALLOCATE(Value, gen->slotCount);
        for (int i = 0; i < gen->slotCount; i++) {
            gen->frameSlots[i] = vm.stackTop[-gen->slotCount + i];
        }
        vm.stackTop -= (argCount + 1);
        push(OBJ_VAL(gen));
        return true;
    }

    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow (maximum recursion depth reached).");
        return false;
    }

    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = closure;
    frame->ip = closure->function->chunk.code;
    frame->slots = vm.stackTop - argCount - 1;
    return true;
}

bool callValue(Value callee, int argCount) {
    if (IS_OBJ(callee)) {
        switch (OBJ_TYPE(callee)) {
            case OBJ_BOUND_METHOD: {
                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
                vm.stackTop[-argCount - 1] = bound->receiver;
                return vmCall(bound->method, argCount);
            }
            case OBJ_CLASS: {
                ObjClass* klass = AS_CLASS(callee);
                vm.stackTop[-argCount - 1] = OBJ_VAL(newInstance(klass));

                if (klass->initializer != NULL) {
                    return vmCall(klass->initializer, argCount);
                }

                Value initializer;
                if (tableGet(&klass->methods, vm.initString, &initializer)) {
                    klass->initializer = AS_CLOSURE(initializer);
                    return vmCall(AS_CLOSURE(initializer), argCount);
                } else if (argCount != 0) {
                    runtimeError("Expected 0 arguments but got %d.", argCount);
                    return false;
                }
                return true;
            }
            case OBJ_CLOSURE:
                return vmCall(AS_CLOSURE(callee), argCount);
            case OBJ_RECORD_DEF: {
                ObjRecordDef* def = AS_RECORD_DEF(callee);
                if (argCount != def->fieldCount) {
                    runtimeError("Expected %d arguments for record '%s', got %d.",
                                 def->fieldCount, def->name->chars, argCount);
                    return false;
                }
                ObjRecord* rec = newRecord(def);
                for (int i = 0; i < def->fieldCount; i++) {
                    rec->fields[i] = vm.stackTop[-argCount + i];
                }
                vm.stackTop -= argCount + 1;
                push(OBJ_VAL(rec));
                return true;
            }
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
            case OBJ_DICT: {
                ObjDict* d = AS_DICT(callee);
                Value typeVal;
                if (dictGetByCString(d, "type", &typeVal) && IS_STRING(typeVal)) {
                    Value result = nnForwardDict(d, argCount, vm.stackTop - argCount);
                    vm.stackTop -= argCount + 1;
                    push(result);
                    return true;
                }
                Value forwardVal;
                if (dictGetByCString(d, "forward", &forwardVal)) {
                    return callValue(forwardVal, argCount);
                }
                break;
            }
            case OBJ_INSTANCE: {
                ObjInstance* inst = AS_INSTANCE(callee);
                Value callMethod;
                if (tableGet(&inst->klass->methods, copyString("__call__", 8), &callMethod)) {
                    vm.stackTop[-argCount - 1] = callee;
                    return vmCall(AS_CLOSURE(callMethod), argCount);
                }
                if (tableGet(&inst->klass->methods, copyString("forward", 7), &callMethod)) {
                    vm.stackTop[-argCount - 1] = callee;
                    return vmCall(AS_CLOSURE(callMethod), argCount);
                }
                break;
            }
            default:
                break;
        }
    }

    runtimeError("Can only call functions and classes.");
    return false;
}

bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount) {
    if (vm.lastGetPropClass == klass && vm.lastGetPropName == name && !IS_NONE(vm.lastGetPropValue)) {
        return vmCall(AS_CLOSURE(vm.lastGetPropValue), argCount);
    }

    Value method;
    ObjClass* currentClass = klass;
    while (currentClass != NULL) {
        if (tableGet(&currentClass->methods, name, &method)) {
            vm.lastGetPropClass = klass;
            vm.lastGetPropName = name;
            vm.lastGetPropValue = method;
            return vmCall(AS_CLOSURE(method), argCount);
        }
        currentClass = currentClass->superclass;
    }

    runtimeError("Undefined method '%s' on class '%s'.", name->chars, klass->name->chars);
    return false;
}

bool invoke(ObjString* name, int argCount) {
    Value receiver = peek(argCount);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);

        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                vm.stackTop[-argCount - 1] = instance->fieldVals[i];
                return callValue(instance->fieldVals[i], argCount);
            }
        }

        Value value;
        if (tableGet(&instance->fields, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }

        return invokeFromClass(instance->klass, name, argCount);
    } else if (IS_LIST(receiver) && argCount == 1 && name->length == 6 && memcmp(name->chars, "append", 6) == 0) {
        ObjList* list = AS_LIST(receiver);
        listAppend(list, vm.stackTop[-1]);
        vm.stackTop -= 2;
        push(NONE_VAL);
        return true;
    } else if (IS_MODULE(receiver)) {
        ObjModule* module = AS_MODULE(receiver);
        Value value;
        if (tableGet(&module->globals, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }
        runtimeError("Module '%s' has no function '%s'.", module->name->chars, name->chars);
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        return invokeFromClass(klass, name, argCount);
    }

    Value result;
    if (callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
        vm.stackTop -= argCount + 1;
        push(result);
        return true;
    }

    runtimeError("Object has no method '%s'.", name->chars);
    return false;
}

bool bindMethod(ObjClass* klass, ObjString* name) {
    Value method;
    ObjClass* currentClass = klass;
    while (currentClass != NULL) {
        if (tableGet(&currentClass->methods, name, &method)) {
            ObjBoundMethod* bound = newBoundMethod(peek(0), AS_CLOSURE(method));
            pop();
            push(OBJ_VAL(bound));
            return true;
        }
        currentClass = currentClass->superclass;
    }

    runtimeError("Undefined property or method '%s'.", name->chars);
    return false;
}

ObjUpvalue* captureUpvalue(Value* local) {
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

void closeUpvalues(Value* last) {
    while (vm.openUpvalues != NULL && vm.openUpvalues->location >= last) {
        ObjUpvalue* upvalue = vm.openUpvalues;
        upvalue->closed = *upvalue->location;
        upvalue->location = &upvalue->closed;
        vm.openUpvalues = upvalue->next;
    }
}

void defineMethod(ObjString* name) {
    Value method = peek(0);
    ObjClass* klass = AS_CLASS(peek(1));
    tableSet(&klass->methods, name, method);
    if (name == vm.initString && IS_CLOSURE(method)) {
        klass->initializer = AS_CLOSURE(method);
    }
    pop();
}

