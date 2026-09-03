#include "rudy/vm_internal.h"
#include "rudy/python_bridge.h"

Value pop(void) {
    vm.stackTop--;
    return *vm.stackTop;
}

Value peek(int distance) {
    return vm.stackTop[-1 - distance];
}

bool vmCall(ObjClosure* closure, int argCount) {
    int extraVarCount = (closure->function->hasVarargs ? 1 : 0) + (closure->function->hasKwargs ? 1 : 0);
    int fixedPosCount = closure->function->arity - extraVarCount;

    if (argCount < closure->function->minArity) {
        runtimeError("Expected at least %d arguments but got %d.",
                     closure->function->minArity, argCount);
        return false;
    }
    if (!closure->function->hasVarargs && argCount > fixedPosCount) {
        runtimeError("Expected at most %d arguments but got %d.",
                     fixedPosCount, argCount);
        return false;
    }

    if (closure->function->hasVarargs) {
        if (argCount > fixedPosCount) {
            int extra = argCount - fixedPosCount;
            Value* extraStart = vm.stackTop - extra;
            ObjList* varList = newList();
            push(OBJ_VAL(varList));
            for (int i = 0; i < extra; i++) {
                writeValueArray(&varList->items, extraStart[i]);
            }
            pop(); // pop varList
            vm.stackTop = extraStart;
            push(OBJ_VAL(varList));
            argCount = fixedPosCount + 1;
        } else {
            if (argCount < fixedPosCount) {
                int missing = fixedPosCount - argCount;
                int defaultStart = closure->function->defaultCount - missing;
                for (int i = 0; i < missing; i++) {
                    push(closure->function->defaults[defaultStart + i]);
                }
            }
            ObjList* varList = newList();
            push(OBJ_VAL(varList));
            argCount = fixedPosCount + 1;
        }
        if (closure->function->hasKwargs) {
            ObjDict* kwDict = newDict();
            push(OBJ_VAL(kwDict));
            argCount++;
        }
    } else if (closure->function->hasKwargs) {
        if (argCount < fixedPosCount) {
            int missing = fixedPosCount - argCount;
            int defaultStart = closure->function->defaultCount - missing;
            for (int i = 0; i < missing; i++) {
                push(closure->function->defaults[defaultStart + i]);
            }
        }
        ObjDict* kwDict = newDict();
        push(OBJ_VAL(kwDict));
        argCount = closure->function->arity;
    } else {
        if (argCount < closure->function->arity) {
            int missing = closure->function->arity - argCount;
            int defaultStart = closure->function->defaultCount - missing;
            for (int i = 0; i < missing; i++) {
                push(closure->function->defaults[defaultStart + i]);
            }
            argCount = closure->function->arity;
        }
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
    frame->globals = (closure->module != NULL) ? &closure->module->globals : &vm.globals;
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
                Value handleVal;
                if (dictGetByCString(d, "__handle__", &handleVal) && IS_INT(handleVal)) {
                    Value stackBuf[16];
                    Value* callArgs = (argCount + 1 <= 16) ? stackBuf : (Value*)malloc((argCount + 1) * sizeof(Value));
                    if (callArgs) {
                        callArgs[0] = callee;
                        for (int i = 0; i < argCount; i++) {
                            callArgs[1 + i] = vm.stackTop[-argCount + i];
                        }
                        Value result = pythonCallNative(argCount + 1, callArgs);
                        if (callArgs != stackBuf) free(callArgs);
                        vm.stackTop -= argCount + 1;
                        push(result);
                        return true;
                    }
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

bool vmExecuteCallVarargs(int posArgCount) {
    Value varargsVal = pop();
    if (!IS_LIST(varargsVal)) {
        runtimeError("Argument after * must be an iterable list.");
        return false;
    }
    ObjList* list = AS_LIST(varargsVal);
    for (int i = 0; i < list->items.count; i++) {
        push(list->items.values[i]);
    }
    int totalArgs = posArgCount + list->items.count;
    Value callee = vm.stackTop[-totalArgs - 1];
    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {
        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
        vm.stackTop[-totalArgs - 1] = bound->receiver;
        return vmCall(bound->method, totalArgs);
    }
    return callValue(callee, totalArgs);
}

bool vmExecuteCallKw(int posArgCount) {
    Value kwVal = pop();
    if (!IS_DICT(kwVal)) {
        runtimeError("Keyword arguments must be a dictionary.");
        return false;
    }
    ObjDict* kwDict = AS_DICT(kwVal);
    Value callee = vm.stackTop[-posArgCount - 1];
    bool isBoundMethod = false;
    Value boundReceiver = NONE_VAL;
    ObjClosure* closure = NULL;

    if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_BOUND_METHOD) {
        ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
        closure = bound->method;
        isBoundMethod = true;
        boundReceiver = bound->receiver;
    } else if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
        closure = AS_CLOSURE(callee);
    } else if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_NATIVE) {
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied) continue;
            push(entry->value);
            posArgCount++;
        }
        return callValue(callee, posArgCount);
    } else {
        runtimeError("Callee does not support keyword arguments.");
        return false;
    }

    ObjFunction* fn = closure->function;
    int extraVarCount = (fn->hasVarargs ? 1 : 0) + (fn->hasKwargs ? 1 : 0);
    int fixedPosCount = fn->arity - extraVarCount;

    Value slots[32];
    bool slotFilled[32];
    for (int i = 0; i < 32; i++) slotFilled[i] = false;

    // 1. Fill positional arguments
    for (int i = 0; i < posArgCount && i < fixedPosCount; i++) {
        slots[i] = vm.stackTop[-posArgCount + i];
        slotFilled[i] = true;
    }

    // 2. Prepare **kwargs dictionary if needed
    ObjDict* userKwargs = NULL;
    if (fn->hasKwargs) {
        userKwargs = newDict();
        push(OBJ_VAL(userKwargs));
    }

    // 3. Match keyword arguments
    for (int i = 0; i < kwDict->capacity; i++) {
        DictEntry* entry = &kwDict->entries[i];
        if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
        ObjString* kStr = AS_STRING(entry->key);
        int found = -1;
        for (int p = 0; p < fn->paramNameCount; p++) {
            if (fn->paramNames[p] &&
                fn->paramNames[p]->length == kStr->length &&
                memcmp(fn->paramNames[p]->chars, kStr->chars, kStr->length) == 0) {
                found = p;
                break;
            }
        }
        if (found != -1) {
            slots[found] = entry->value;
            slotFilled[found] = true;
        } else if (fn->hasKwargs) {
            dictSet(userKwargs, entry->key, entry->value);
        } else {
            if (fn->hasKwargs) pop();
            runtimeError("TypeError: unexpected keyword argument '%s'.", kStr->chars);
            return false;
        }
    }

    // 4. Fill defaults or error on missing required
    for (int i = 0; i < fixedPosCount; i++) {
        if (!slotFilled[i]) {
            int missingFromEnd = fixedPosCount - 1 - i;
            if (missingFromEnd < fn->defaultCount) {
                int defIdx = fn->defaultCount - 1 - missingFromEnd;
                slots[i] = fn->defaults[defIdx];
                slotFilled[i] = true;
            } else {
                if (fn->hasKwargs) pop();
                const char* pname = (i < fn->paramNameCount && fn->paramNames[i]) ? fn->paramNames[i]->chars : "arg";
                runtimeError("TypeError: missing required argument '%s'.", pname);
                return false;
            }
        }
    }

    // 5. Fill *args if present
    if (fn->hasVarargs) {
        int varargsIdx = fixedPosCount;
        slots[varargsIdx] = OBJ_VAL(newList());
        slotFilled[varargsIdx] = true;
    }

    // 6. Fill **kwargs if present
    if (fn->hasKwargs) {
        pop(); // pop userKwargs GC anchor
        int kwargsIdx = fn->arity - 1;
        slots[kwargsIdx] = OBJ_VAL(userKwargs);
        slotFilled[kwargsIdx] = true;
    }

    // Replace stack arguments
    if (isBoundMethod) {
        vm.stackTop[-posArgCount - 1] = boundReceiver;
    }
    vm.stackTop -= posArgCount;
    for (int i = 0; i < fn->arity; i++) {
        push(slots[i]);
    }
    return vmCall(closure, fn->arity);
}

bool vmExecuteInvokeKw(ObjString* method, int argCount) {
    Value receiver = vm.stackTop[-argCount - 2];
    Value fnVal = NONE_VAL;

    if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        if (!tableGet(&mod->globals, method, &fnVal)) {
            runtimeError("Module '%s' has no function '%s'.", mod->name->chars, method->chars);
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallKw(argCount);
    } else if (IS_INSTANCE(receiver)) {
        ObjInstance* inst = AS_INSTANCE(receiver);
        if (!tableGet(&inst->fields, method, &fnVal)) {
            if (!tableGet(&inst->klass->methods, method, &fnVal)) {
                runtimeError("Undefined property '%s'.", method->chars);
                return false;
            }
        }
        if (IS_CLOSURE(fnVal)) {
            ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(fnVal));
            vm.stackTop[-argCount - 2] = OBJ_VAL(bound);
            return vmExecuteCallKw(argCount);
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallKw(argCount);
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (!tableGet(&klass->methods, method, &fnVal)) {
            runtimeError("Undefined method '%s'.", method->chars);
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallKw(argCount);
    } else {
        runtimeError("Cannot invoke keyword method on this type.");
        return false;
    }
}

bool vmExecuteInvokeVarargs(ObjString* method, int argCount) {
    Value receiver = vm.stackTop[-argCount - 2];
    Value fnVal = NONE_VAL;

    if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        if (!tableGet(&mod->globals, method, &fnVal)) {
            runtimeError("Module '%s' has no function '%s'.", mod->name->chars, method->chars);
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallVarargs(argCount);
    } else if (IS_INSTANCE(receiver)) {
        ObjInstance* inst = AS_INSTANCE(receiver);
        if (!tableGet(&inst->fields, method, &fnVal)) {
            if (!tableGet(&inst->klass->methods, method, &fnVal)) {
                runtimeError("Undefined property '%s'.", method->chars);
                return false;
            }
        }
        if (IS_CLOSURE(fnVal)) {
            ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(fnVal));
            vm.stackTop[-argCount - 2] = OBJ_VAL(bound);
            return vmExecuteCallVarargs(argCount);
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallVarargs(argCount);
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (!tableGet(&klass->methods, method, &fnVal)) {
            runtimeError("Undefined method '%s'.", method->chars);
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallVarargs(argCount);
    } else {
        runtimeError("Cannot invoke varargs method on this type.");
        return false;
    }
}

