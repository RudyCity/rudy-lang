#include "rudy/runtime/vm_internal.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/utf8.h"

Value pop(void) {
    vm.stackTop--;
    return *vm.stackTop;
}

Value peek(int distance) {
    return vm.stackTop[-1 - distance];
}

static bool vmSetupCallFrame(ObjClosure* closure, int totalSlots) {
    if (closure->function->isGenerator) {
        /* KI-27 (T31): the old order created the generator unrooted and
         * then allocated frameSlots - a GC in that window swept the
         * generator before gen->frameSlots landed (stress UAF write).
         * Copy the slot window into raw memory first (GC-invisible),
         * then create, root and fill the generator. Final stack state
         * is identical to the original sequence. */
        int genSlotCount = totalSlots + 1;
        Value* genSlots = ALLOCATE(Value, genSlotCount);
        for (int i = 0; i < genSlotCount; i++) {
            genSlots[i] = vm.stackTop[-genSlotCount + i];
        }
        ObjGenerator* gen = newGenerator(closure);
        /* KI-27 (T31) 6b: pop the window BEFORE pushing the generator -
         * the 6a order popped gen itself and left the callee on the
         * stack (next() saw a closure, suite 184 line 314). */
        vm.stackTop -= genSlotCount;
        push(OBJ_VAL(gen));
        gen->slotCount = genSlotCount;
        gen->frameSlots = genSlots;
        return true;
    }

    if (vm.frameCount == FRAMES_MAX) {
        runtimeError("Stack overflow (maximum recursion depth reached).");
        return false;
    }

    CallFrame* frame = &vm.frames[vm.frameCount++];
    frame->closure = closure;
    frame->ip = closure->function->chunk.code;
    frame->slots = vm.stackTop - totalSlots - 1;
    frame->globals = (closure->module != NULL) ? &closure->module->globals : &vm.globals;
    frame->generator = NULL;
    return true;
}

bool vmCall(ObjClosure* closure, int argCount) {
    int extraVarCount = (closure->function->hasVarargs ? 1 : 0) + (closure->function->hasKwargs ? 1 : 0);
    int fixedPosCount = closure->function->arity - extraVarCount;

    if (closure->function->kwOnlyStart >= 0) {
        /* Native lambda keyword-only binding. The VM stack holds exactly
           the provided positional arguments; fill missing parameters by
           their explicit default mapping, not trailing index arithmetic. */
        ObjFunction* fn = closure->function;
        if (argCount > fn->kwOnlyStart) {
            runtimeError("TypeError: lambda() takes %d positional arguments but %d were given",
                         fn->kwOnlyStart, argCount);
            return false;
        }
        for (int i = argCount; i < fn->arity; ++i) {
            int idx = fn->defaultForParam[i];
            if (idx < 0 || idx >= fn->defaultCount) {
                runtimeError("TypeError: lambda() missing required keyword-only argument '%s'",
                             i < fn->paramNameCount ? objStringChars(fn->paramNames[i]) : "arg");
                return false;
            }
            push(fn->defaults[idx]);
        }
        return vmSetupCallFrame(closure, fn->arity);
    }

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

    return vmSetupCallFrame(closure, argCount);
}

static inline bool invokeNativeMethod(ObjNative* native, int argCount) {
    int totalArgs = argCount + 1;
    if (native->arity != -1 && argCount != native->arity && totalArgs != native->arity) {
        runtimeError("Expected %d arguments but got %d.", native->arity, argCount);
        return false;
    }
    Value result = native->function(totalArgs, vm.stackTop - totalArgs);
    if (vm.frameCount == 0) return false;
    if (vm.exceptionRaised) return true;
    vm.stackTop -= totalArgs;
    push(result);
    return true;
}

// ---------------------------------------------------------------------------
// P1-3: generation-guarded monomorphic method resolution cache.
// Key: (class, interned name). All class-method-table mutations bump
// vm.methodGen (defineMethod, class attribute set, inherit, reflect setattr),
// so a cached entry is valid iff e->gen == vm.methodGen. Strings are interned;
// klass/name/method are GC-rooted in markRoots().
// ---------------------------------------------------------------------------

void vmInvalidateMethodCaches(void) {
    vm.methodGen++;
}

MicMethodEntry* vmMicMethodProbe(ObjClass* klass, ObjString* name) {
    uint32_t idx = (uint32_t)(((size_t)klass >> 4) ^ name->hash) & (MIC_METHOD_CAPACITY - 1);
    for (int p = 0; p < 4; p++) {
        MicMethodEntry* e = &vm.micMethods[(idx + p) & (MIC_METHOD_CAPACITY - 1)];
        if (e->klass == NULL) return NULL;
        if (e->klass == klass && e->name == name) return e;
    }
    return NULL;
}

void vmMicMethodRecord(ObjClass* klass, ObjString* name, Value method) {
    // Only plain callables are cached; property objects, descriptors and any
    // other exotic table value keep taking the generic resolution path.
    if (!IS_CLOSURE(method) && !IS_NATIVE(method)) return;
    uint32_t idx = (uint32_t)(((size_t)klass >> 4) ^ name->hash) & (MIC_METHOD_CAPACITY - 1);
    for (int p = 0; p < 8; p++) {
        MicMethodEntry* e = &vm.micMethods[(idx + p) & (MIC_METHOD_CAPACITY - 1)];
        if (e->klass == NULL || (e->klass == klass && e->name == name)) {
            e->klass = klass;
            e->name = name;
            e->method = method;
            e->gen = vm.methodGen;
            return;
        }
    }
    MicMethodEntry* evict = &vm.micMethods[idx];
    evict->klass = klass;
    evict->name = name;
    evict->method = method;
    evict->gen = vm.methodGen;
}

// Dispatch a resolved method value exactly like the generic path does.
static bool micDispatchMethod(Value method, int argCount, bool bindSelf) {
    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);
    /* KI-19: plain functions stored as attributes expect explicit self;
       the receiver (already in the callee slot) is pushed again as the
       formal self parameter. */
    if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {
        push(vm.stackTop[-argCount - 1]);
        return vmCall(AS_CLOSURE(method), argCount + 1);
    }
    return vmCall(AS_CLOSURE(method), argCount);
}

// OP_INVOKE fast path: field-less instance + valid cache entry -> direct
// dispatch, skipping the generic field scan / memo logic in invoke().
// Returns 1 = dispatched (check exceptions as usual), -1 = dispatched but the
// call failed (treat as INTERPRET_RUNTIME_ERROR), 0 = cache miss (fall back).
int vmInvokeMethodFast(ObjString* name, int argCount) {
    Value receiver = vm.stackTop[-argCount - 1];
    if (!IS_INSTANCE(receiver)) return 0;
    ObjInstance* instance = AS_INSTANCE(receiver);
    // Shadowing must be resolved before any cached method can dispatch:
    // an instance field with the method's name always wins.
    for (int i = 0; i < instance->fieldCount; i++) {
        if (instance->fieldKeys[i] == name) return 0; // field shadows method
    }
    if (instance->fields.count != 0) return 0;        // overflow table may shadow
    MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
    if (e == NULL || e->gen != vm.methodGen) return 0;
    if (IS_NATIVE(e->method)) {
        return invokeNativeMethod(AS_NATIVE(e->method), argCount) ? 1 : -1;
    }
    /* KI-19: plain-function attribute -> prepend the receiver; the extra
       push becomes the formal self parameter. */
    if (AS_CLOSURE(e->method)->function->includesSelf) {
        push(receiver);
        return vmCall(AS_CLOSURE(e->method), argCount + 1) ? 1 : -1;
    }
    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;
}

bool callValue(Value callee, int argCount) {
    if (IS_OBJ(callee)) {
        switch (OBJ_TYPE(callee)) {
            case OBJ_BOUND_METHOD: {
                ObjBoundMethod* bound = AS_BOUND_METHOD(callee);
                vm.stackTop[-argCount - 1] = bound->receiver;
                /* KI-19: bound plain functions expect the explicit self;
                   the extra receiver push becomes the formal self param. */
                if (bound->method->function->includesSelf) {
                    push(bound->receiver);
                    return vmCall(bound->method, argCount + 1);
                }
                return vmCall(bound->method, argCount);
            }
            case OBJ_CLASS: {
                ObjClass* klass = AS_CLASS(callee);
                vm.stackTop[-argCount - 1] = OBJ_VAL(newInstance(klass));

                Value initVal;
                if (klass->initializer != NULL) {
                    return vmCall(klass->initializer, argCount);
                } else if (tableGet(&klass->methods, vm.initString, &initVal)) {
                    if (IS_CLOSURE(initVal)) {
                        klass->initializer = AS_CLOSURE(initVal);
                        return vmCall(AS_CLOSURE(initVal), argCount);
                    } else if (IS_NATIVE(initVal)) {
                        ObjNative* nat = AS_NATIVE(initVal);
                        nat->function(argCount + 1, vm.stackTop - argCount - 1);
                        if (vm.frameCount == 0) return false;
                        if (vm.exceptionRaised) return true;
                        vm.stackTop -= argCount;
                        return true;
                    }
                } else if (strcmp(objStringChars(klass->name), "Namespace") == 0) {
                    ObjInstance* inst = AS_INSTANCE(vm.stackTop[-argCount - 1]);
                    if (argCount == 1 && IS_DICT(vm.stackTop[-1])) {
                        ObjDict* dict = AS_DICT(vm.stackTop[-1]);
                        for (int i = 0; i < dict->capacity; i++) {
                            DictEntry* e = &dict->entries[i];
                            if (e->isOccupied && IS_STRING(e->key)) {
                                /* P1-4: route through the growing define helper;
                                   beyond MAX_INSTANCE_FIELDS falls back to the table
                                   instead of silently dropping the attribute. */
                                if (!instanceDefineField(inst, AS_STRING(e->key), e->value)) {
                                    tableSet(&inst->fields, AS_STRING(e->key), e->value);
                                }
                            }
                        }
                    }
                    vm.stackTop -= argCount;
                    return true;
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
                                 def->fieldCount, objStringChars(def->name), argCount);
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
                if (vm.frameCount == 0) return false;
                if (vm.exceptionRaised) return true;
                vm.stackTop -= argCount + 1;
                push(result);
                return true;
            }
            case OBJ_DICT: {
                ObjDict* d = AS_DICT(callee);
                Value typeVal;
                if ((dictGetByCString(d, "_type", &typeVal) || dictGetByCString(d, "type", &typeVal)) && IS_STRING(typeVal)) {
                    if (strcmp(AS_CSTRING(typeVal), "partial") == 0) {
                        Value funcVal;
                        Value argsVal;
                        if (dictGetByCString(d, "func", &funcVal) && dictGetByCString(d, "args", &argsVal) && IS_LIST(argsVal)) {
                            ObjList* baseArgs = AS_LIST(argsVal);
                            int baseCount = baseArgs->items.count;
                            int totalCount = baseCount + argCount;
                            Value stackBuf[16];
                            Value* callBuf = (argCount <= 16) ? stackBuf : (Value*)malloc((argCount > 0 ? argCount : 1) * sizeof(Value));
                            for (int i = 0; i < argCount; i++) callBuf[i] = vm.stackTop[-argCount + i];
                            vm.stackTop -= (argCount + 1);
                            push(funcVal);
                            for (int i = 0; i < baseCount; i++) push(baseArgs->items.values[i]);
                            for (int i = 0; i < argCount; i++) push(callBuf[i]);
                            if (callBuf != stackBuf) free(callBuf);
                            return callValue(funcVal, totalCount);
                        }
                    }
                    Value result = nnForwardDict(d, argCount, vm.stackTop - argCount);
                    if (vm.frameCount == 0) return false;
                    if (vm.exceptionRaised) return true;
                    vm.stackTop -= argCount + 1;
                    push(result);
                    return true;
                }
                Value callVal;
                if (dictGetByCString(d, "__call__", &callVal)) {
                    vm.stackTop[-argCount - 1] = callVal;
                    return callValue(callVal, argCount);
                }
                Value forwardVal;
                if (dictGetByCString(d, "forward", &forwardVal)) return callValue(forwardVal, argCount);
                Value handleVal;
                if (dictGetByCString(d, "__handle__", &handleVal) && IS_INT(handleVal)) {
                    Value stackBuf[16];
                    Value* callArgs = (argCount + 1 <= 16) ? stackBuf : (Value*)malloc((argCount + 1) * sizeof(Value));
                    if (callArgs) {
                        callArgs[0] = callee;
                        for (int i = 0; i < argCount; i++) callArgs[1 + i] = vm.stackTop[-argCount + i];
                        Value result = pythonCallNative(argCount + 1, callArgs);
                        if (callArgs != stackBuf) free(callArgs);
                        if (vm.frameCount == 0) return false;
                        if (vm.exceptionRaised) return true;
                        vm.stackTop -= argCount + 1;
                        push(result);
                        return true;
                    }
                }
                break;
            }
            case OBJ_INSTANCE: {
                ObjInstance* inst = AS_INSTANCE(callee);
                ObjClass* k = inst->klass;
                /* KI-27 (T31): root both lookup keys - fName's interning
                 * allocation can otherwise sweep the fresh cName before
                 * the MRO loop reads it. Popped before the stack fixup
                 * so vm.stackTop[-argCount-1] still addresses callee. */
                ObjString* cName = copyString("__call__", 8);
                push(OBJ_VAL(cName));
                ObjString* fName = copyString("forward", 7);
                push(OBJ_VAL(fName));
                Value m = NONE_VAL;
                for (int _idx = 0; _idx < k->mroCount; _idx++) {
                    ObjClass* current_k = k->mro[_idx];
                    if (tableGet(&current_k->methods, cName, &m) || tableGet(&current_k->methods, fName, &m)) {
                        pop(); /* fName */
                        pop(); /* cName */
                        vm.stackTop[-argCount - 1] = callee;
                        if (IS_CLOSURE(m)) return vmCall(AS_CLOSURE(m), argCount);
                        if (IS_NATIVE(m)) return invokeNativeMethod(AS_NATIVE(m), argCount);
                        break;
                    }
                }
                pop(); /* fName */
                pop(); /* cName */
                break;
            }
            default:
                break;
        }
    }

    runtimeError("Can only call functions and classes.");
    return false;
}

bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount, bool bindSelf) {
    // P1-3: generation-guarded cache probe replaces the shared single-entry
    // lastGetProp memo (which thrashed across sites and served stale methods
    // after redefinition).
    MicMethodEntry* e = vmMicMethodProbe(klass, name);
    if (e != NULL && e->gen == vm.methodGen) {
        return micDispatchMethod(e->method, argCount, bindSelf);
    }

    Value method;
    ObjClass* _mstart_currentClass = klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
        if (tableGet(&currentClass->methods, name, &method)) {
            vmMicMethodRecord(klass, name, method);
            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);
            /* KI-19: bind explicit-self functions reached via an instance;
               the extra receiver push becomes the formal self parameter. */
            if (bindSelf && AS_CLOSURE(method)->function->includesSelf) {
                push(vm.stackTop[-argCount - 1]);
                return vmCall(AS_CLOSURE(method), argCount + 1);
            }
            return vmCall(AS_CLOSURE(method), argCount);
        }
        }

    runtimeError("Undefined method '%s' on class '%s'.", objStringChars(name), objStringChars(klass->name));
    return false;
}

bool invoke(ObjString* name, int argCount) {
    Value receiver = peek(argCount);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);

        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                /* KI-19: plain-function instance attrs bind the receiver;
                   the extra push becomes the formal self parameter. */
                Value fVal = instance->fieldVals[i];
                if (IS_CLOSURE(fVal) && AS_CLOSURE(fVal)->function->includesSelf) {
                    vm.stackTop[-argCount - 1] = fVal;
                    push(receiver);
                    return callValue(fVal, argCount + 1);
                }
                vm.stackTop[-argCount - 1] = fVal;
                return callValue(fVal, argCount);
            }
        }

        Value value;
        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {
            /* KI-19: bind plain-function instance attrs; extra push = self. */
            if (IS_CLOSURE(value) && AS_CLOSURE(value)->function->includesSelf) {
                vm.stackTop[-argCount - 1] = value;
                push(receiver);
                return callValue(value, argCount + 1);
            }
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }

        // P1-3: one probe replaces the memo check + hasMethod MRO pre-walk +
        // second MRO walk inside invokeFromClass. Field shadowing was already
        // handled above, so a valid cache entry can dispatch directly.
        MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
        if (e != NULL && e->gen == vm.methodGen) {
            return micDispatchMethod(e->method, argCount, true);
        }

        ObjClass* _mstart_currentClass = instance->klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
            Value mVal;
            if (tableGet(&currentClass->methods, name, &mVal)) {
                vmMicMethodRecord(instance->klass, name, mVal);
                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);
                /* KI-19: bind plain functions reached via an instance; the
                   extra receiver push becomes the formal self parameter. */
                if (AS_CLOSURE(mVal)->function->includesSelf) {
                    push(vm.stackTop[-argCount - 1]);
                    return vmCall(AS_CLOSURE(mVal), argCount + 1);
                }
                return vmCall(AS_CLOSURE(mVal), argCount);
            }
        }

        if (name->length != 11 || memcmp(objStringChars(name), "__getattr__", 11) != 0) {
            ObjClass* _mstart_gaKlass = instance->klass;
        for (int _idx_gaKlass = 0; _idx_gaKlass < _mstart_gaKlass->mroCount; _idx_gaKlass++) {
            ObjClass* gaKlass = _mstart_gaKlass->mro[_idx_gaKlass];
                Value getattrMethod;
                ObjString* getattrName = copyString("__getattr__", 11);
                if (tableGet(&gaKlass->methods, getattrName, &getattrMethod)) {
                    if (IS_CLOSURE(getattrMethod)) {
                        push(receiver);
                        push(OBJ_VAL(name));
                        if (callValue(getattrMethod, 1)) {
                            if (run() == INTERPRET_OK) {
                                Value dynamicFn = pop();
                                vm.stackTop[-argCount - 1] = dynamicFn;
                                return callValue(dynamicFn, argCount);
                            }
                            return false;
                        }
                    }
                    break;
                }
                }
        }

        return invokeFromClass(instance->klass, name, argCount, true);
    } else if (IS_LIST(receiver) && argCount == 1 && name->length == 6 && memcmp(objStringChars(name), "append", 6) == 0) {
        ObjList* list = AS_LIST(receiver);
        listAppend(list, vm.stackTop[-1]);
        vm.stackTop -= 2;
        push(NONE_VAL);
        return true;
    } else if (IS_MODULE(receiver) || IS_LAZY_MODULE(receiver)) {
        ObjModule* module = IS_LAZY_MODULE(receiver)
            ? vmResolveLazyModule(AS_LAZY_MODULE(receiver)) : AS_MODULE(receiver);
        if (!module) return false;
        /* VM receiver slot must represent the real resolved callable. */
        Value value;
        if (tableGet(&module->globals, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }
        return pyHandleModuleInvoke(module, name, argCount);
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        return invokeFromClass(klass, name, argCount, false);
    }

    Value result;
    if (callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
        if (vm.frameCount == 0) return false;
        if (vm.exceptionRaised) return true;
        vm.stackTop -= argCount + 1;
        push(result);
        return true;
    }

    /* A method that raised must not be reported as "no such method". When a
     * handler is live, vm.exceptionRaised is still set and the exception has to
     * be propagated (return true) so OP_INVOKE's CHECK_EXCEPTION_RAISED() jumps
     * to the catch block; before this, a raising dict/object method inside
     * try/except terminated the process instead of being catchable. An
     * unhandled raise has already emptied the frame stack (resetStack) and the
     * interpreter is unwinding, so report failure. */
    if (vm.frameCount == 0) return false;
    if (vm.exceptionRaised) return true;
    runtimeError("Object has no method '%s'.", objStringChars(name));
    /* runtimeError() hands the error to a live handler (returns true so the
     * caller jumps to the catch) or unwinds the interpreter for an unhandled
     * one (frameCount==0, flag cleared => false => INTERPRET_RUNTIME_ERROR). */
    return vm.exceptionRaised;
}

bool bindMethod(ObjClass* klass, ObjString* name) {
    Value method;
    ObjClass* _mstart_currentClass = klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
        if (tableGet(&currentClass->methods, name, &method)) {
            Value receiver = pop();
            if (IS_CLOSURE(method)) {
                push(OBJ_VAL(newBoundMethod(receiver, AS_CLOSURE(method))));
            } else {
                push(method);
            }
            return true;
        }
        }

    runtimeError("Undefined property or method '%s'.", objStringChars(name));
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
    vmInvalidateMethodCaches(); // P1-3: method table mutated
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
        /* KI-19: bound plain functions expect the explicit self; the extra
           receiver push becomes the formal self parameter. */
        if (bound->method->function->includesSelf) {
            push(bound->receiver);
            totalArgs++;
        }
        return vmCall(bound->method, totalArgs);
    }
    return callValue(callee, totalArgs);
}

static bool executeNativeCallKw(ObjNative* nat, ObjDict* kwDict, int posArgCount) {
    const char* fnName = nat->name ? objStringChars(nat->name) : "";

    if (strcmp(fnName, "zip") == 0) {
        /* CPython zip() accepts only one keyword: strict. Do not flatten
           arbitrary kw values into unnamed positional iterables. */
        bool strict = false;
        for (int i = 0; i < kwDict->capacity; ++i) {
            DictEntry* e = &kwDict->entries[i];
            if (!e->isOccupied || e->isTombstone) continue;
            if (!IS_STRING(e->key) || strcmp(AS_CSTRING(e->key), "strict") != 0) {
                runtimeError("TypeError: zip() got an unexpected keyword argument");
                return false;
            }
            strict = isTruthy(e->value);
        }
        if (strict) {
            /* For fixed-size sources the mismatch can be detected here, where
               a raised exception binds correctly in surrounding try/except. */
            int64_t knownLen = -1;
            bool allKnown = true;
            for (int i = 0; i < posArgCount; i++) {
                Value src = vm.stackTop[-posArgCount + i];
                int64_t len = -1;
                if (IS_LIST(src)) len = AS_LIST(src)->items.count;
                else if (IS_TUPLE(src)) len = AS_TUPLE(src)->items.count;
                else if (IS_STRING(src)) len = rudyUtf8Count(objStringChars(AS_STRING(src)), AS_STRING(src)->length);
                else if (IS_BYTES(src)) len = AS_BYTES(src)->length;
                else if (IS_BYTEARRAY(src)) len = AS_BYTEARRAY(src)->count;
                else if (IS_DICT(src)) len = AS_DICT(src)->count;
                else if (IS_SET(src)) len = AS_SET(src)->count;
                else { allKnown = false; break; }
                if (knownLen < 0) knownLen = len;
                else if (len != knownLen) {
                    runtimeError("ValueError: zip() argument %d is %s than argument 1",
                                 i + 1, len < knownLen ? "shorter" : "longer");
                    return false;
                }
            }
            (void)allKnown;
        }
        builtinZipSetStrictNext(strict);
        return callValue(OBJ_VAL(nat), posArgCount);
    }

    if (strcmp(fnName, "min") == 0 || strcmp(fnName, "max") == 0) {
        bool wantMax = strcmp(fnName, "max") == 0;
        if (posArgCount != 1) {
            runtimeError("TypeError: %s() with keyword arguments requires exactly one iterable.", fnName);
            return false;
        }
        Value iterable = vm.stackTop[-1];
        Value keyFn = NONE_VAL;
        Value defaultValue = NONE_VAL;
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || entry->isTombstone || !IS_STRING(entry->key)) continue;
            const char* name = AS_CSTRING(entry->key);
            if (strcmp(name, "key") == 0) keyFn = entry->value;
            else if (strcmp(name, "default") == 0) defaultValue = entry->value;
            else {
                runtimeError("TypeError: %s() got an unexpected keyword argument '%s'.", fnName, name);
                return false;
            }
        }
        Value result = builtinExtremeWithKey(iterable, keyFn, defaultValue, wantMax);
        if (vm.exceptionRaised) return false;
        vm.stackTop -= posArgCount;
        push(result);
        return true;
    }

    if (strcmp(fnName, "sorted") == 0) {
        Value slots[3]={NONE_VAL,NONE_VAL,BOOL_VAL(false)};
        bool filled[3]={false,false,false};
        if (posArgCount>3) {
            runtimeError("TypeError: sorted() expected at most 3 arguments.");
            return false;
        }
        for(int i=0;i<posArgCount;i++) {
            slots[i]=vm.stackTop[-posArgCount+i];
            filled[i]=true;
        }
        for(int i=0;i<kwDict->capacity;i++) {
            DictEntry* entry=&kwDict->entries[i];
            if (!entry->isOccupied || entry->isTombstone || !IS_STRING(entry->key)) continue;
            const char* name=AS_CSTRING(entry->key);
            int idx=-1;
            if (strcmp(name,"iterable")==0) idx=0;
            else if(strcmp(name,"key")==0) idx=1;
            else if(strcmp(name,"reverse")==0) idx=2;
            else {
                runtimeError("TypeError: sorted() got unexpected keyword argument '%s'.",name);
                return false;
            }
            if (filled[idx]) {
                runtimeError("TypeError: sorted() duplicate argument '%s'.",name);
                return false;
            }
            slots[idx]=entry->value;
            filled[idx]=true;
        }
        if (!filled[0]) {
            runtimeError("TypeError: sorted() missing iterable.");
            return false;
        }
        int total=(filled[2]?3:(filled[1]?2:1));
        vm.stackTop-=posArgCount;
        for(int i=0;i<total;i++) push(slots[i]);
        return callValue(OBJ_VAL(nat),total);
    }
    if (strcmp(fnName, "open") == 0) {
        // open(file, mode='r', buffering=-1, encoding=None)
        Value slots[4] = {NONE_VAL, OBJ_VAL(copyString("r", 1)), NONE_VAL, NONE_VAL};
        bool filled[4] = {false, false, false, false};
        for (int i = 0; i < posArgCount && i < 4; i++) {
            slots[i] = vm.stackTop[-posArgCount + i];
            filled[i] = true;
        }
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
            ObjString* k = AS_STRING(entry->key);
            int p = -1;
            if (strcmp(objStringChars(k), "file") == 0 || strcmp(objStringChars(k), "path") == 0) p = 0;
            else if (strcmp(objStringChars(k), "mode") == 0) p = 1;
            else if (strcmp(objStringChars(k), "buffering") == 0) p = 2;
            else if (strcmp(objStringChars(k), "encoding") == 0) p = 3;
            else if (strcmp(objStringChars(k), "errors") == 0 || strcmp(objStringChars(k), "newline") == 0 ||
                     strcmp(objStringChars(k), "closefd") == 0 || strcmp(objStringChars(k), "opener") == 0) {
                continue;
            } else {
                runtimeError("TypeError: open() got an unexpected keyword argument '%s'", objStringChars(k));
                return false;
            }
            if (p >= 0) {
                if (filled[p]) {
                    runtimeError("TypeError: open() got multiple values for argument '%s'", objStringChars(k));
                    return false;
                }
                slots[p] = entry->value;
                filled[p] = true;
            }
        }
        if (!filled[0]) {
            runtimeError("TypeError: open() missing required argument 'file'");
            return false;
        }
        int total = 1;
        if (filled[3] || IS_STRING(slots[3])) total = 4;
        else if (filled[2] || !IS_NONE(slots[2])) total = 3;
        else if (filled[1] || (IS_STRING(slots[1]) && strcmp(AS_CSTRING(slots[1]), "r") != 0)) total = 2;

        vm.stackTop -= posArgCount;
        for (int i = 0; i < total; i++) {
            push(slots[i]);
        }
        return callValue(OBJ_VAL(nat), total);
    } else if (strcmp(fnName, "makedirs") == 0) {
        // makedirs(name, mode=511, exist_ok=False)
        Value slots[3] = {NONE_VAL, INT_VAL(511), BOOL_VAL(false)};
        bool filled[3] = {false, false, false};
        for (int i = 0; i < posArgCount && i < 3; i++) {
            slots[i] = vm.stackTop[-posArgCount + i];
            filled[i] = true;
        }
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
            ObjString* k = AS_STRING(entry->key);
            int p = -1;
            if (strcmp(objStringChars(k), "name") == 0 || strcmp(objStringChars(k), "path") == 0) p = 0;
            else if (strcmp(objStringChars(k), "mode") == 0) p = 1;
            else if (strcmp(objStringChars(k), "exist_ok") == 0) p = 2;
            else {
                runtimeError("TypeError: os.makedirs() got an unexpected keyword argument '%s'", objStringChars(k));
                return false;
            }
            if (p >= 0) {
                if (filled[p]) {
                    runtimeError("TypeError: os.makedirs() got multiple values for argument '%s'", objStringChars(k));
                    return false;
                }
                slots[p] = entry->value;
                filled[p] = true;
            }
        }
        if (!filled[0]) {
            runtimeError("TypeError: os.makedirs() missing required argument 'name'");
            return false;
        }
        int total = filled[2] ? 3 : (filled[1] ? 2 : 1);
        vm.stackTop -= posArgCount;
        for (int i = 0; i < total; i++) {
            push(slots[i]);
        }
        return callValue(OBJ_VAL(nat), total);
    } else if (strcmp(fnName, "mkdir") == 0) {
        // mkdir(path, mode=511)
        Value slots[2] = {NONE_VAL, INT_VAL(511)};
        bool filled[2] = {false, false};
        for (int i = 0; i < posArgCount && i < 2; i++) {
            slots[i] = vm.stackTop[-posArgCount + i];
            filled[i] = true;
        }
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
            ObjString* k = AS_STRING(entry->key);
            int p = -1;
            if (strcmp(objStringChars(k), "path") == 0 || strcmp(objStringChars(k), "name") == 0) p = 0;
            else if (strcmp(objStringChars(k), "mode") == 0) p = 1;
            else {
                runtimeError("TypeError: os.mkdir() got an unexpected keyword argument '%s'", objStringChars(k));
                return false;
            }
            if (p >= 0) {
                if (filled[p]) {
                    runtimeError("TypeError: os.mkdir() got multiple values for argument '%s'", objStringChars(k));
                    return false;
                }
                slots[p] = entry->value;
                filled[p] = true;
            }
        }
        if (!filled[0]) {
            runtimeError("TypeError: os.mkdir() missing required argument 'path'");
            return false;
        }
        int total = filled[1] ? 2 : 1;
        vm.stackTop -= posArgCount;
        for (int i = 0; i < total; i++) {
            push(slots[i]);
        }
        return callValue(OBJ_VAL(nat), total);
    } else if (strcmp(fnName, "round") == 0) {
        Value slots[2] = {NONE_VAL, NONE_VAL};
        bool filled[2] = {false, false};
        for (int i = 0; i < posArgCount && i < 2; i++) {
            slots[i] = vm.stackTop[-posArgCount + i];
            filled[i] = true;
        }
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
            ObjString* k = AS_STRING(entry->key);
            int p = -1;
            if (strcmp(objStringChars(k), "number") == 0 || strcmp(objStringChars(k), "x") == 0) p = 0;
            else if (strcmp(objStringChars(k), "ndigits") == 0) p = 1;
            else {
                runtimeError("TypeError: round() got an unexpected keyword argument '%s'", objStringChars(k));
                return false;
            }
            if (p >= 0) {
                slots[p] = entry->value;
                filled[p] = true;
            }
        }
        int total = filled[1] ? 2 : 1;
        vm.stackTop -= posArgCount;
        for (int i = 0; i < total; i++) push(slots[i]);
        return callValue(OBJ_VAL(nat), total);
    } else if (strcmp(fnName, "ArgumentParser") == 0) {
        Value slots[3] = {NONE_VAL, NONE_VAL, NONE_VAL};
        for (int i = 0; i < posArgCount && i < 3; i++) {
            slots[i] = vm.stackTop[-posArgCount + i];
        }
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied || !IS_STRING(entry->key)) continue;
            ObjString* k = AS_STRING(entry->key);
            int p = -1;
            if (strcmp(objStringChars(k), "prog") == 0) p = 0;
            else if (strcmp(objStringChars(k), "description") == 0) p = 1;
            else if (strcmp(objStringChars(k), "epilog") == 0) p = 2;
            if (p >= 0) {
                slots[p] = entry->value;
            }
        }
        vm.stackTop -= posArgCount;
        push(slots[0]); push(slots[1]); push(slots[2]);
        return callValue(OBJ_VAL(nat), 3);
    } else {
        if (pyTryDelegateNativeKw(nat, kwDict, posArgCount)) return true;
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* entry = &kwDict->entries[i];
            if (!entry->isOccupied) continue;
            push(entry->value);
            posArgCount++;
        }
        return callValue(OBJ_VAL(nat), posArgCount);
    }
}

bool vmExecuteCallKw(int posArgCount) {
    Value kwVal = pop();
    if (!IS_DICT(kwVal)) {
        runtimeError("Keyword arguments must be a dictionary.");
        return false;
    }
    ObjDict* kwDict = AS_DICT(kwVal);
    /* KI-27 (T31): kwDict is popped into this C local and every later
     * allocation (userKwargs, newInstance, delegate paths) can GC it -
     * park it in the VM-slot root (overwritten by the next OP_CALL_KW,
     * so retention is bounded; see vm.h). */
    vm.kwCallDict = kwVal;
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
    } else if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLASS) {
        ObjClass* klass = AS_CLASS(callee);
        ObjInstance* instance = newInstance(klass);
        isBoundMethod = true;
        boundReceiver = OBJ_VAL(instance);
        vm.stackTop[-posArgCount - 1] = boundReceiver;

        if (klass->initializer != NULL) {
            closure = klass->initializer;
        } else {
            Value initializer;
            if (tableGet(&klass->methods, vm.initString, &initializer)) {
                klass->initializer = AS_CLOSURE(initializer);
                closure = klass->initializer;
            } else {
                if (posArgCount != 0 || kwDict->count != 0) {
                    if (strcmp(objStringChars(klass->name), "Namespace") == 0) {
                        for (int i = 0; i < kwDict->capacity; i++) {
                            DictEntry* e = &kwDict->entries[i];
                            if (!e->isOccupied || !IS_STRING(e->key)) continue;
                            /* P1-4: growing define helper + table fallback. */
                            if (!instanceDefineField(instance, AS_STRING(e->key), e->value)) {
                                tableSet(&instance->fields, AS_STRING(e->key), e->value);
                            }
                        }
                        return true;
                    }
                    runtimeError("Expected 0 arguments for '%s' constructor.", objStringChars(klass->name));
                    return false;
                }
                return true;
            }
        }
    } else if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_NATIVE) {
        return executeNativeCallKw(AS_NATIVE(callee), kwDict, posArgCount);
    } else if (IS_DICT(callee) && AS_DICT(callee)->isPyHandle) {
        return pyHandleCallKw(callee, kwDict, posArgCount);
    } else {
        runtimeError("Callee does not support keyword arguments.");
        return false;
    }

    ObjFunction* fn = closure->function;
    int extraVarCount = (fn->hasVarargs ? 1 : 0) + (fn->hasKwargs ? 1 : 0);
    int fixedPosCount = fn->arity - extraVarCount;

    int allowedPosCount = fn->kwOnlyStart >= 0 ? fn->kwOnlyStart : fixedPosCount;
    if (!fn->hasVarargs && posArgCount > allowedPosCount) {
        runtimeError("TypeError: %s() takes %d positional argument%s but %d %s given",
                     fn->name ? objStringChars(fn->name) : "function",
                     allowedPosCount, allowedPosCount == 1 ? "" : "s",
                     posArgCount, posArgCount == 1 ? "was" : "were");
        return false;
    }

    Value slots[MAX_FUNCTION_PARAMS];
    bool slotFilled[MAX_FUNCTION_PARAMS];
    for (int i = 0; i < MAX_FUNCTION_PARAMS; i++) slotFilled[i] = false;

    // 1. Fill positional arguments
    for (int i = 0; i < posArgCount && i < fixedPosCount; i++) {
        if (i < MAX_FUNCTION_PARAMS) {
            slots[i] = vm.stackTop[-posArgCount + i];
            slotFilled[i] = true;
        }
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
                memcmp(objStringChars(fn->paramNames[p]), objStringChars(kStr), kStr->length) == 0) {
                found = p;
                break;
            }
        }
        if (found != -1) {
            if (found < fn->posOnlyCount) {
                if (fn->hasKwargs) pop();
                runtimeError("TypeError: %s() got some positional-only arguments passed as keyword arguments: '%s'",
                             fn->name ? objStringChars(fn->name) : "function", objStringChars(kStr));
                return false;
            }
            if (slotFilled[found]) {
                if (fn->hasKwargs) pop();
                runtimeError("TypeError: %s() got multiple values for argument '%s'",
                             fn->name ? objStringChars(fn->name) : "function", objStringChars(kStr));
                return false;
            }
            slots[found] = entry->value;
            slotFilled[found] = true;
        } else if (fn->hasKwargs) {
            dictSet(userKwargs, entry->key, entry->value);
        } else {
            if (fn->hasKwargs) pop();
            runtimeError("TypeError: unexpected keyword argument '%s'.", objStringChars(kStr));
            return false;
        }
    }

    // 4. Fill defaults or error on missing required
    for (int i = 0; i < fixedPosCount; i++) {
        if (!slotFilled[i]) {
            int missingFromEnd = fixedPosCount - 1 - i;
            int defIdx = fn->kwOnlyStart >= 0 ? fn->defaultForParam[i] :
                         (missingFromEnd < fn->defaultCount ?
                          fn->defaultCount - 1 - missingFromEnd : -1);
            if (defIdx >= 0 && defIdx < fn->defaultCount) {
                slots[i] = fn->defaults[defIdx];
                slotFilled[i] = true;
            } else {
                if (fn->hasKwargs) pop();
                const char* pname = (i < fn->paramNameCount && fn->paramNames[i]) ? objStringChars(fn->paramNames[i]) : "arg";
                runtimeError("TypeError: missing required argument '%s'.", pname);
                return false;
            }
        }
    }

    // 5. Fill *args if present
    if (fn->hasVarargs) {
        int varargsIdx = fixedPosCount;
        ObjList* varList = newList();
        push(OBJ_VAL(varList));
        if (posArgCount > fixedPosCount) {
            int extra = posArgCount - fixedPosCount;
            Value* extraStart = vm.stackTop - posArgCount + fixedPosCount;
            for (int i = 0; i < extra; i++) {
                writeValueArray(&varList->items, extraStart[i]);
            }
        }
        pop(); // pop varList
        slots[varargsIdx] = OBJ_VAL(varList);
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
    if (isBoundMethod) vm.stackTop[-posArgCount - 1] = boundReceiver;
    vm.stackTop -= posArgCount;
    for (int i = 0; i < fn->arity; i++) push(slots[i]);
    return vmSetupCallFrame(closure, fn->arity);
}

bool vmExecuteInvokeKw(ObjString* method, int argCount) {
    Value receiver = vm.stackTop[-argCount - 2];
    Value fnVal = NONE_VAL;

    if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        if (!tableGet(&mod->globals, method, &fnVal)) {
            return pyHandleInvokeKw(receiver, method, argCount);
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallKw(argCount);
    } else if (IS_DICT(receiver) && AS_DICT(receiver)->isPyHandle) {
        return pyHandleInvokeKw(receiver, method, argCount);
    } else if (IS_INSTANCE(receiver)) {
        ObjInstance* inst = AS_INSTANCE(receiver);
        bool found = tableGet(&inst->fields, method, &fnVal);
        if (!found) {
            for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
                if (tableGet(&k->methods, method, &fnVal)) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            ObjString* gaName = copyString("__getattr__", 11);
            push(OBJ_VAL(gaName));
            Value gaMethod = NONE_VAL;
            bool hasGa = false;
            for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
                if (tableGet(&k->methods, gaName, &gaMethod)) {
                    hasGa = true;
                    break;
                }
            }
            pop();
            if (hasGa) {
                push(receiver);
                push(OBJ_VAL(method));
                if (callValue(gaMethod, 1)) {
                    if (run() == INTERPRET_OK) {
                        fnVal = pop();
                        found = true;
                    }
                }
            }
        }
        if (!found) {
            runtimeError("Undefined property '%s'.", objStringChars(method));
            return false;
        }
        vm.stackTop[-argCount - 2] = IS_CLOSURE(fnVal) ? OBJ_VAL(newBoundMethod(receiver, AS_CLOSURE(fnVal))) : fnVal;
        return vmExecuteCallKw(argCount);
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (!tableGet(&klass->methods, method, &fnVal)) {
            runtimeError("Undefined method '%s'.", objStringChars(method));
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallKw(argCount);
    } else {
        /* Fallback: list / dict / string built-in methods via callObjectMethod.
         * Stack layout: [receiver_slot, pos_arg0..N, kwargs_dict]
         * argCount = number of positional args pushed before the dict.
         * The kwargs_dict is always at vm.stackTop[-1].
         * We flatten kwargs as extra positional args for callObjectMethod. */

        /* Collect positional args (if any) */
        Value posArgs[MAX_FUNCTION_PARAMS];
        int totalArgs = argCount;
        for (int i = 0; i < argCount && i < MAX_FUNCTION_PARAMS; i++) {
            posArgs[i] = vm.stackTop[-argCount - 1 + i]; /* positional args */
        }

        /* The kwargs dict is at stackTop[-1] */
        Value kwDictVal = vm.stackTop[-1];
        if (IS_ARG_PARSER(receiver) || (IS_STRING(receiver) && strcmp(objStringChars(method), "format") == 0)) {
            if (totalArgs < MAX_FUNCTION_PARAMS) {
                posArgs[totalArgs++] = kwDictVal;
            }
        } else if (IS_DICT(kwDictVal) && totalArgs < MAX_FUNCTION_PARAMS) {
            ObjDict* kwd = AS_DICT(kwDictVal);
            /* Check for "reverse" keyword — the only kwarg currently dispatched
             * to a built-in method. Extend to others as needed. */
            for (int i = 0; i < kwd->capacity && totalArgs < MAX_FUNCTION_PARAMS; i++) {
                DictEntry* e = &kwd->entries[i];
                if (!e->isOccupied) continue;
                posArgs[totalArgs++] = e->value;
            }
        }

        if (IS_LIST(receiver) && strcmp(method->chars,"sort")==0) {
            Value slots[2]={NONE_VAL,BOOL_VAL(false)};
            bool filled[2]={false,false};
            if (argCount>2) {
                runtimeError("TypeError: list.sort() expected at most 2 arguments.");
                return false;
            }
            for(int i=0;i<argCount;i++) {
                slots[i]=posArgs[i];
                filled[i]=true;
            }
            if (!IS_DICT(kwDictVal)) {
                runtimeError("TypeError: list.sort() invalid keyword dictionary.");
                return false;
            }
            ObjDict* kwd=AS_DICT(kwDictVal);
            for(int i=0;i<kwd->capacity;i++) {
                DictEntry* entry=&kwd->entries[i];
                if (!entry->isOccupied || entry->isTombstone || !IS_STRING(entry->key)) continue;
                const char* name=AS_CSTRING(entry->key);
                int idx=-1;
                if (strcmp(name,"key")==0) idx=0;
                else if(strcmp(name,"reverse")==0) idx=1;
                else {
                    runtimeError("TypeError: list.sort() unexpected keyword '%s'.",name);
                    return false;
                }
                if (filled[idx]) {
                    runtimeError("TypeError: list.sort() duplicate argument '%s'.",name);
                    return false;
                }
                slots[idx]=entry->value;
                filled[idx]=true;
            }
            Value result;
            int count=filled[1]?2:(filled[0]?1:0);
            if (!callObjectMethod(receiver,method,count,slots,&result)) return false;
            vm.stackTop-=argCount+2;
            push(result);
            return true;
        }
        Value result;
        if (callObjectMethod(receiver, method, totalArgs, posArgs, &result)) {
            vm.stackTop -= argCount + 2;   /* pop receiver + pos_args + dict */
            push(result);
            return true;
        }
        return false;   /* callObjectMethod already called runtimeError */
    }
}

bool vmExecuteInvokeVarargs(ObjString* method, int argCount) {
    Value receiver = vm.stackTop[-argCount - 2];
    Value fnVal = NONE_VAL;

    if (IS_MODULE(receiver)) {
        ObjModule* mod = AS_MODULE(receiver);
        if (!tableGet(&mod->globals, method, &fnVal)) {
            runtimeError("Module '%s' has no function '%s'.", objStringChars(mod->name), objStringChars(method));
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallVarargs(argCount);
    } else if (IS_INSTANCE(receiver)) {
        ObjInstance* inst = AS_INSTANCE(receiver);
        bool found = tableGet(&inst->fields, method, &fnVal);
        if (!found) {
            for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
                if (tableGet(&k->methods, method, &fnVal)) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            ObjString* gaName = copyString("__getattr__", 11);
            push(OBJ_VAL(gaName));
            Value gaMethod = NONE_VAL;
            bool hasGa = false;
            for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
                if (tableGet(&k->methods, gaName, &gaMethod)) {
                    hasGa = true;
                    break;
                }
            }
            pop();
            if (hasGa) {
                push(receiver);
                push(OBJ_VAL(method));
                if (callValue(gaMethod, 1) && run() == INTERPRET_OK) {
                    fnVal = pop();
                    found = true;
                }
            }
        }
        if (!found) {
            runtimeError("Undefined property '%s'.", objStringChars(method));
            return false;
        }
        vm.stackTop[-argCount - 2] = IS_CLOSURE(fnVal) ? OBJ_VAL(newBoundMethod(receiver, AS_CLOSURE(fnVal))) : fnVal;
        return vmExecuteCallVarargs(argCount);
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (!tableGet(&klass->methods, method, &fnVal)) {
            runtimeError("Undefined method '%s'.", objStringChars(method));
            return false;
        }
        vm.stackTop[-argCount - 2] = fnVal;
        return vmExecuteCallVarargs(argCount);
    } else {
        /* Fallback: list / dict / string built-in methods via callObjectMethod */
        Value result;
        if (callObjectMethod(receiver, method, argCount, vm.stackTop - argCount, &result)) {
            vm.stackTop -= argCount + 2;
            push(result);
            return true;
        }
        return false;   /* callObjectMethod already called runtimeError */
    }
}
