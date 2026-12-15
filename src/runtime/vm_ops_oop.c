#include "rudy/runtime/vm_internal.h"
#include "rudy/polyglot/python_bridge.h"

bool vmExecuteGetProperty(ObjString* name) {
    Value receiver = peek(0);

    if (IS_LAZY_MODULE(receiver)) {
        ObjLazyModule* deferred = AS_LAZY_MODULE(receiver);
        if (vmResolveLazyModule(deferred) == NULL) return false;
        Value value;
        if (tableGet(&deferred->loaded->globals, name, &value)) {
            vm.stackTop[-1] = value;
            return true;
        }
        value = pyModuleResolveAttr(deferred->loaded, name);
        if (!IS_NONE(value)) {
            vm.stackTop[-1] = value;
            return true;
        }
        runtimeError("AttributeError: module '%s' has no attribute '%s'.",
                     objStringChars(deferred->name), objStringChars(name));
        return false;
    }

    if (IS_TYPE_ALIAS(receiver)) {
        ObjTypeAlias* alias = AS_TYPE_ALIAS(receiver);
        const char* property = objStringChars(name);
        if (strcmp(property, "__name__") == 0) {
            vm.stackTop[-1] = OBJ_VAL(alias->name);
            return true;
        }
        if (strcmp(property, "__type_params__") == 0) {
            ObjTuple* empty = newTuple(0);
            vm.stackTop[-1] = OBJ_VAL(empty);
            return true;
        }
        if (strcmp(property, "__value__") == 0) {
            if (!alias->evaluated) {
                if (alias->evaluating) {
                    runtimeError("RecursionError: recursive type alias evaluation.");
                    return false;
                }
                alias->evaluating = true;
                Value result = vmInvokeCallable(alias->resolver, 0, NULL);
                if (vm.exceptionRaised) {
                    alias->evaluating = false;
                    return false;
                }
                alias->cached = result;
                gcWriteBarrier((Obj*)alias, result);
                alias->evaluated = true;
                alias->evaluating = false;
            }
            vm.stackTop[-1] = alias->cached;
            return true;
        }
        runtimeError("AttributeError: TypeAliasType object has no attribute '%s'.", property);
        return false;
    }

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        ObjClass* _mstart_curKlass = instance->klass;
        for (int _idx_curKlass = 0; _idx_curKlass < _mstart_curKlass->mroCount; _idx_curKlass++) {
            ObjClass* curKlass = _mstart_curKlass->mro[_idx_curKlass];
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->getter)) {
                        runtimeError("Unreadable attribute '%s'.", objStringChars(name));
                        return false;
                    }
                    return callValue(prop->getter, 0);
                }
                if (IS_INSTANCE(propVal)) {
                    ObjInstance* desc = AS_INSTANCE(propVal);
                    Value getMethod = NONE_VAL;
                    ObjString* getName = copyString("__get__", 7);
                    push(OBJ_VAL(getName));
                    bool hasGet = false;
                    for (int _mroIdx_dk = 0; _mroIdx_dk < (desc->klass)->mroCount; _mroIdx_dk++) { ObjClass* dk = (desc->klass)->mro[_mroIdx_dk];
                        if (tableGet(&dk->methods, getName, &getMethod)) {
                            hasGet = true;
                            break;
                        }
                    }
                    pop();
                    if (hasGet) {
                        pop();
                        push(propVal);
                        push(receiver);
                        push(OBJ_VAL(curKlass));
                        if (callValue(getMethod, 2)) {
                            if (run() == INTERPRET_OK) {
                                return true;
                            }
                        }
                        return false;
                    }
                }
                break;
            }
            }
        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                vm.stackTop[-1] = instance->fieldVals[i];
                return true;
            }
        }
        if (instance->fields.count > 0) {
            Value value;
            if (tableGet(&instance->fields, name, &value)) {
                vm.stackTop[-1] = value;
                return true;
            }
        }
        // P1-3: method-as-value fetch through the generation-guarded cache.
        // Replaces the 1-entry lastGetProp memo + 4-slot picTable scan; a
        // valid generation guarantees the entry is fresh (every method-table
        // mutation bumps the generation), so the raw cached value is used.
        Value value = NONE_VAL;
        bool haveMethod = false;
        MicMethodEntry* micE = vmMicMethodProbe(instance->klass, name);
        if (micE != NULL && micE->gen == vm.methodGen) {
            value = micE->method;
            haveMethod = true;
        }
        if (!haveMethod && tableGet(&instance->klass->methods, name, &value)) {
            vmMicMethodRecord(instance->klass, name, value);
            haveMethod = true;
        }
        if (haveMethod) {
            pop();
            if (IS_CLOSURE(value)) {
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(value));
                push(OBJ_VAL(bound));
            } else {
                push(value);
            }
            return true;
        }

        if (name->length != 11 || memcmp(objStringChars(name), "__getattr__", 11) != 0) {
            ObjClass* _mstart_gaKlass = instance->klass;
        for (int _idx_gaKlass = 0; _idx_gaKlass < _mstart_gaKlass->mroCount; _idx_gaKlass++) {
            ObjClass* gaKlass = _mstart_gaKlass->mro[_idx_gaKlass];
                Value getattrMethod;
                ObjString* getattrName = copyString("__getattr__", 11);
                if (tableGet(&gaKlass->methods, getattrName, &getattrMethod)) {
                    if (IS_CLOSURE(getattrMethod)) {
                        push(OBJ_VAL(name));
                        return callValue(getattrMethod, 1);
                    }
                    break;
                }
                }
        }

        runtimeError("Undefined property '%s'.", objStringChars(name));
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (strcmp(objStringChars(name), "__name__") == 0) {
            pop();
            push(OBJ_VAL(klass->name));
            return true;
        }
        if (strcmp(objStringChars(name), "__base__") == 0) {
            pop();
            push(klass->superclass ? OBJ_VAL(klass->superclass) : NONE_VAL);
            return true;
        }
        if (strcmp(objStringChars(name), "__mro__") == 0) {
            /* Return immutable class MRO rather than a copied list. Source
               class stays on VM stack as the temporary tuple is allocated. */
            ObjTuple* mro = newTuple(klass->mroCount);
            push(OBJ_VAL(mro));
            for (int i = 0; i < klass->mroCount; ++i) {
                mro->items.values[i] = OBJ_VAL(klass->mro[i]);
            }
            pop();
            pop();
            push(OBJ_VAL(mro));
            return true;
        }
        Value value;
        if (tableGet(&klass->methods, name, &value)) {
            pop();
            push(value);
            return true;
        }
        runtimeError("Class '%s' has no attribute '%s'.", objStringChars(klass->name), objStringChars(name));
        return false;
    } else if (IS_RECORD(receiver)) {
        ObjRecord* rec = AS_RECORD(receiver);
        for (int i = 0; i < rec->def->fieldCount; i++) {
            if (rec->def->fieldNames[i] == name) {
                pop();
                push(rec->fields[i]);
                return true;
            }
        }
        runtimeError("Undefined record field '%s'.", objStringChars(name));
        return false;
    } else if (IS_MODULE(receiver)) {
        ObjModule* module = AS_MODULE(receiver);
        Value value;
        if (tableGet(&module->globals, name, &value)) {
            pop();
            push(value);
            return true;
        }
        value = pyModuleResolveAttr(module, name);
        if (!IS_NONE(value)) {
            pop();
            push(value);
            return true;
        }
        runtimeError("Module has no attribute '%s'.", objStringChars(name));
        return false;
    } else if (IS_ENUM(receiver)) {
        ObjEnum* ed = AS_ENUM(receiver);
        Value val;
        if (tableGet(&ed->values, name, &val)) {
            pop();
            push(val);
            return true;
        }
        runtimeError("Enum '%s' has no member '%s'.", objStringChars(ed->name), objStringChars(name));
        return false;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value val;
        if (dictGetByCString(dict, objStringChars(name), &val)) {
            pop();
            push(val);
            return true;
        }
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            Value getArgs[2] = { receiver, OBJ_VAL(name) };
            Value attrVal = pythonGetAttrNative(2, getArgs);
            if (!IS_NONE(attrVal)) {
                dictSet(dict, OBJ_VAL(name), attrVal);
                pop();
                push(attrVal);
                return true;
            }
        }
    }

    Value result;
    if (callObjectMethod(receiver, name, 0, NULL, &result)) {
        pop();
        push(result);
        return true;
    }
    /* Method dispatchers for primitive receivers may return false without
       raising. Python attribute reads must raise catchable AttributeError. */
    /* Rudy's type() currently exposes __name__ through a synthetic
       property fallback; preserve that existing path until type objects
       are represented natively. All other missing attributes must raise. */
    if (!vm.exceptionRaised && strcmp(objStringChars(name), "__name__") != 0) {
        runtimeError("AttributeError: object has no attribute '%s'.", objStringChars(name));
    }
    return false;
}

bool vmExecuteSetProperty(ObjString* name) {
    Value receiver = peek(1);
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        Value value = peek(0);
        ObjClass* _mstart_curKlass = instance->klass;
        for (int _idx_curKlass = 0; _idx_curKlass < _mstart_curKlass->mroCount; _idx_curKlass++) {
            ObjClass* curKlass = _mstart_curKlass->mro[_idx_curKlass];
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->setter)) {
                        runtimeError("can't set attribute '%s'.", objStringChars(name));
                        return false;
                    }
                    return callValue(prop->setter, 1);
                }
                if (IS_INSTANCE(propVal)) {
                    ObjInstance* desc = AS_INSTANCE(propVal);
                    Value setMethod = NONE_VAL;
                    ObjString* setName = copyString("__set__", 7);
                    push(OBJ_VAL(setName));
                    bool hasSet = false;
                    for (int _mroIdx_dk = 0; _mroIdx_dk < (desc->klass)->mroCount; _mroIdx_dk++) { ObjClass* dk = (desc->klass)->mro[_mroIdx_dk];
                        if (tableGet(&dk->methods, setName, &setMethod)) {
                            hasSet = true;
                            break;
                        }
                    }
                    pop();
                    if (hasSet) {
                        pop(); // value
                        pop(); // receiver
                        push(propVal); // descriptor
                        push(receiver); // instance
                        push(value); // value
                        if (callValue(setMethod, 2)) {
                            if (run() == INTERPRET_OK) {
                                pop();
                                push(value);
                                return true;
                            }
                        }
                        return false;
                    }
                }
                break;
            }
            }

        // __slots__ enforcement
        ObjClass* slotKlass = instance->klass;
        bool hasSlots = false;
        bool slotAllowed = false;
        ObjString* slotsName = copyString("__slots__", 9);
        push(OBJ_VAL(slotsName));
        for (int _idx = 0; _idx < slotKlass->mroCount; _idx++) {
            ObjClass* current_slotKlass = slotKlass->mro[_idx];
            Value slotsVal;
            if (tableGet(&current_slotKlass->methods, slotsName, &slotsVal)) {
                hasSlots = true;
                if (IS_LIST(slotsVal)) {
                    ObjList* sl = AS_LIST(slotsVal);
                    for (int s = 0; s < sl->items.count; s++) {
                        if (IS_STRING(sl->items.values[s])) {
                            ObjString* item = AS_STRING(sl->items.values[s]);
                            if (item->length == name->length && memcmp(objStringChars(item), objStringChars(name), name->length) == 0) {
                                slotAllowed = true;
                                break;
                            }
                        }
                    }
                }
                break;
            }
        }
        pop();
        if (hasSlots && !slotAllowed) {
            runtimeError("'%s' object has no attribute '%s' (not in __slots__).", objStringChars(instance->klass->name), objStringChars(name));
            return false;
        }

        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                instance->fieldVals[i] = value;
                gcWriteBarrier((Obj*)instance, value);
                vm.stackTop -= 2;
                push(value);
                return true;
            }
        }
        if (instanceDefineField(instance, name, value)) { /* P1-4: exact-fit storage, inline up to MAX_INSTANCE_FIELDS */
            gcWriteBarrier((Obj*)instance, value);
            vm.stackTop -= 2;
            push(value);
            return true;
        }
        tableSet(&instance->fields, name, value);
        gcWriteBarrier((Obj*)instance, value);
        vm.stackTop -= 2;
        push(value);
        return true;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value value = peek(0);
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            Value setArgs[3] = { receiver, OBJ_VAL(name), value };
            pythonSetAttrNative(3, setArgs);
        }
        dictSet(dict, OBJ_VAL(name), value);
        vm.stackTop -= 2;
        push(value);
        return true;
    } else if (IS_RECORD(receiver)) {
        ObjRecord* rec = AS_RECORD(receiver);
        for (int i = 0; i < rec->def->fieldCount; i++) {
            if (rec->def->fieldNames[i] == name) {
                rec->fields[i] = peek(0);
                Value value = pop();
                pop();
                push(value);
                return true;
            }
        }
        runtimeError("Undefined record field '%s'.", objStringChars(name));
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        Value value = peek(0);
        tableSet(&klass->methods, name, value);
        vmInvalidateMethodCaches(); // P1-3: class method table mutated
        gcWriteBarrier((Obj*)klass, value);
        if (IS_INSTANCE(value)) {
            ObjInstance* desc = AS_INSTANCE(value);
            Value setNameMethod = NONE_VAL;
            ObjString* snName = copyString("__set_name__", 12);
            push(OBJ_VAL(snName));
            bool hasSetName = false;
            for (int _mroIdx_dk = 0; _mroIdx_dk < (desc->klass)->mroCount; _mroIdx_dk++) { ObjClass* dk = (desc->klass)->mro[_mroIdx_dk];
                if (tableGet(&dk->methods, snName, &setNameMethod)) {
                    hasSetName = true;
                    break;
                }
            }
            pop();
            if (hasSetName) {
                push(value);
                push(receiver);
                push(OBJ_VAL(name));
                if (callValue(setNameMethod, 2)) {
                    if (run() == INTERPRET_OK) {
                        pop();
                    }
                }
            }
        }
        vm.stackTop -= 2;
        push(value);
        return true;
    }
    runtimeError("Only instances and classes have fields.");
    return false;
}

static bool calculateMRO(ObjClass* cls) {
    int capacity = 8;
    int count = 0;
    ObjClass** mro = ALLOCATE(ObjClass*, capacity);
    mro[count++] = cls;
    
    if (cls->baseCount == 0) {
        if (cls->mro != NULL) FREE_ARRAY(ObjClass*, cls->mro, cls->mroCount);
        cls->mro = mro;
        cls->mroCount = count;
        return true;
    }
    
    if (cls->baseCount == 1 && cls->bases[0]->mroCount > 0) {
        int baseMro = cls->bases[0]->mroCount;
        mro = GROW_ARRAY(ObjClass*, mro, capacity, count + baseMro);
        for(int i=0; i<baseMro; i++) mro[count++] = cls->bases[0]->mro[i];
        if (cls->mro != NULL) FREE_ARRAY(ObjClass*, cls->mro, cls->mroCount);
        cls->mro = mro;
        cls->mroCount = count;
        return true;
    }
    
    int numLists = cls->baseCount + 1;
    typedef struct {
        ObjClass** classes;
        int length;
        int index;
    } MROList;
    MROList* lists = ALLOCATE(MROList, numLists);
    
    for (int i = 0; i < cls->baseCount; i++) {
        lists[i].classes = cls->bases[i]->mro;
        lists[i].length = cls->bases[i]->mroCount;
        lists[i].index = 0;
    }
    lists[cls->baseCount].classes = cls->bases;
    lists[cls->baseCount].length = cls->baseCount;
    lists[cls->baseCount].index = 0;
    
    while (true) {
        bool allEmpty = true;
        for (int i = 0; i < numLists; i++) {
            if (lists[i].index < lists[i].length) {
                allEmpty = false;
                break;
            }
        }
        if (allEmpty) break;
        
        ObjClass* candidate = NULL;
        for (int i = 0; i < numLists; i++) {
            if (lists[i].index >= lists[i].length) continue;
            ObjClass* cand = lists[i].classes[lists[i].index];
            bool inTail = false;
            for (int j = 0; j < numLists; j++) {
                for (int k = lists[j].index + 1; k < lists[j].length; k++) {
                    if (lists[j].classes[k] == cand) {
                        inTail = true;
                        break;
                    }
                }
                if (inTail) break;
            }
            if (!inTail) {
                candidate = cand;
                break;
            }
        }
        
        if (candidate == NULL) {
            FREE_ARRAY(MROList, lists, numLists);
            FREE_ARRAY(ObjClass*, mro, capacity);
            runtimeError("Cannot create a consistent method resolution order (MRO) for bases.");
            return false;
        }
        
        if (capacity < count + 1) {
            int oldCapacity = capacity;
            capacity = GROW_CAPACITY(oldCapacity);
            mro = GROW_ARRAY(ObjClass*, mro, oldCapacity, capacity);
        }
        mro[count++] = candidate;
        
        for (int i = 0; i < numLists; i++) {
            if (lists[i].index < lists[i].length && lists[i].classes[lists[i].index] == candidate) {
                lists[i].index++;
            }
        }
    }
    
    FREE_ARRAY(MROList, lists, numLists);
    if (cls->mro != NULL) FREE_ARRAY(ObjClass*, cls->mro, cls->mroCount);
    /* KI-27 (T31): shrink the count before swapping the pointer so a GC
     * between the two assignments can never overread the new array. */
    if (count < cls->mroCount) cls->mroCount = count;
    cls->mro = mro;
    cls->mroCount = count;
    return true;
}

bool vmExecuteInherit(uint8_t baseCount) {
    vmInvalidateMethodCaches(); // P1-3: MRO build + tableAddAll mutate lookup state
    ObjClass* subclass = AS_CLASS(peek(0));
    
    if (baseCount > 0) {
        /* KI-27 (T31): build the array BEFORE touching the live pair.
         * The old order (count, then ALLOCATE, then bases) let a GC in
         * the allocation window blacken the subclass with
         * (bases=NULL, baseCount=N>0) - stress suite 184 SEGV at
         * address zero. Install with shrink-count/swap/grow-count so
         * every intermediate state is self-consistent. */
        ObjClass** newBases = ALLOCATE(ObjClass*, baseCount);
        for (int i = 0; i < baseCount; i++) {
            Value sup = peek(baseCount - i);
            if (!IS_CLASS(sup)) {
                runtimeError("Superclass must be a class.");
                return false;
            }
            newBases[i] = AS_CLASS(sup);
        }
        if (baseCount < subclass->baseCount) subclass->baseCount = baseCount;
        subclass->bases = newBases;
        subclass->baseCount = baseCount;
        subclass->superclass = newBases[0];
    } else {
        /* Strict Python classes inherit the stable root object by default.
           Preserve legacy .rdy classes' no-implicit-base behavior. */
        bool pythonMode = vm.frameCount > 0 &&
            vm.frames[vm.frameCount - 1].closure != NULL &&
            vm.frames[vm.frameCount - 1].closure->function->isPythonDialect;
        if (pythonMode) {
            ObjString* rootName = copyString("object", 6);
            push(OBJ_VAL(rootName));
            Value root = NONE_VAL;
            bool found = tableGet(&vm.globals, rootName, &root);
            pop();
            if (!found || !IS_CLASS(root)) {
                runtimeError("RuntimeError: Python base class object is unavailable.");
                return false;
            }
            ObjClass** newBases = ALLOCATE(ObjClass*, 1);
            newBases[0] = AS_CLASS(root);
            subclass->bases = newBases;
            subclass->baseCount = 1;
            subclass->superclass = AS_CLASS(root);
        } else {
            subclass->baseCount = 0;
            subclass->bases = NULL;
            subclass->superclass = NULL;
        }
    }
    
    if (!calculateMRO(subclass)) return false;
    
    // tableAddAll should theoretically just copy from all bases, 
    // but with MRO we don't even strictly need tableAddAll for method lookup because we loop over mro.
    // However, for super() and other fast paths, copying from bases in reverse MRO order ensures correct overrides in subclass.methods
    for (int i = subclass->mroCount - 1; i >= 1; i--) {
        tableAddAll(&subclass->mro[i]->methods, &subclass->methods);
    }
    
    Value initSubclass = NONE_VAL;
    ObjString* isName = copyString("__init_subclass__", 17);
    push(OBJ_VAL(isName));
    bool hasInitSub = false;
    
    for (int i = 1; i < subclass->mroCount; i++) {
        ObjClass* sk = subclass->mro[i];
        if (tableGet(&sk->methods, isName, &initSubclass)) {
            hasInitSub = true;
            break;
        }
    }
    pop(); // isName
    
    if (hasInitSub) {
        if (IS_CLOSURE(initSubclass) && AS_CLOSURE(initSubclass)->function->arity == 0) {
            push(OBJ_VAL(subclass));
            if (callValue(initSubclass, 0)) {
                if (run() != INTERPRET_OK) {
                    /* GFI-09: __init_subclass__ raised past this frame.
                     * raiseException() already rewound vm.stackTop into the
                     * enclosing try handler; popping here would consume the
                     * exception instance (or read below vm.stack after an
                     * unhandled raise's resetStack). Bail out - the
                     * OP_INHERIT caller resumes the loop at the handler,
                     * mirroring the OP_INVOKE_KW discipline. */
                    return false;
                }
                pop();
            }
        } else {
            push(OBJ_VAL(subclass->superclass)); // Mock superclass value
            push(OBJ_VAL(subclass));
            if (callValue(initSubclass, 1)) {
                if (run() != INTERPRET_OK) {
                    /* GFI-09: same native-boundary raise contract as the
                     * zero-arity branch above - never pop after the
                     * unwind; let OP_INHERIT resume at the handler. */
                    return false;
                }
                pop();
            }
        }
    }
    
    // Now pop the bases
    for (int i = 0; i < baseCount; i++) {
        // Wait, the stack is: [base1] [base2] ... [baseCount] [subclass]
        // We can just slide the subclass down.
    }
    // Actually, pop subclass
    Value subclassVal = pop();
    for (int i = 0; i < baseCount; i++) pop();
    push(subclassVal);
    
    return true;
}


bool vmExecuteSafeGetProperty(ObjString* name) {
    Value receiver = peek(0);
    if (IS_NONE(receiver)) {
        return true;
    }
    return vmExecuteGetProperty(name);
}

bool vmExecuteCallMethod(ObjString* name, int argCount) {
    Value receiver = peek(argCount);
    Value result;
    if (callObjectMethod(receiver, name, argCount, vm.stackTop - argCount, &result)) {
        if (vm.frameCount == 0) return false;
        if (vm.exceptionRaised) return true;
        vm.stackTop -= (argCount + 1);
        push(result);
        return true;
    }
    return false;
}

bool vmExecuteGetAttr(void) {
    Value nameVal = pop();
    Value receiver = pop();
    if (!IS_STRING(nameVal)) {
        runtimeError("getattr attribute name must be a string.");
        return false;
    }
    ObjString* name = AS_STRING(nameVal);
    push(receiver);
    return vmExecuteGetProperty(name);
}

bool vmExecuteDeleteProperty(ObjString* name) {
    Value receiver = peek(0);
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        ObjClass* _mstart_curKlass = instance->klass;
        for (int _idx_curKlass = 0; _idx_curKlass < _mstart_curKlass->mroCount; _idx_curKlass++) {
            ObjClass* curKlass = _mstart_curKlass->mro[_idx_curKlass];
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->deleter)) {
                        runtimeError("can't delete attribute '%s'.", objStringChars(name));
                        return false;
                    }
                    return callValue(prop->deleter, 0);
                }
                break;
            }
            }
        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                for (int j = i; j < instance->fieldCount - 1; j++) {
                    instance->fieldKeys[j] = instance->fieldKeys[j + 1];
                    instance->fieldVals[j] = instance->fieldVals[j + 1];
                }
                instance->fieldCount--;
                vm.stackTop[-1] = NONE_VAL;
                return true;
            }
        }
        if (!tableDelete(&instance->fields, name)) {
            runtimeError("Undefined property '%s'.", objStringChars(name));
            return false;
        }
        vm.stackTop[-1] = NONE_VAL;
        return true;
    }
    runtimeError("Only instances have deletable properties.");
    return false;
}

bool vmInvokeDunder0(Value receiver, const char* name, Value* outResult) {
    if (!IS_INSTANCE(receiver)) return false;
    ObjInstance* inst = AS_INSTANCE(receiver);
    ObjString* nameStr = copyString(name, (int)strlen(name));
    push(OBJ_VAL(nameStr));
    Value methodVal = NONE_VAL;
    bool found = false;
    for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
        if (tableGet(&k->methods, nameStr, &methodVal)) {
            found = true;
            break;
        }
    }
    pop();
    if (!found) return false;

    push(receiver);
    nameStr = copyString(name, (int)strlen(name));
    if (invokeFromClass(inst->klass, nameStr, 0, true)) {
        if (IS_CLOSURE(methodVal)) {
            ObjClosure* cl = AS_CLOSURE(methodVal);
            if (!cl->function->isGenerator) {
                if (run() == INTERPRET_OK) {
                    if (outResult) *outResult = pop();
                    else pop();
                    return true;
                }
            } else {
                if (outResult) *outResult = pop();
                else pop();
                return true;
            }
        } else {
            if (outResult) *outResult = pop();
            else pop();
            return true;
        }
    }
    return false;
}

bool vmInvokeDunder1(Value receiver, const char* name, Value arg, Value* outResult) {
    if (!IS_INSTANCE(receiver)) return false;
    ObjInstance* inst = AS_INSTANCE(receiver);
    ObjString* nameStr = copyString(name, (int)strlen(name));
    push(OBJ_VAL(nameStr));
    Value methodVal = NONE_VAL;
    bool found = false;
    for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
        if (tableGet(&k->methods, nameStr, &methodVal)) {
            found = true;
            break;
        }
    }
    pop();
    if (!found) return false;

    push(receiver);
    push(arg);
    nameStr = copyString(name, (int)strlen(name));
    if (invokeFromClass(inst->klass, nameStr, 1, true)) {
        if (IS_CLOSURE(methodVal)) {
            if (run() == INTERPRET_OK) {
                if (outResult) *outResult = pop();
                else pop();
                return true;
            }
        } else {
            if (outResult) *outResult = pop();
            else pop();
            return true;
        }
    }
    return false;
}

bool vmInvokeDunder2(Value receiver, const char* name, Value arg1, Value arg2, Value* outResult) {
    if (!IS_INSTANCE(receiver)) return false;
    ObjInstance* inst = AS_INSTANCE(receiver);
    ObjString* nameStr = copyString(name, (int)strlen(name));
    push(OBJ_VAL(nameStr));
    Value methodVal = NONE_VAL;
    bool found = false;
    for (int _mroIdx_k = 0; _mroIdx_k < (inst->klass)->mroCount; _mroIdx_k++) { ObjClass* k = (inst->klass)->mro[_mroIdx_k];
        if (tableGet(&k->methods, nameStr, &methodVal)) {
            found = true;
            break;
        }
    }
    pop();
    if (!found) return false;

    push(receiver);
    push(arg1);
    push(arg2);
    nameStr = copyString(name, (int)strlen(name));
    if (invokeFromClass(inst->klass, nameStr, 2, true)) {
        if (IS_CLOSURE(methodVal)) {
            if (run() == INTERPRET_OK) {
                if (outResult) *outResult = pop();
                else pop();
                return true;
            }
        } else {
            if (outResult) *outResult = pop();
            else pop();
            return true;
        }
    }
    return false;
}
