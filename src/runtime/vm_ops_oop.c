#include "rudy/runtime/vm_internal.h"
#include "rudy/polyglot/python_bridge.h"

bool vmExecuteGetProperty(ObjString* name) {
    Value receiver = peek(0);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        ObjClass* curKlass = instance->klass;
        while (curKlass != NULL) {
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->getter)) {
                        runtimeError("Unreadable attribute '%s'.", name->chars);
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
                    for (ObjClass* dk = desc->klass; dk != NULL; dk = dk->superclass) {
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
            curKlass = curKlass->superclass;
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
        if (vm.lastGetPropClass == instance->klass && vm.lastGetPropName == name) {
            Value cachedMethod;
            if (tableGet(&instance->klass->methods, name, &cachedMethod)) {
                pop();
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(cachedMethod));
                push(OBJ_VAL(bound));
                return true;
            }
        }
        for (int pi = 0; pi < PIC_CAPACITY; pi++) {
            if (vm.picTable[pi].klass == instance->klass && vm.picTable[pi].name == name) {
                pop();
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(vm.picTable[pi].value));
                push(OBJ_VAL(bound));
                return true;
            }
        }
        Value value;
        if (tableGet(&instance->klass->methods, name, &value)) {
            vm.lastGetPropClass = instance->klass;
            vm.lastGetPropName = name;
            vm.lastGetPropValue = value;
            vm.picTable[vm.picHead].klass = instance->klass;
            vm.picTable[vm.picHead].name = name;
            vm.picTable[vm.picHead].value = value;
            vm.picHead = (vm.picHead + 1) % PIC_CAPACITY;

            pop();
            if (IS_CLOSURE(value)) {
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(value));
                push(OBJ_VAL(bound));
            } else {
                push(value);
            }
            return true;
        }

        if (name->length != 11 || memcmp(name->chars, "__getattr__", 11) != 0) {
            ObjClass* gaKlass = instance->klass;
            while (gaKlass != NULL) {
                Value getattrMethod;
                ObjString* getattrName = copyString("__getattr__", 11);
                if (tableGet(&gaKlass->methods, getattrName, &getattrMethod)) {
                    if (IS_CLOSURE(getattrMethod)) {
                        push(OBJ_VAL(name));
                        return callValue(getattrMethod, 1);
                    }
                    break;
                }
                gaKlass = gaKlass->superclass;
            }
        }

        runtimeError("Undefined property '%s'.", name->chars);
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        if (strcmp(name->chars, "__name__") == 0) {
            pop();
            push(OBJ_VAL(klass->name));
            return true;
        }
        if (strcmp(name->chars, "__base__") == 0) {
            pop();
            push(klass->superclass ? OBJ_VAL(klass->superclass) : NONE_VAL);
            return true;
        }
        Value value;
        if (tableGet(&klass->methods, name, &value)) {
            pop();
            push(value);
            return true;
        }
        runtimeError("Class '%s' has no attribute '%s'.", klass->name->chars, name->chars);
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
        runtimeError("Undefined record field '%s'.", name->chars);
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
        runtimeError("Module has no attribute '%s'.", name->chars);
        return false;
    } else if (IS_ENUM(receiver)) {
        ObjEnum* ed = AS_ENUM(receiver);
        Value val;
        if (tableGet(&ed->values, name, &val)) {
            pop();
            push(val);
            return true;
        }
        runtimeError("Enum '%s' has no member '%s'.", ed->name->chars, name->chars);
        return false;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value val;
        if (dictGetByCString(dict, name->chars, &val)) {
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
    return false;
}

bool vmExecuteSetProperty(ObjString* name) {
    Value receiver = peek(1);
    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);
        Value value = peek(0);
        ObjClass* curKlass = instance->klass;
        while (curKlass != NULL) {
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->setter)) {
                        runtimeError("can't set attribute '%s'.", name->chars);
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
                    for (ObjClass* dk = desc->klass; dk != NULL; dk = dk->superclass) {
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
            curKlass = curKlass->superclass;
        }

        // __slots__ enforcement
        ObjClass* slotKlass = instance->klass;
        bool hasSlots = false;
        bool slotAllowed = false;
        ObjString* slotsName = copyString("__slots__", 9);
        push(OBJ_VAL(slotsName));
        while (slotKlass != NULL) {
            Value slotsVal;
            if (tableGet(&slotKlass->methods, slotsName, &slotsVal)) {
                hasSlots = true;
                if (IS_LIST(slotsVal)) {
                    ObjList* sl = AS_LIST(slotsVal);
                    for (int s = 0; s < sl->items.count; s++) {
                        if (IS_STRING(sl->items.values[s])) {
                            ObjString* item = AS_STRING(sl->items.values[s]);
                            if (item->length == name->length && memcmp(item->chars, name->chars, name->length) == 0) {
                                slotAllowed = true;
                                break;
                            }
                        }
                    }
                }
                break;
            }
            slotKlass = slotKlass->superclass;
        }
        pop();
        if (hasSlots && !slotAllowed) {
            runtimeError("'%s' object has no attribute '%s' (not in __slots__).", instance->klass->name->chars, name->chars);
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
        if (instance->fieldCount < 4) {
            int idx = instance->fieldCount++;
            instance->fieldKeys[idx] = name;
            instance->fieldVals[idx] = value;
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
        runtimeError("Undefined record field '%s'.", name->chars);
        return false;
    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        Value value = peek(0);
        tableSet(&klass->methods, name, value);
        gcWriteBarrier((Obj*)klass, value);
        if (IS_INSTANCE(value)) {
            ObjInstance* desc = AS_INSTANCE(value);
            Value setNameMethod = NONE_VAL;
            ObjString* snName = copyString("__set_name__", 12);
            push(OBJ_VAL(snName));
            bool hasSetName = false;
            for (ObjClass* dk = desc->klass; dk != NULL; dk = dk->superclass) {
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

bool vmExecuteInherit(void) {
    Value superclass = peek(1);
    if (!IS_CLASS(superclass)) {
        runtimeError("Superclass must be a class.");
        return false;
    }
    ObjClass* subclass = AS_CLASS(peek(0));
    subclass->superclass = AS_CLASS(superclass);
    tableAddAll(&AS_CLASS(superclass)->methods, &subclass->methods);

    Value initSubclass = NONE_VAL;
    ObjString* isName = copyString("__init_subclass__", 17);
    push(OBJ_VAL(isName));
    bool hasInitSub = false;
    for (ObjClass* sk = AS_CLASS(superclass); sk != NULL; sk = sk->superclass) {
        if (tableGet(&sk->methods, isName, &initSubclass)) {
            hasInitSub = true;
            break;
        }
    }
    pop();
    if (hasInitSub) {
        if (IS_CLOSURE(initSubclass) && AS_CLOSURE(initSubclass)->function->arity == 0) {
            push(OBJ_VAL(subclass));
            if (callValue(initSubclass, 0)) {
                run();
                pop();
            }
        } else {
            push(superclass);
            push(OBJ_VAL(subclass));
            if (callValue(initSubclass, 1)) {
                run();
                pop();
            }
        }
    }

    pop(); // Subclass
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
        ObjClass* curKlass = instance->klass;
        while (curKlass != NULL) {
            Value propVal;
            if (tableGet(&curKlass->methods, name, &propVal)) {
                if (IS_PROPERTY(propVal)) {
                    ObjProperty* prop = AS_PROPERTY(propVal);
                    if (IS_NONE(prop->deleter)) {
                        runtimeError("can't delete attribute '%s'.", name->chars);
                        return false;
                    }
                    return callValue(prop->deleter, 0);
                }
                break;
            }
            curKlass = curKlass->superclass;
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
            runtimeError("Undefined property '%s'.", name->chars);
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
    for (ObjClass* k = inst->klass; k != NULL; k = k->superclass) {
        if (tableGet(&k->methods, nameStr, &methodVal)) {
            found = true;
            break;
        }
    }
    pop();
    if (!found) return false;

    push(receiver);
    nameStr = copyString(name, (int)strlen(name));
    if (invokeFromClass(inst->klass, nameStr, 0)) {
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
    for (ObjClass* k = inst->klass; k != NULL; k = k->superclass) {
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
    if (invokeFromClass(inst->klass, nameStr, 1)) {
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
    for (ObjClass* k = inst->klass; k != NULL; k = k->superclass) {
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
    if (invokeFromClass(inst->klass, nameStr, 2)) {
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
