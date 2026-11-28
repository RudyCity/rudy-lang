from pathlib import Path
p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8-sig")
needle="static ObjClass* createExClass(const char* name, ObjClass* superclass) {"
assert s.count(needle)==1
insert="""/* PEP 654: an ExceptionGroup has a message and an immutable nonempty tuple
 * of Exception instances. Validate before retaining the supplied children;
 * both nested groups and ordinary Exception subclasses are supported. */
static Value exceptionGroupInit(int argCount, Value* args) {
    if (argCount != 3 || !IS_INSTANCE(args[0]) || !IS_STRING(args[1]) ||
        (!IS_LIST(args[2]) && !IS_TUPLE(args[2]))) {
        runtimeError("TypeError: ExceptionGroup() requires a message and a sequence of exceptions");
        return NONE_VAL;
    }
    int count = IS_LIST(args[2]) ? AS_LIST(args[2])->items.count : AS_TUPLE(args[2])->items.count;
    if (count == 0) {
        runtimeError("ValueError: second argument (exceptions) must be a non-empty sequence");
        return NONE_VAL;
    }
    ObjClass* exceptionClass = getExceptionClass("Exception");
    for (int i = 0; i < count; ++i) {
        Value child = IS_LIST(args[2]) ? AS_LIST(args[2])->items.values[i] :
                                            AS_TUPLE(args[2])->items.values[i];
        if (!IS_INSTANCE(child)) {
            runtimeError("ValueError: Item %d of second argument (exceptions) is not an exception", i);
            return NONE_VAL;
        }
        ObjClass* klass = AS_INSTANCE(child)->klass;
        bool acceptable = false;
        for (int n = 0; n < klass->mroCount; ++n) {
            if (klass->mro[n] == exceptionClass) { acceptable = true; break; }
        }
        if (!acceptable) {
            runtimeError("TypeError: Item %d is not a subclass of Exception", i);
            return NONE_VAL;
        }
    }
    ObjTuple* exceptions = newTuple(count);
    push(OBJ_VAL(exceptions));
    for (int i = 0; i < count; ++i) {
        exceptions->items.values[i] = IS_LIST(args[2]) ? AS_LIST(args[2])->items.values[i] :
                                                        AS_TUPLE(args[2])->items.values[i];
    }
    Value initArgs[3] = {args[0], args[1], OBJ_VAL(exceptions)};
    baseExceptionInit(3, initArgs);
    ObjString* name = copyString("exceptions", 10);
    push(OBJ_VAL(name));
    tableSet(&AS_INSTANCE(args[0])->fields, name, OBJ_VAL(exceptions));
    pop();
    pop();
    return NONE_VAL;
}

"""
s=s.replace(needle,insert+needle,1)
old='''    createExClass("ExceptionGroup", ex);'''
new='''    ObjClass* exceptionGroup = createExClass("ExceptionGroup", ex);
    defineNativeInTable(&exceptionGroup->methods, "__init__", exceptionGroupInit, -1);'''
assert s.count(old)==1
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("ExceptionGroup constructor now validates and stores an immutable exceptions tuple")
