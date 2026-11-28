from pathlib import Path
p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8")
needle="/* PEP 654 exception-group partition for flat groups and plain exceptions."
assert s.count(needle)==1
helper="""/* Child filtering produces new group objects, not aliases of the source. */
static Value cloneExceptionGroup(Value original) {
    ObjInstance* old = AS_INSTANCE(original);
    ObjString* key = copyString("exceptions", 10);
    push(OBJ_VAL(key));
    Value children = NONE_VAL;
    bool ok = tableGet(&old->fields, key, &children);
    pop();
    if (!ok || !IS_TUPLE(children)) {
        runtimeError("TypeError: malformed ExceptionGroup.exceptions");
        return NONE_VAL;
    }
    key = copyString("message", 7);
    push(OBJ_VAL(key));
    Value message = NONE_VAL;
    ok = tableGet(&old->fields, key, &message);
    pop();
    if (!ok || !IS_STRING(message)) {
        runtimeError("TypeError: malformed ExceptionGroup.message");
        return NONE_VAL;
    }
    ObjInstance* clone = newInstance(old->klass);
    push(OBJ_VAL(clone));
    Value initArgs[3] = { OBJ_VAL(clone), message, children };
    exceptionGroupInit(3, initArgs);
    pop();
    return vm.exceptionRaised ? NONE_VAL : OBJ_VAL(clone);
}

"""
s=s.replace(needle,helper+needle,1)
needle='''    if (!isGroup) {
        if (!vmExceptionMatches(exception, typePattern)) {'''
assert s.count(needle)==1
s=s.replace(needle,'''    if (isGroup && vmExceptionMatches(exception, typePattern)) {
        /* Match the group directly for selectors such as Exception. */
        *matched = exception;
        return true;
    }
    if (!isGroup) {
        if (!vmExceptionMatches(exception, typePattern)) {''',1)
needle="""    if (rest->items.count == 0) {
        *matched = exception;
        pop(); pop();
        return true;
    }"""
replacement="""    if (rest->items.count == 0) {
        Value derived = cloneExceptionGroup(exception);
        if (vm.exceptionRaised) return false;
        *matched = derived;
        pop(); pop();
        return true;
    }"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""    if (matches->items.count == 0) {
        *remainder = exception;
        pop(); pop();
        return true;
    }"""
replacement="""    if (matches->items.count == 0) {
        Value derived = cloneExceptionGroup(exception);
        if (vm.exceptionRaised) return false;
        *remainder = derived;
        pop(); pop();
        return true;
    }"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
p.write_text(s,encoding="utf-8")
print("Matched ExceptionGroup selector by base class and cloned child-based results")
