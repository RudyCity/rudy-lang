from pathlib import Path
p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8")
needle="static ObjClass* createExClass(const char* name, ObjClass* superclass) {"
assert s.count(needle)==1
s=s.replace(needle,"""static Value exceptionGroupSubgroup(int argCount, Value* args);
static Value exceptionGroupSplit(int argCount, Value* args);

"""+needle,1)
needle='''    defineNativeInTable(&exceptionGroup->methods, "__init__", exceptionGroupInit, -1);'''
assert s.count(needle)==1
s=s.replace(needle,needle+'''
    defineNativeInTable(&exceptionGroup->methods, "subgroup", exceptionGroupSubgroup, 1);
    defineNativeInTable(&exceptionGroup->methods, "split", exceptionGroupSplit, 1);''',1)
needle="void vmPushActiveException(Value exVal) {"
assert s.count(needle)==1
methods="""/* Build a safe subclass-name selector from the supplied exception type or
 * tuple of exception types; reject other values rather than interpreting
 * them as wildcard matchers. Predicate callback selectors remain TODO. */
static bool exceptionGroupSelector(Value selector, char* out, size_t capacity) {
    size_t len = 0;
    int count = IS_TUPLE(selector) ? AS_TUPLE(selector)->items.count : 1;
    if (count == 0) {
        runtimeError("TypeError: empty exception matching tuple");
        return false;
    }
    ObjClass* base = getExceptionClass("BaseException");
    for (int i = 0; i < count; ++i) {
        Value item = IS_TUPLE(selector) ? AS_TUPLE(selector)->items.values[i] : selector;
        if (!IS_CLASS(item)) {
            runtimeError("TypeError: exception selector must be an exception class");
            return false;
        }
        ObjClass* cls = AS_CLASS(item);
        bool isException = false;
        for (int k = 0; k < cls->mroCount; ++k)
            if (cls->mro[k] == base) { isException = true; break; }
        if (!isException) {
            runtimeError("TypeError: exception selector must derive from BaseException");
            return false;
        }
        const char* name = objStringChars(cls->name);
        size_t n = strlen(name);
        if (len + n + 2 > capacity) {
            runtimeError("ValueError: exception selector too long");
            return false;
        }
        if (len > 0) out[len++] = '|';
        memcpy(out + len, name, n);
        len += n;
    }
    out[len] = 0;
    return true;
}

static bool exceptionGroupMethodArgs(int argCount, Value* args, char* selector, size_t capacity) {
    if (argCount != 2 || !IS_INSTANCE(args[0])) {
        runtimeError("TypeError: ExceptionGroup method requires one selector argument");
        return false;
    }
    return exceptionGroupSelector(args[1], selector, capacity);
}

static Value exceptionGroupSubgroup(int argCount, Value* args) {
    char selector[1024];
    if (!exceptionGroupMethodArgs(argCount, args, selector, sizeof(selector))) return NONE_VAL;
    Value match = NONE_VAL, rest = NONE_VAL;
    if (!vmSplitExceptionStar(args[0], selector, &match, &rest)) return NONE_VAL;
    return match;
}

static Value exceptionGroupSplit(int argCount, Value* args) {
    char selector[1024];
    if (!exceptionGroupMethodArgs(argCount, args, selector, sizeof(selector))) return NONE_VAL;
    Value match = NONE_VAL, rest = NONE_VAL;
    if (!vmSplitExceptionStar(args[0], selector, &match, &rest)) return NONE_VAL;
    gcProtectTemp(match);
    gcProtectTemp(rest);
    ObjTuple* pair = newTuple(2);
    push(OBJ_VAL(pair));
    pair->items.values[0] = match;
    pair->items.values[1] = rest;
    pop();
    gcPopTemps(2);
    return OBJ_VAL(pair);
}

"""
s=s.replace(needle,methods+needle,1)
p.write_text(s,encoding="utf-8")
print("PEP 654 subgroup/split native methods registered with rooted tuples")
