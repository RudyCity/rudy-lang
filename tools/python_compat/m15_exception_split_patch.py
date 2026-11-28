from pathlib import Path

p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8-sig")
needle="void vmPushActiveException(Value exVal) {"
assert s.count(needle)==1
insert="""/* Build a derived subgroup without exposing a mutable children list.
 * All incoming Value arguments stay rooted on the VM stack by the caller. */
static Value exceptionSubgroupFromList(Value message, ObjList* children) {
    ObjClass* klass = getExceptionClass("ExceptionGroup");
    if (!klass) {
        runtimeError("RuntimeError: ExceptionGroup builtin unavailable");
        return NONE_VAL;
    }
    ObjInstance* subgroup = newInstance(klass);
    push(OBJ_VAL(subgroup));
    Value argv[3] = {OBJ_VAL(subgroup), message, OBJ_VAL(children)};
    exceptionGroupInit(3, argv);
    pop();
    return vm.exceptionRaised ? NONE_VAL : OBJ_VAL(subgroup);
}

/* PEP 654 exception-group partition for flat groups and plain exceptions.
 * The handler receives a real ExceptionGroup matched subgroup; remainder
 * is rethrown after all except-star handlers. Nested groups are preserved as
 * children until recursive split support is certified. */
bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder) {
    *matched = NONE_VAL;
    *remainder = NONE_VAL;
    if (IS_NONE(exception)) return true;

    bool isGroup = false;
    if (IS_INSTANCE(exception)) {
        ObjClass* klass = AS_INSTANCE(exception)->klass;
        for (int i = 0; i < klass->mroCount; ++i) {
            if (klass->mro[i]->name &&
                strcmp(objStringChars(klass->mro[i]->name), "ExceptionGroup") == 0) {
                isGroup = true;
                break;
            }
        }
    }
    if (!isGroup) {
        if (!vmExceptionMatches(exception, typePattern)) {
            *remainder = exception;
            return true;
        }
        ObjList* singleton = newList();
        push(OBJ_VAL(singleton));
        listAppend(singleton, exception);
        Value emptyMessage = OBJ_VAL(copyString("", 0));
        push(emptyMessage);
        Value newGroup = exceptionSubgroupFromList(emptyMessage, singleton);
        pop();
        pop();
        if (vm.exceptionRaised) return false;
        *matched = newGroup;
        return true;
    }
    ObjInstance* group = AS_INSTANCE(exception);
    ObjString* exceptionsKey = copyString("exceptions", 10);
    push(OBJ_VAL(exceptionsKey));
    Value childVal = NONE_VAL;
    bool found = tableGet(&group->fields, exceptionsKey, &childVal);
    pop();
    if (!found || !IS_TUPLE(childVal)) {
        runtimeError("TypeError: ExceptionGroup missing its exceptions tuple");
        return false;
    }
    ObjTuple* children = AS_TUPLE(childVal);
    ObjList* matches = newList();
    push(OBJ_VAL(matches));
    ObjList* rest = newList();
    push(OBJ_VAL(rest));
    for (int i = 0; i < children->items.count; ++i) {
        Value child = children->items.values[i];
        if (vmExceptionMatches(child, typePattern)) listAppend(matches, child);
        else listAppend(rest, child);
    }
    if (matches->items.count == 0) {
        *remainder = exception;
        pop(); pop();
        return true;
    }
    if (rest->items.count == 0) {
        *matched = exception;
        pop(); pop();
        return true;
    }
    ObjString* messageKey = copyString("message", 7);
    push(OBJ_VAL(messageKey));
    Value msg = NONE_VAL;
    bool foundMessage = tableGet(&group->fields, messageKey, &msg);
    pop();
    if (!foundMessage || !IS_STRING(msg)) msg = OBJ_VAL(copyString("", 0));
    push(msg);
    Value matchGroup = exceptionSubgroupFromList(msg, matches);
    if (vm.exceptionRaised) {
        pop(); pop(); pop();
        return false;
    }
    push(matchGroup);
    Value restGroup = exceptionSubgroupFromList(msg, rest);
    if (vm.exceptionRaised) {
        pop(); pop(); pop(); pop();
        return false;
    }
    *matched = matchGroup;
    *remainder = restGroup;
    pop(); pop(); pop(); pop();
    return true;
}

"""
s=s.replace(needle,insert+needle,1)
p.write_text(s,encoding="utf-8")

p=Path("include/rudy/core/exceptions.h")
s=p.read_text(encoding="utf-8-sig")
needle="bool vmExceptionMatchesTypeVal(Value exVal, Value typeVal);"
assert s.count(needle)==1
s=s.replace(needle,needle+"\nbool vmSplitExceptionStar(Value exception, const char* typePattern,\n                          Value* matched, Value* remainder);",1)
p.write_text(s,encoding="utf-8")
print("Added GC-rooted native ExceptionGroup subgroup construction and flat exception partition")
