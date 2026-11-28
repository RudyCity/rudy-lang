from pathlib import Path
p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8")
needle="""bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder) {"""
replacement="""static bool matchExceptionStarSelector(Value exception, const char* pattern,
                                       Value predicate, bool* matched) {
    if (!IS_NONE(predicate)) {
        Value result = vmInvokeCallable(predicate, 1, &exception);
        if (vm.exceptionRaised) return false;
        *matched = isTruthy(result);
        return true;
    }
    *matched = vmExceptionMatches(exception, pattern);
    return true;
}

static bool splitExceptionStarImpl(Value exception, const char* typePattern,
                                   Value predicate, Value* matched, Value* remainder) {"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""    if (isGroup && vmExceptionMatches(exception, typePattern)) {
        /* Match the group directly for selectors such as Exception. */
        *matched = exception;
        return true;
    }
    if (!isGroup) {
        if (!vmExceptionMatches(exception, typePattern)) {"""
replacement="""    bool wholeMatches = false;
    if (!matchExceptionStarSelector(exception, typePattern, predicate, &wholeMatches))
        return false;
    if (isGroup && wholeMatches) {
        /* Predicate is evaluated on group nodes as well as leaf exceptions. */
        *matched = exception;
        return true;
    }
    if (!isGroup) {
        if (!wholeMatches) {"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""            if (!vmSplitExceptionStar(child, typePattern, &nestedMatch, &nestedRest)) {
                return false;
            }"""
replacement="""            if (!splitExceptionStarImpl(child, typePattern, predicate, &nestedMatch, &nestedRest)) {
                return false;
            }"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""        if (vmExceptionMatches(child, typePattern)) listAppend(matches, child);
        else listAppend(rest, child);"""
replacement="""        bool childMatches = false;
        if (!matchExceptionStarSelector(child, typePattern, predicate, &childMatches))
            return false;
        if (childMatches) listAppend(matches, child);
        else listAppend(rest, child);"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""static bool exceptionGroupSelector(Value selector, char* out, size_t capacity) {"""
replacement="""bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder) {
    return splitExceptionStarImpl(exception, typePattern, NONE_VAL, matched, remainder);
}

static bool exceptionPredicateCallable(Value value) {
    return IS_CLOSURE(value) || IS_NATIVE(value) || IS_BOUND_METHOD(value);
}

static bool exceptionGroupSelector(Value selector, char* out, size_t capacity) {"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""    size_t len = 0;
    int count = IS_TUPLE(selector) ? AS_TUPLE(selector)->items.count : 1;"""
replacement="""    size_t len = 0;
    if (exceptionPredicateCallable(selector)) {
        out[0] = '\\0';
        return true;
    }
    int count = IS_TUPLE(selector) ? AS_TUPLE(selector)->items.count : 1;"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""    if (!vmSplitExceptionStar(args[0], selector, &match, &rest)) return NONE_VAL;"""
replacement="""    Value predicate = exceptionPredicateCallable(args[1]) ? args[1] : NONE_VAL;
    if (!splitExceptionStarImpl(args[0], selector, predicate, &match, &rest)) return NONE_VAL;"""
assert s.count(needle)==2
s=s.replace(needle,replacement,2)
p.write_text(s,encoding="utf-8")
print("M16 recursively evaluates callable ExceptionGroup predicates, keeping class-based dispatch unchanged")
