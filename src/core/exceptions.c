#include "rudy/core/exceptions.h"
#include "rudy/core/diagnostic.h"
#include "rudy/runtime/vm_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Value baseExceptionInit(int argCount, Value* args) {
    if (argCount < 1 || !IS_INSTANCE(args[0])) return NONE_VAL;
    ObjInstance* self = AS_INSTANCE(args[0]);

    ObjList* argList = newList();
    push(OBJ_VAL(argList));
    for (int i = 1; i < argCount; i++) {
        listAppend(argList, args[i]);
    }
    /* KI-25 follow-up (KI-27 class): tableSet's adjustCapacity can force a
     * GC that sweeps a fresh, not-yet-stored key (DEBUG_STRESS_GC proved
     * this on the "args" entry: heap-use-after-free in findEntry via
     * runtimeError -> newExceptionInstance -> baseExceptionInit). The
     * values were already rooted by the pushes below/above; root every
     * key - and the message value - the same way. All pushes are
     * pair-balanced, so the net stack effect for callers is zero. */
    ObjString* argsKey = copyString("args", 4);
    push(OBJ_VAL(argsKey));
    tableSet(&self->fields, argsKey, OBJ_VAL(argList));
    pop();
    pop();

    if (argCount > 1) {
        char* msg = valueToStringAlloc(args[1]);
        ObjString* messageKey = copyString("message", 7);
        push(OBJ_VAL(messageKey));
        ObjString* messageStr = copyString(msg ? msg : "", (int)strlen(msg ? msg : ""));
        push(OBJ_VAL(messageStr));
        tableSet(&self->fields, messageKey, OBJ_VAL(messageStr));
        pop();
        pop();
        if (msg) free(msg);
    } else {
        ObjString* messageKey = copyString("message", 7);
        push(OBJ_VAL(messageKey));
        ObjString* messageStr = copyString("", 0);
        push(OBJ_VAL(messageStr));
        tableSet(&self->fields, messageKey, OBJ_VAL(messageStr));
        pop();
        pop();
    }

    ObjList* notes = newList();
    push(OBJ_VAL(notes));
    ObjString* notesKey = copyString("__notes__", 9);
    push(OBJ_VAL(notesKey));
    tableSet(&self->fields, notesKey, OBJ_VAL(notes));
    pop();
    pop();

    ObjString* causeKey = copyString("__cause__", 9);
    push(OBJ_VAL(causeKey));
    tableSet(&self->fields, causeKey, NONE_VAL);
    pop();

    ObjString* contextKey = copyString("__context__", 11);
    push(OBJ_VAL(contextKey));
    tableSet(&self->fields, contextKey, NONE_VAL);
    pop();

    return NONE_VAL;
}

static Value baseExceptionStr(int argCount, Value* args) {
    if (argCount < 1 || !IS_INSTANCE(args[0])) return OBJ_VAL(copyString("", 0));
    ObjInstance* self = AS_INSTANCE(args[0]);
    Value msgVal;
    if (tableGet(&self->fields, copyString("message", 7), &msgVal) && IS_STRING(msgVal)) {
        return msgVal;
    }
    Value argsVal;
    if (tableGet(&self->fields, copyString("args", 4), &argsVal) && IS_LIST(argsVal)) {
        ObjList* l = AS_LIST(argsVal);
        if (l->items.count > 0) {
            char* s = valueToStringAlloc(l->items.values[0]);
            Value res = OBJ_VAL(copyString(s ? s : "", (int)strlen(s ? s : "")));
            if (s) free(s);
            return res;
        }
    }
    return OBJ_VAL(copyString("", 0));
}

static Value baseExceptionRepr(int argCount, Value* args) {
    if (argCount < 1 || !IS_INSTANCE(args[0])) return OBJ_VAL(copyString("Exception()", 11));
    ObjInstance* self = AS_INSTANCE(args[0]);
    const char* kName = (self->klass && self->klass->name) ? objStringChars(self->klass->name) : "Exception";
    Value msgVal;
    char buf[512];
    if (tableGet(&self->fields, copyString("message", 7), &msgVal) && IS_STRING(msgVal)) {
        snprintf(buf, sizeof(buf), "%s('%s')", kName, AS_CSTRING(msgVal));
    } else {
        snprintf(buf, sizeof(buf), "%s()", kName);
    }
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value baseExceptionAddNote(int argCount, Value* args) {
    if (argCount < 2 || !IS_INSTANCE(args[0])) return NONE_VAL;
    ObjInstance* self = AS_INSTANCE(args[0]);
    Value notesVal;
    if (tableGet(&self->fields, copyString("__notes__", 9), &notesVal) && IS_LIST(notesVal)) {
        listAppend(AS_LIST(notesVal), args[1]);
    }
    return NONE_VAL;
}

/* PEP 654: an ExceptionGroup has a message and an immutable nonempty tuple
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

static Value exceptionGroupSubgroup(int argCount, Value* args);
static Value exceptionGroupSplit(int argCount, Value* args);

static ObjClass* createExClass(const char* name, ObjClass* superclass) {
    ObjString* strName = copyString(name, (int)strlen(name));
    push(OBJ_VAL(strName));
    ObjClass* klass = newClass(strName);
    push(OBJ_VAL(klass));

    if (superclass != NULL) {
        klass->superclass = superclass;
        tableAddAll(&superclass->methods, &klass->methods);
        klass->baseCount = 1;
        klass->bases = ALLOCATE(ObjClass*, 1);
        klass->bases[0] = superclass;
        if (klass->mro != NULL) FREE_ARRAY(ObjClass*, klass->mro, klass->mroCount);
        klass->mroCount = superclass->mroCount + 1;
        klass->mro = ALLOCATE(ObjClass*, klass->mroCount);
        klass->mro[0] = klass;
        for(int i=0; i<superclass->mroCount; i++) {
            klass->mro[i+1] = superclass->mro[i];
        }
    }

    tableSet(&vm.globals, strName, OBJ_VAL(klass));
    vm.globalsVersion++;
    pop();
    pop();
    return klass;
}

void initExceptions(void) {
    // 1. Root BaseException
    ObjClass* baseEx = createExClass("BaseException", NULL);
    defineNativeInTable(&baseEx->methods, "__init__", baseExceptionInit, -1);
    defineNativeInTable(&baseEx->methods, "__str__", baseExceptionStr, 1);
    defineNativeInTable(&baseEx->methods, "__repr__", baseExceptionRepr, 1);
    defineNativeInTable(&baseEx->methods, "add_note", baseExceptionAddNote, 2);

    // 2. Exception Hierarchy
    ObjClass* ex = createExClass("Exception", baseEx);

    // Standard derived exceptions
    createExClass("TypeError", ex);
    createExClass("ValueError", ex);
    ObjClass* nameErr = createExClass("NameError", ex);
    createExClass("UnboundLocalError", nameErr);

    createExClass("AttributeError", ex);
    createExClass("ArgumentError", ex);

    ObjClass* lookupErr = createExClass("LookupError", ex);
    createExClass("IndexError", lookupErr);
    createExClass("KeyError", lookupErr);

    ObjClass* arithErr = createExClass("ArithmeticError", ex);
    createExClass("ZeroDivisionError", arithErr);
    createExClass("OverflowError", arithErr);

    ObjClass* runtimeErr = createExClass("RuntimeError", ex);
    createExClass("NotImplementedError", runtimeErr);
    createExClass("RecursionError", runtimeErr);

    createExClass("AssertionError", ex);

    ObjClass* importErr = createExClass("ImportError", ex);
    createExClass("ModuleNotFoundError", importErr);

    ObjClass* osErr = createExClass("OSError", ex);
    createExClass("FileNotFoundError", osErr);
    createExClass("PermissionError", osErr);
    createExClass("TimeoutError", osErr);

    createExClass("StopIteration", ex);
    createExClass("SyntaxError", ex);
    ObjClass* exceptionGroup = createExClass("ExceptionGroup", ex);
    defineNativeInTable(&exceptionGroup->methods, "__init__", exceptionGroupInit, -1);
    defineNativeInTable(&exceptionGroup->methods, "subgroup", exceptionGroupSubgroup, 1);
    defineNativeInTable(&exceptionGroup->methods, "split", exceptionGroupSplit, 1);
}

ObjClass* getExceptionClass(const char* name) {
    ObjString* strName = copyString(name, (int)strlen(name));
    Value val;
    if (tableGet(&vm.globals, strName, &val) && IS_CLASS(val)) {
        return AS_CLASS(val);
    }
    return NULL;
}

ObjInstance* newExceptionInstance(const char* className, const char* message) {
    ObjClass* klass = getExceptionClass(className);
    if (klass == NULL) klass = getExceptionClass("Exception");
    if (klass == NULL) return NULL;

    ObjInstance* inst = newInstance(klass);
    push(OBJ_VAL(inst));
    Value msgVal = OBJ_VAL(copyString(message ? message : "", (int)strlen(message ? message : "")));
    push(msgVal);
    Value initArgs[2] = { OBJ_VAL(inst), msgVal };
    baseExceptionInit(2, initArgs);
    pop();
    pop();
    return inst;
}

static bool isClassOrSubclass(ObjClass* k, const char* name, size_t nameLen) {
    for (int _i = 0; _i < k->mroCount; _i++) {
        ObjClass* cur = k->mro[_i];
        if (cur->name && strncmp(objStringChars(cur->name), name, nameLen) == 0 && objStringChars(cur->name)[nameLen] == '\0') {
            return true;
        }
    }
    return false;
}

bool vmExceptionMatches(Value exVal, const char* typePattern) {
    if (typePattern == NULL || typePattern[0] == '\0') return true;

    char* errStr = valueToStringAlloc(exVal);
    DiagnosticCategory cat = diagnosticClassify(errStr ? errStr : "");
    const char* catName = diagnosticCategoryName(cat);
    ObjClass* catClass = getExceptionClass(catName);

    bool matches = false;
    const char* p = typePattern;
    while (*p) {
        const char* nextPipe = strchr(p, '|');
        size_t segLen = nextPipe ? (size_t)(nextPipe - p) : strlen(p);

        if (IS_INSTANCE(exVal)) {
            if (isClassOrSubclass(AS_INSTANCE(exVal)->klass, p, segLen)) {
                matches = true;
                break;
            }
        } else if (IS_CLASS(exVal)) {
            if (isClassOrSubclass(AS_CLASS(exVal), p, segLen)) {
                matches = true;
                break;
            }
        } else if (catClass != NULL) {
            if (isClassOrSubclass(catClass, p, segLen)) {
                matches = true;
                break;
            }
        }

        if ((segLen == 9 && strncmp(p, "Exception", 9) == 0) ||
            (segLen == 13 && strncmp(p, "BaseException", 13) == 0) ||
            (errStr && strncmp(errStr, p, segLen) == 0 &&
             (errStr[segLen] == ':' || errStr[segLen] == '\0' || errStr[segLen] == ' '))) {
            matches = true;
            break;
        }

        if (!nextPipe) break;
        p = nextPipe + 1;
    }

    if (errStr) free(errStr);
    return matches;
}

bool vmExceptionMatchesTypeVal(Value exVal, Value typeVal) {
    if (IS_NONE(typeVal)) return true;
    if (IS_STRING(typeVal)) {
        return vmExceptionMatches(exVal, AS_CSTRING(typeVal));
    }
    if (IS_CLASS(typeVal)) {
        ObjClass* targetKlass = AS_CLASS(typeVal);
        if (IS_INSTANCE(exVal)) {
            ObjClass* exKlass = AS_INSTANCE(exVal)->klass;
            for (int _i = 0; _i < exKlass->mroCount; _i++) {
                if (exKlass->mro[_i] == targetKlass) return true;
            }
        } else {
            char* errStr = valueToStringAlloc(exVal);
            DiagnosticCategory cat = diagnosticClassify(errStr ? errStr : "");
            if (errStr) free(errStr);
            const char* catName = diagnosticCategoryName(cat);
            ObjClass* catClass = getExceptionClass(catName);
            for (int _i = 0; _i < catClass->mroCount; _i++) {
                if (catClass->mro[_i] == targetKlass) return true;
            }
        }
        return false;
    }
    if (IS_LIST(typeVal)) {
        ObjList* list = AS_LIST(typeVal);
        for (int i = 0; i < list->items.count; i++) {
            if (vmExceptionMatchesTypeVal(exVal, list->items.values[i])) return true;
        }
        return false;
    }
    return false;
}

/* Build a derived subgroup without exposing a mutable children list.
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

/* Child filtering produces new group objects, not aliases of the source. */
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

/* PEP 654 exception-group partition for flat groups and plain exceptions.
 * The handler receives a real ExceptionGroup matched subgroup; remainder
 * is rethrown after all except-star handlers. Nested groups are preserved as
 * children until recursive split support is certified. */
static bool matchExceptionStarSelector(Value exception, const char* pattern,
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
                                   Value predicate, Value* matched, Value* remainder) {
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
    bool wholeMatches = false;
    if (!matchExceptionStarSelector(exception, typePattern, predicate, &wholeMatches))
        return false;
    if (isGroup && wholeMatches) {
        /* Predicate is evaluated on group nodes as well as leaf exceptions. */
        *matched = exception;
        return true;
    }
    if (!isGroup) {
        if (!wholeMatches) {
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
        bool childIsGroup = false;
        if (IS_INSTANCE(child)) {
            ObjClass* childClass = AS_INSTANCE(child)->klass;
            for (int k = 0; k < childClass->mroCount; ++k) {
                if (childClass->mro[k]->name &&
                    strcmp(objStringChars(childClass->mro[k]->name), "ExceptionGroup") == 0) {
                    childIsGroup = true;
                    break;
                }
            }
        }
        if (childIsGroup) {
            /* Recursively preserve the original ExceptionGroup tree, including
               its subgroup message, and partition each nested child. */
            Value nestedMatch = NONE_VAL, nestedRest = NONE_VAL;
            if (!splitExceptionStarImpl(child, typePattern, predicate, &nestedMatch, &nestedRest)) {
                return false;
            }
            gcProtectTemp(nestedMatch);
            gcProtectTemp(nestedRest);
            if (!IS_NONE(nestedMatch)) listAppend(matches, nestedMatch);
            if (!IS_NONE(nestedRest)) listAppend(rest, nestedRest);
            gcPopTemps(2);
            continue;
        }
        bool childMatches = false;
        if (!matchExceptionStarSelector(child, typePattern, predicate, &childMatches))
            return false;
        if (childMatches) listAppend(matches, child);
        else listAppend(rest, child);
    }
    if (matches->items.count == 0) {
        Value derived = cloneExceptionGroup(exception);
        if (vm.exceptionRaised) return false;
        *remainder = derived;
        pop(); pop();
        return true;
    }
    if (rest->items.count == 0) {
        Value derived = cloneExceptionGroup(exception);
        if (vm.exceptionRaised) return false;
        *matched = derived;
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

/* Build a safe subclass-name selector from the supplied exception type or
 * tuple of exception types; reject other values rather than interpreting
 * them as wildcard matchers. Predicate callback selectors remain TODO. */
bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder) {
    return splitExceptionStarImpl(exception, typePattern, NONE_VAL, matched, remainder);
}

static bool exceptionPredicateCallable(Value value) {
    return IS_CLOSURE(value) || IS_NATIVE(value) || IS_BOUND_METHOD(value);
}

static bool exceptionGroupSelector(Value selector, char* out, size_t capacity) {
    size_t len = 0;
    if (exceptionPredicateCallable(selector)) {
        out[0] = '\0';
        return true;
    }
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
    Value predicate = exceptionPredicateCallable(args[1]) ? args[1] : NONE_VAL;
    if (!splitExceptionStarImpl(args[0], selector, predicate, &match, &rest)) return NONE_VAL;
    return match;
}

static Value exceptionGroupSplit(int argCount, Value* args) {
    char selector[1024];
    if (!exceptionGroupMethodArgs(argCount, args, selector, sizeof(selector))) return NONE_VAL;
    Value match = NONE_VAL, rest = NONE_VAL;
    Value predicate = exceptionPredicateCallable(args[1]) ? args[1] : NONE_VAL;
    if (!splitExceptionStarImpl(args[0], selector, predicate, &match, &rest)) return NONE_VAL;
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

/* Combine unhandled subgroups with exceptions raised by except-star
 * handlers. Returning a single newly raised exception preserves its class.
 * Multi-error aggregation preserves both sources without discarding either. */
Value vmAggregateExceptionStar(Value remainder, Value pending) {
    if (!IS_LIST(pending)) {
        runtimeError("RuntimeError: invalid except-star pending state");
        return NONE_VAL;
    }
    ObjList* raised = AS_LIST(pending);
    if (raised->items.count == 0) return remainder;
    if (raised->items.count == 1 && IS_NONE(remainder)) {
        return raised->items.values[0];
    }
    ObjList* combined = newList();
    push(OBJ_VAL(combined));
    if (!IS_NONE(remainder)) listAppend(combined, remainder);
    for (int i = 0; i < raised->items.count; ++i) {
        listAppend(combined, raised->items.values[i]);
    }
    Value message = OBJ_VAL(copyString("", 0));
    push(message);
    Value group = exceptionSubgroupFromList(message, combined);
    pop();
    pop();
    return vm.exceptionRaised ? NONE_VAL : group;
}

void vmPushActiveException(Value exVal) {
    if (vm.activeExceptionCount < 32) {
        vm.activeExceptionStack[vm.activeExceptionCount++] = exVal;
    }
}

void vmPopActiveException(void) {
    if (vm.activeExceptionCount > 0) {
        vm.activeExceptionCount--;
        vm.activeExceptionStack[vm.activeExceptionCount] = NONE_VAL;
    }
}

Value vmGetActiveException(void) {
    if (vm.activeExceptionCount > 0) {
        return vm.activeExceptionStack[vm.activeExceptionCount - 1];
    }
    return NONE_VAL;
}

void vmRecordTraceback(Value exVal) {
    ObjList* tbList = newList();
    push(OBJ_VAL(tbList));

    for (int i = vm.frameCount - 1; i >= 0; i--) {
        CallFrame* frame = &vm.frames[i];
        ObjFunction* fn = frame->closure ? frame->closure->function : NULL;
        if (!fn) continue;
        size_t instruction = (frame->ip > fn->chunk.code) ? (frame->ip - fn->chunk.code - 1) : 0;
        int line = (instruction < (size_t)fn->chunk.count) ? fn->chunk.lines[instruction] : 0;
        const char* fnName = fn->name ? objStringChars(fn->name) : "<script>";
        const char* filename = diagnosticGetCurrentFile();
        if (!filename || filename[0] == '\0') filename = "<script>";

        ObjDict* frameDict = newDict();
        push(OBJ_VAL(frameDict));
        /* KI-25 follow-up (KI-27 class): dictSet growth can force a GC that
         * sweeps fresh, not-yet-stored keys and values - root each
         * temporary the same way frameDict itself already is. Every
         * push/pop pair brackets the dictSet that consumes the value. */
        ObjString* fileKey = copyString("file", 4);
        push(OBJ_VAL(fileKey));
        ObjString* fileVal = copyString(filename, (int)strlen(filename));
        push(OBJ_VAL(fileVal));
        dictSet(frameDict, OBJ_VAL(fileKey), OBJ_VAL(fileVal));
        pop();
        pop();
        ObjString* lineKey = copyString("line", 4);
        push(OBJ_VAL(lineKey));
        dictSet(frameDict, OBJ_VAL(lineKey), INT_VAL(line));
        pop();
        ObjString* nameKey = copyString("name", 4);
        push(OBJ_VAL(nameKey));
        ObjString* nameVal = copyString(fnName, (int)strlen(fnName));
        push(OBJ_VAL(nameVal));
        dictSet(frameDict, OBJ_VAL(nameKey), OBJ_VAL(nameVal));
        pop();
        pop();
        listAppend(tbList, OBJ_VAL(frameDict));
        pop(); // frameDict
    }

    vm.lastTraceback = OBJ_VAL(tbList);
    pop(); // tbList

    if (IS_INSTANCE(exVal)) {
        /* KI-25 follow-up (KI-27 class): same fresh-key hazard as above;
         * exVal itself is rooted by raiseException()'s prologue push. */
        ObjString* tbKey = copyString("__traceback__", 13);
        push(OBJ_VAL(tbKey));
        tableSet(&AS_INSTANCE(exVal)->fields, tbKey, vm.lastTraceback);
        pop();
    }
}

Value vmGetLastTraceback(void) {
    return vm.lastTraceback;
}
