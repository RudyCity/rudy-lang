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
    createExClass("ExceptionGroup", ex);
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
