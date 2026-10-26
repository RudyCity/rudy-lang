#include "rudy/polyglot/python_bridge.h"
#include "rudy/polyglot/python_bridge_internal.h"
#include "rudy/runtime/vm_internal.h"
#include "rudy/core/memory.h"
#include <string.h>

Value pyModuleResolveAttr(ObjModule* module, ObjString* name) {
    if (!module || !name) return NONE_VAL;

    Value pyModVal;
    ObjString* pyKey = copyString("__py__", 6);
    push(OBJ_VAL(pyKey));
    bool hasPy = tableGet(&module->globals, pyKey, &pyModVal);
    pop();

    if (!hasPy || !IS_DICT(pyModVal)) {
        if (module->name != NULL) {
            Value pyArgs[1] = { OBJ_VAL(module->name) };
            Value imported = pythonImportModuleNative(1, pyArgs);
            if (IS_DICT(imported)) {
                ObjDict* d = AS_DICT(imported);
                Value instVal;
                if (!dictGetByCString(d, "installed", &instVal) || AS_BOOL(instVal)) {
                    pyModVal = imported;
                    tableSet(&module->globals, copyString("__py__", 6), pyModVal);
                    hasPy = true;
                }
            }
        }
    }

    if (!hasPy || !IS_DICT(pyModVal)) return NONE_VAL;

    Value getArgs[2] = { pyModVal, OBJ_VAL(name) };
    Value attr = pythonGetAttrNative(2, getArgs);
    if (!IS_NONE(attr)) {
        tableSet(&module->globals, name, attr);
    }
    return attr;
}

bool pyHandleModuleInvoke(ObjModule* module, ObjString* name, int argCount) {
    if (!module || !name) return false;

    Value fn = pyModuleResolveAttr(module, name);
    if (IS_NONE(fn)) {
        runtimeError("Module '%s' has no function '%s'.", objStringChars(module->name), objStringChars(name));
        return false;
    }

    vm.stackTop[-argCount - 1] = fn;
    return callValue(fn, argCount);
}

bool pyHandleCallKw(Value callee, ObjDict* kwDict, int posArgCount) {
    if (!IS_DICT(callee)) {
        runtimeError("Callee does not support keyword arguments.");
        return false;
    }

    ObjDict* dict = AS_DICT(callee);
    if (!dict->isPyHandle) {
        runtimeError("Callee does not support keyword arguments.");
        return false;
    }

    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt || !rt->isInitialized || !rt->PyObject_Call) {
        runtimeError("CPython runtime or PyObject_Call not available.");
        return false;
    }

    Value hVal;
    if (!dictGetByCString(dict, "__handle__", &hVal) || !IS_INT(hVal)) {
        runtimeError("Invalid Python handle.");
        return false;
    }

    PyObjectPtr target = getPyHandle((int)AS_INT(hVal));
    if (!target) {
        runtimeError("Python target handle is expired or invalid.");
        return false;
    }

    PyObjectPtr pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New((Py_ssize_t_shim)posArgCount) : NULL;
    Value* posArgs = vm.stackTop - posArgCount;
    for (int i = 0; i < posArgCount; i++) {
        PyObjectPtr item = rudyValueToPyObject(rt, posArgs[i]);
        if (pyArgsTuple && rt->PyTuple_SetItem) {
            rt->PyTuple_SetItem(pyArgsTuple, (Py_ssize_t_shim)i, item);
        }
    }

    PyObjectPtr pyKwDict = rt->PyDict_New ? rt->PyDict_New() : NULL;
    if (kwDict && pyKwDict && rt->PyDict_SetItemString) {
        for (int i = 0; i < kwDict->capacity; i++) {
            DictEntry* e = &kwDict->entries[i];
            if (e->isOccupied && !e->isTombstone && IS_STRING(e->key)) {
                PyObjectPtr v = rudyValueToPyObject(rt, e->value);
                rt->PyDict_SetItemString(pyKwDict, AS_CSTRING(e->key), v);
                if (rt->Py_DecRef) rt->Py_DecRef(v);
            }
        }
    }

    if (!pyArgsTuple) pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New(0) : NULL;
    if (!pyKwDict) pyKwDict = rt->PyDict_New ? rt->PyDict_New() : NULL;

    if (rt->PyErr_Clear) rt->PyErr_Clear();
    PyObjectPtr res = rt->PyObject_Call(target, pyArgsTuple, pyKwDict);
    if (pyArgsTuple && rt->Py_DecRef) rt->Py_DecRef(pyArgsTuple);
    if (pyKwDict && rt->Py_DecRef) rt->Py_DecRef(pyKwDict);

    if (!res) {
        char errBuf[256];
        if (rt->PyErr_Fetch && rt->PyErr_Occurred && rt->PyErr_Occurred()) {
            PyObjectPtr pType = NULL, pVal = NULL, pTb = NULL;
            rt->PyErr_Fetch(&pType, &pVal, &pTb);
            if (pVal && rt->PyObject_Str) {
                PyObjectPtr s = rt->PyObject_Str(pVal);
                if (s && rt->PyUnicode_AsUTF8) {
                    const char* str = rt->PyUnicode_AsUTF8(s);
                    snprintf(errBuf, sizeof(errBuf), "%s", str ? str : "unknown");
                    if (rt->Py_DecRef) rt->Py_DecRef(s);
                }
            }
            if (pType && rt->Py_DecRef) rt->Py_DecRef(pType);
            if (pVal && rt->Py_DecRef) rt->Py_DecRef(pVal);
            if (pTb && rt->Py_DecRef) rt->Py_DecRef(pTb);
        } else {
            snprintf(errBuf, sizeof(errBuf), "unknown error");
        }
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python call with kwargs failed: %s", errBuf);
        return false;
    }

    Value out = pyObjectToRudyValue(rt, res);
    if (rt->Py_DecRef) rt->Py_DecRef(res);

    vm.stackTop -= (posArgCount + 1);
    push(out);
    return true;
}

bool pyHandleInvokeKw(Value receiver, ObjString* method, int posArgCount) {
    Value fnVal = NONE_VAL;
    if (IS_MODULE(receiver)) {
        fnVal = pyModuleResolveAttr(AS_MODULE(receiver), method);
        if (IS_NONE(fnVal)) {
            runtimeError("Module '%s' has no function '%s'.", objStringChars(AS_MODULE(receiver)->name), objStringChars(method));
            return false;
        }
    } else if (IS_DICT(receiver)) {
        Value getArgs[2] = { receiver, OBJ_VAL(method) };
        fnVal = pythonGetAttrNative(2, getArgs);
        if (IS_NONE(fnVal)) {
            runtimeError("Python object has no method '%s'.", objStringChars(method));
            return false;
        }
    } else {
        return false;
    }

    vm.stackTop[-posArgCount - 2] = fnVal;
    return vmExecuteCallKw(posArgCount);
}

bool pyTryDelegateNativeKw(ObjNative* nat, ObjDict* kwDict, int posArgCount) {
    if (!nat || !nat->name) return false;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt || !rt->isInitialized) return false;

    Value pyTorch;
    if (pyLookupModuleCache("torch", &pyTorch) && IS_DICT(pyTorch)) {
        Value getArgs[2] = { pyTorch, OBJ_VAL(nat->name) };
        Value pyFn = pythonGetAttrNative(2, getArgs);
        if (IS_DICT(pyFn) && AS_DICT(pyFn)->isPyHandle) {
            return pyHandleCallKw(pyFn, kwDict, posArgCount);
        }
    }
    return false;
}
