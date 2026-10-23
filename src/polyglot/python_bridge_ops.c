#include "rudy/polyglot/python_bridge_internal.h"
#include <string.h>

// ---------------------------------------------------------------------------
// High-Speed Module Cache
// ---------------------------------------------------------------------------
#define MAX_PY_MODULE_CACHE 64
typedef struct {
    char name[64];
    Value cachedVal;
    bool isSet;
} PyModCache;

static PyModCache g_modCache[MAX_PY_MODULE_CACHE];
static int g_modCacheCount = 0;

bool pyLookupModuleCache(const char* name, Value* outVal) {
    if (!name) return false;
    for (int i = 0; i < g_modCacheCount; i++) {
        if (g_modCache[i].isSet && strcmp(g_modCache[i].name, name) == 0) {
            *outVal = g_modCache[i].cachedVal;
            return true;
        }
    }
    return false;
}

void pyInsertModuleCache(const char* name, Value val) {
    if (!name || g_modCacheCount >= MAX_PY_MODULE_CACHE) return;
    for (int i = 0; i < g_modCacheCount; i++) {
        if (g_modCache[i].isSet && strcmp(g_modCache[i].name, name) == 0) {
            g_modCache[i].cachedVal = val;
            return;
        }
    }
    strncpy(g_modCache[g_modCacheCount].name, name, 63);
    g_modCache[g_modCacheCount].name[63] = '\0';
    g_modCache[g_modCacheCount].cachedVal = val;
    g_modCache[g_modCacheCount].isSet = true;
    g_modCacheCount++;
}

void pyClearModuleCache(void) {
    memset(g_modCache, 0, sizeof(g_modCache));
    g_modCacheCount = 0;
}

void pyMarkRoots(void) {
    for (int i = 0; i < g_modCacheCount; i++) {
        if (g_modCache[i].isSet) {
            markValue(g_modCache[i].cachedVal);
        }
    }
}

void pyResetHandles(void) {
    /* peek, not get: resetting handles must not LOAD the bridge. Handles
     * only exist after a py.* native ran, so when the bridge was never
     * loaded there is nothing to decref and the counter clear is all the
     * work this function should do. */
    CPythonRuntime* rt = peekCPythonRuntime();
    if (rt && rt->isInitialized && rt->Py_DecRef) {
        for (int i = 0; i < g_pyHandleCount; i++) {
            if (g_pyHandles[i]) {
                rt->Py_DecRef(g_pyHandles[i]);
                g_pyHandles[i] = NULL;
            }
        }
    }
    g_pyHandleCount = 0;
}

void pyResetBridge(void) {
    pyClearModuleCache();
    pyResetHandles();
}

// ---------------------------------------------------------------------------
// Tensor Interop: py.to_tensor(py_obj) & py.from_tensor(tensor_obj)
// ---------------------------------------------------------------------------
Value pythonToTensorNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) return NONE_VAL;

    PyObjectPtr pyTarget = NULL;
    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value handleVal;
        ObjString* hk = copyString("__handle__", 10);
        push(OBJ_VAL(hk));
        bool hasHandle = dictGet(dict, OBJ_VAL(hk), &handleVal);
        pop();
        if (hasHandle && IS_INT(handleVal)) {
            pyTarget = getPyHandle((int)AS_INT(handleVal));
        }
    } else {
        pyTarget = rudyValueToPyObject(rt, args[0]);
    }

    if (!pyTarget) return NONE_VAL;

    PyObjectPtr pyShape = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(pyTarget, "shape") : NULL;
    if (!pyShape && rt->PyErr_Clear) rt->PyErr_Clear();

    PyObjectPtr pyFlat = NULL;
    PyObjectPtr flattenFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(pyTarget, "flatten") : NULL;
    if (flattenFn) {
        PyObjectPtr emptyArgs = rt->PyTuple_New ? rt->PyTuple_New(0) : NULL;
        PyObjectPtr flatArr = (emptyArgs && rt->PyObject_CallObject) ? rt->PyObject_CallObject(flattenFn, emptyArgs) : NULL;
        if (emptyArgs) rt->Py_DecRef(emptyArgs);
        rt->Py_DecRef(flattenFn);
        if (flatArr) {
            PyObjectPtr tolistFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(flatArr, "tolist") : NULL;
            if (tolistFn) {
                PyObjectPtr noArgs = rt->PyTuple_New ? rt->PyTuple_New(0) : NULL;
                pyFlat = (noArgs && rt->PyObject_CallObject) ? rt->PyObject_CallObject(tolistFn, noArgs) : NULL;
                if (noArgs) rt->Py_DecRef(noArgs);
                rt->Py_DecRef(tolistFn);
            }
            rt->Py_DecRef(flatArr);
        }
    }
    if (rt->PyErr_Clear) rt->PyErr_Clear();

    if (!pyFlat) {
        PyObjectPtr builtins = rt->PyImport_ImportModule ? rt->PyImport_ImportModule("builtins") : NULL;
        if (builtins) {
            PyObjectPtr listFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(builtins, "list") : NULL;
            if (listFn && rt->PyTuple_New && rt->PyTuple_SetItem && rt->PyObject_CallObject) {
                PyObjectPtr argTuple = rt->PyTuple_New(1);
                if (rt->Py_IncRef) rt->Py_IncRef(pyTarget);
                rt->PyTuple_SetItem(argTuple, 0, pyTarget);
                pyFlat = rt->PyObject_CallObject(listFn, argTuple);
                rt->Py_DecRef(argTuple);
                rt->Py_DecRef(listFn);
            }
            rt->Py_DecRef(builtins);
        }
    }
    if (rt->PyErr_Clear) rt->PyErr_Clear();

    if (!pyFlat) return NONE_VAL;

    int ndim = 1;
    int64_t shapeArr[8] = {0};
    if (pyShape && rt->PyTuple_Size) {
        Py_ssize_t_shim dims = rt->PyTuple_Size(pyShape);
        if (dims > 0 && dims <= 8) {
            ndim = (int)dims;
            for (int i = 0; i < ndim; i++) {
                PyObjectPtr dimVal = rt->PyTuple_GetItem(pyShape, i);
                shapeArr[i] = (dimVal && rt->PyLong_AsLongLong) ? rt->PyLong_AsLongLong(dimVal) : 1;
            }
        }
    }

    Py_ssize_t_shim total = rt->PyList_Size ? rt->PyList_Size(pyFlat) : 0;
    if (shapeArr[0] == 0) {
        shapeArr[0] = (int64_t)total;
        ndim = 1;
    }

    ObjTensor* tensor = newTensor(ndim, shapeArr);
    if (!tensor) {
        rt->Py_DecRef(pyFlat);
        if (pyShape) rt->Py_DecRef(pyShape);
        return NONE_VAL;
    }

    for (Py_ssize_t_shim i = 0; i < total && i < tensor->totalElements; i++) {
        PyObjectPtr item = rt->PyList_GetItem ? rt->PyList_GetItem(pyFlat, i) : NULL;
        if (!item) continue;
        if (rt->pyFloatType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(item, rt->pyFloatType) && rt->PyFloat_AsDouble) {
            tensor->data[i] = rt->PyFloat_AsDouble(item);
        } else if (rt->pyIntType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(item, rt->pyIntType) && rt->PyLong_AsLongLong) {
            tensor->data[i] = (double)rt->PyLong_AsLongLong(item);
        } else if (rt->PyFloat_AsDouble) {
            tensor->data[i] = rt->PyFloat_AsDouble(item);
        }
    }

    rt->Py_DecRef(pyFlat);
    if (pyShape) rt->Py_DecRef(pyShape);
    if (rt->PyErr_Clear) rt->PyErr_Clear();
    return OBJ_VAL(tensor);
}

Value pythonFromTensorNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_TENSOR(args[0])) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) return NONE_VAL;

    ObjTensor* t = AS_TENSOR(args[0]);
    if (!rt->PyList_New || !rt->PyList_Append) return NONE_VAL;

    PyObjectPtr pyList = rt->PyList_New(0);
    for (int64_t i = 0; i < t->totalElements; i++) {
        PyObjectPtr val = rt->PyFloat_FromDouble ? rt->PyFloat_FromDouble(t->data[i]) : NULL;
        if (val) {
            rt->PyList_Append(pyList, val);
            rt->Py_DecRef(val);
        }
    }

    PyObjectPtr pyShapeTuple = rt->PyTuple_New ? rt->PyTuple_New(t->ndim) : NULL;
    if (pyShapeTuple && rt->PyTuple_SetItem && rt->PyLong_FromLongLong) {
        for (int i = 0; i < t->ndim; i++) {
            PyObjectPtr dim = rt->PyLong_FromLongLong(t->shape[i]);
            rt->PyTuple_SetItem(pyShapeTuple, (Py_ssize_t_shim)i, dim);
        }
    }

    PyObjectPtr npMod = rt->PyImport_ImportModule ? rt->PyImport_ImportModule("numpy") : NULL;
    if (npMod) {
        PyObjectPtr arrayFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(npMod, "array") : NULL;
        if (arrayFn && rt->PyTuple_New && rt->PyTuple_SetItem && rt->PyObject_CallObject) {
            PyObjectPtr arrArgs = rt->PyTuple_New(1);
            rt->PyTuple_SetItem(arrArgs, 0, pyList);
            PyObjectPtr rawArr = rt->PyObject_CallObject(arrayFn, arrArgs);
            rt->Py_DecRef(arrArgs);
            rt->Py_DecRef(arrayFn);
            if (rawArr) {
                PyObjectPtr reshapeFn = pyShapeTuple ? rt->PyObject_GetAttrString(rawArr, "reshape") : NULL;
                if (reshapeFn) {
                    PyObjectPtr rArgs = rt->PyTuple_New(1);
                    rt->PyTuple_SetItem(rArgs, 0, pyShapeTuple);
                    PyObjectPtr reshaped = rt->PyObject_CallObject(reshapeFn, rArgs);
                    rt->Py_DecRef(rArgs);
                    rt->Py_DecRef(reshapeFn);
                    rt->Py_DecRef(rawArr);
                    rt->Py_DecRef(npMod);
                    if (reshaped) {
                        return pyObjectToRudyValue(rt, reshaped);
                    }
                }
                rt->Py_DecRef(npMod);
                return pyObjectToRudyValue(rt, rawArr);
            }
        }
        rt->Py_DecRef(npMod);
    }
    if (pyShapeTuple) rt->Py_DecRef(pyShapeTuple);
    return pyObjectToRudyValue(rt, pyList);
}

// ---------------------------------------------------------------------------
// Memory Management: py.release(handle) & py.gc_collect()
// ---------------------------------------------------------------------------
Value pythonReleaseHandleNative(int argCount, Value* args) {
    if (argCount < 1) return FALSE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) return FALSE_VAL;

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value handleVal;
        ObjString* hk = copyString("__handle__", 10);
        push(OBJ_VAL(hk));
        bool hasHandle = dictGet(dict, OBJ_VAL(hk), &handleVal);
        pop();
        if (hasHandle && IS_INT(handleVal)) {
            int id = (int)AS_INT(handleVal);
            if (id >= 0 && id < g_pyHandleCount && g_pyHandles[id]) {
                if (rt->Py_DecRef) rt->Py_DecRef(g_pyHandles[id]);
                g_pyHandles[id] = NULL;
                return TRUE_VAL;
            }
        }
    }
    return FALSE_VAL;
}

Value pythonGcCollectNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) return INT_VAL(0);

    PyObjectPtr gcMod = rt->PyImport_ImportModule ? rt->PyImport_ImportModule("gc") : NULL;
    if (gcMod) {
        PyObjectPtr collectFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(gcMod, "collect") : NULL;
        if (collectFn && rt->PyTuple_New && rt->PyObject_CallObject) {
            PyObjectPtr noArgs = rt->PyTuple_New(0);
            PyObjectPtr res = rt->PyObject_CallObject(collectFn, noArgs);
            rt->Py_DecRef(noArgs);
            rt->Py_DecRef(collectFn);
            rt->Py_DecRef(gcMod);
            if (res) {
                long long n = rt->PyLong_AsLongLong ? rt->PyLong_AsLongLong(res) : 0;
                rt->Py_DecRef(res);
                return INT_VAL(n);
            }
        }
        rt->Py_DecRef(gcMod);
    }
    return INT_VAL(0);
}

// ---------------------------------------------------------------------------
// Indexing & Slicing Protocol: obj[key], obj[key] = val, len(obj)
// ---------------------------------------------------------------------------
Value pythonGetItemNative(Value receiver, Value indexVal) {
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized || !rt->PyObject_GetItem) return NONE_VAL;

    PyObjectPtr pyTarget = NULL;
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            pyTarget = getPyHandle((int)AS_INT(handleVal));
        }
    }
    if (!pyTarget) return NONE_VAL;

    PyObjectPtr pyKey = rudyValueToPyObject(rt, indexVal);
    if (!pyKey) return NONE_VAL;

    PyObjectPtr res = rt->PyObject_GetItem(pyTarget, pyKey);
    rt->Py_DecRef(pyKey);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, res);
    rt->Py_DecRef(res);
    return out;
}

bool pythonSetItemNative(Value receiver, Value indexVal, Value value) {
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized || !rt->PyObject_SetItem) return false;

    PyObjectPtr pyTarget = NULL;
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            pyTarget = getPyHandle((int)AS_INT(handleVal));
        }
    }
    if (!pyTarget) return false;

    PyObjectPtr pyKey = rudyValueToPyObject(rt, indexVal);
    PyObjectPtr pyVal = rudyValueToPyObject(rt, value);
    if (!pyKey || !pyVal) {
        if (pyKey) rt->Py_DecRef(pyKey);
        if (pyVal) rt->Py_DecRef(pyVal);
        return false;
    }

    int err = rt->PyObject_SetItem(pyTarget, pyKey, pyVal);
    rt->Py_DecRef(pyKey);
    rt->Py_DecRef(pyVal);

    if (err != 0) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        return false;
    }
    return true;
}

int64_t pythonSizeNative(Value receiver) {
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized || !rt->PyObject_Size) return -1;

    PyObjectPtr pyTarget = NULL;
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            pyTarget = getPyHandle((int)AS_INT(handleVal));
        }
    }
    if (!pyTarget) return -1;

    Py_ssize_t_shim sz = rt->PyObject_Size(pyTarget);
    if (sz < 0) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        return -1;
    }
    return (int64_t)sz;
}

// ---------------------------------------------------------------------------
// Kwargs Call & Reflection: py.call_kw(fn, args, kwargs) & py.dir(obj)
// ---------------------------------------------------------------------------
Value pythonCallKwNative(int argCount, Value* args) {
    if (argCount < 2) {
        runtimeError("py.call_kw() requires at least target and kwargs dict.");
        return NONE_VAL;
    }
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        if (IS_STRING(args[0])) {
            Value firstArg = NONE_VAL;
            if (argCount >= 2) {
                if (IS_LIST(args[1])) {
                    ObjList* l = AS_LIST(args[1]);
                    if (l->items.count > 0) firstArg = l->items.values[0];
                } else if (!IS_DICT(args[1])) {
                    firstArg = args[1];
                }
            }
            Value cArgs[2] = { args[0], firstArg };
            return pythonCallNative(2, cArgs);
        }
        return NONE_VAL;
    }
    if (!rt->PyObject_Call) {
        runtimeError("CPython runtime or PyObject_Call not available.");
        return NONE_VAL;
    }

    PyObjectPtr target = NULL;
    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value hVal;
        if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
            target = getPyHandle((int)AS_INT(hVal));
            if (target && rt->Py_IncRef) rt->Py_IncRef(target);
        }
    } else if (IS_STRING(args[0])) {
        const char* fnName = AS_CSTRING(args[0]);
        PyObjectPtr mainMod = rt->PyImport_AddModule ? rt->PyImport_AddModule("__main__") : NULL;
        if (mainMod && rt->PyObject_GetAttrString) target = rt->PyObject_GetAttrString(mainMod, fnName);
        if (!target && rt->PyImport_ImportModule && rt->PyObject_GetAttrString) {
            if (rt->PyErr_Clear) rt->PyErr_Clear();
            PyObjectPtr builtins = rt->PyImport_ImportModule("builtins");
            if (builtins) {
                target = rt->PyObject_GetAttrString(builtins, fnName);
                rt->Py_DecRef(builtins);
            }
        }
    }
    if (!target) {
        runtimeError("py.call_kw(): invalid target callable.");
        return NONE_VAL;
    }

    PyObjectPtr pyArgsTuple = NULL;
    PyObjectPtr pyKwDict = NULL;

    if (argCount == 2 && IS_DICT(args[1])) {
        pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New(0) : NULL;
        pyKwDict = rudyValueToPyObject(rt, args[1]);
    } else if (argCount >= 3) {
        if (IS_LIST(args[1])) {
            ObjList* l = AS_LIST(args[1]);
            pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New(l->items.count) : NULL;
            for (int i = 0; i < l->items.count; i++) {
                PyObjectPtr item = rudyValueToPyObject(rt, l->items.values[i]);
                if (rt->PyTuple_SetItem) rt->PyTuple_SetItem(pyArgsTuple, i, item);
            }
        } else {
            pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New(1) : NULL;
            if (pyArgsTuple && rt->PyTuple_SetItem) {
                rt->PyTuple_SetItem(pyArgsTuple, 0, rudyValueToPyObject(rt, args[1]));
            }
        }
        if (IS_DICT(args[2])) {
            pyKwDict = rudyValueToPyObject(rt, args[2]);
        }
    }

    if (!pyArgsTuple) pyArgsTuple = rt->PyTuple_New ? rt->PyTuple_New(0) : NULL;
    if (!pyKwDict) pyKwDict = rt->PyDict_New ? rt->PyDict_New() : NULL;

    if (rt->PyErr_Clear) rt->PyErr_Clear();
    PyObjectPtr res = rt->PyObject_Call(target, pyArgsTuple, pyKwDict);
    if (pyArgsTuple) rt->Py_DecRef(pyArgsTuple);
    if (pyKwDict) rt->Py_DecRef(pyKwDict);
    rt->Py_DecRef(target);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python call_kw raised an exception.");
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, res);
    rt->Py_DecRef(res);
    return out;
}

Value pythonDirNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        listAppend(list, OBJ_VAL(copyString("__doc__", 7)));
        listAppend(list, OBJ_VAL(copyString("__name__", 8)));
        listAppend(list, OBJ_VAL(copyString("__package__", 11)));
        listAppend(list, OBJ_VAL(copyString("__loader__", 10)));
        listAppend(list, OBJ_VAL(copyString("__spec__", 8)));
        if (IS_STRING(args[0]) && strcmp(AS_CSTRING(args[0]), "math") == 0) {
            listAppend(list, OBJ_VAL(copyString("pi", 2)));
            listAppend(list, OBJ_VAL(copyString("e", 1)));
            listAppend(list, OBJ_VAL(copyString("sqrt", 4)));
            listAppend(list, OBJ_VAL(copyString("sin", 3)));
            listAppend(list, OBJ_VAL(copyString("cos", 3)));
        }
        pop();
        return OBJ_VAL(list);
    }

    PyObjectPtr target = NULL;
    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value hVal;
        if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
            target = getPyHandle((int)AS_INT(hVal));
        }
    } else if (IS_INT(args[0])) {
        target = getPyHandle((int)AS_INT(args[0]));
    } else if (IS_STRING(args[0])) {
        const char* name = AS_CSTRING(args[0]);
        if (rt->PyImport_ImportModule) target = rt->PyImport_ImportModule(name);
    }
    if (!target) return NONE_VAL;

    if (!rt->PyObject_Dir) {
        // Fallback: call builtins.dir(target)
        PyObjectPtr builtins = rt->PyImport_ImportModule ? rt->PyImport_ImportModule("builtins") : NULL;
        if (builtins) {
            PyObjectPtr dirFn = rt->PyObject_GetAttrString ? rt->PyObject_GetAttrString(builtins, "dir") : NULL;
            if (dirFn && rt->PyTuple_New && rt->PyTuple_SetItem && rt->PyObject_CallObject) {
                PyObjectPtr t = rt->PyTuple_New(1);
                if (rt->Py_IncRef) rt->Py_IncRef(target);
                rt->PyTuple_SetItem(t, 0, target);
                PyObjectPtr res = rt->PyObject_CallObject(dirFn, t);
                rt->Py_DecRef(t);
                rt->Py_DecRef(dirFn);
                rt->Py_DecRef(builtins);
                if (res) {
                    Value out = pyObjectToRudyValue(rt, res);
                    rt->Py_DecRef(res);
                    return out;
                }
            }
            rt->Py_DecRef(builtins);
        }
        return NONE_VAL;
    }

    PyObjectPtr dirList = rt->PyObject_Dir(target);
    if (!dirList) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, dirList);
    rt->Py_DecRef(dirList);
    return out;
}

// ---------------------------------------------------------------------------
// Globals Management: py.set_global(name, val) & py.get_global(name)
// ---------------------------------------------------------------------------
#define PY_FB_MAX_GLOBALS 64
typedef struct {
    char name[64];
    Value val;
    bool isSet;
} PyFbGlobal;

static PyFbGlobal g_fbGlobals[PY_FB_MAX_GLOBALS];
static int g_fbGlobalCount = 0;

Value pythonSetGlobalNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0])) return FALSE_VAL;
    const char* name = AS_CSTRING(args[0]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr mainMod = rt->PyImport_AddModule ? rt->PyImport_AddModule("__main__") : NULL;
        if (!mainMod) return FALSE_VAL;
        PyObjectPtr mainDict = rt->PyModule_GetDict ? rt->PyModule_GetDict(mainMod) : NULL;
        if (!mainDict || !rt->PyDict_SetItemString) return FALSE_VAL;
        PyObjectPtr pyVal = rudyValueToPyObject(rt, args[1]);
        if (!pyVal) return FALSE_VAL;
        int rc = rt->PyDict_SetItemString(mainDict, name, pyVal);
        rt->Py_DecRef(pyVal);
        return BOOL_VAL(rc == 0);
    }

    // Fallback mode globals
    for (int i = 0; i < g_fbGlobalCount; i++) {
        if (g_fbGlobals[i].isSet && strcmp(g_fbGlobals[i].name, name) == 0) {
            g_fbGlobals[i].val = args[1];
            return TRUE_VAL;
        }
    }
    if (g_fbGlobalCount < PY_FB_MAX_GLOBALS) {
        strncpy(g_fbGlobals[g_fbGlobalCount].name, name, 63);
        g_fbGlobals[g_fbGlobalCount].name[63] = '\0';
        g_fbGlobals[g_fbGlobalCount].val = args[1];
        g_fbGlobals[g_fbGlobalCount].isSet = true;
        g_fbGlobalCount++;
        return TRUE_VAL;
    }
    return FALSE_VAL;
}

Value pythonGetGlobalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* name = AS_CSTRING(args[0]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr mainMod = rt->PyImport_AddModule ? rt->PyImport_AddModule("__main__") : NULL;
        if (!mainMod) return NONE_VAL;
        PyObjectPtr mainDict = rt->PyModule_GetDict ? rt->PyModule_GetDict(mainMod) : NULL;
        if (!mainDict || !rt->PyDict_GetItemString) return NONE_VAL;
        PyObjectPtr item = rt->PyDict_GetItemString(mainDict, name);
        if (!item) {
            if (rt->PyErr_Clear) rt->PyErr_Clear();
            return NONE_VAL;
        }
        return pyObjectToRudyValue(rt, item);
    }

    // Fallback mode globals
    for (int i = 0; i < g_fbGlobalCount; i++) {
        if (g_fbGlobals[i].isSet && strcmp(g_fbGlobals[i].name, name) == 0) {
            return g_fbGlobals[i].val;
        }
    }
    return NONE_VAL;
}

// ---------------------------------------------------------------------------
// Attribute & Inspection: py.has_attr, py.del_attr, py.str, py.repr, py.len, py.isinstance, py.to_rudy
// ---------------------------------------------------------------------------
Value pythonHasAttrNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) return FALSE_VAL;
    const char* attrName = AS_CSTRING(args[1]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr target = NULL;
        bool needDecRef = false;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                target = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            target = getPyHandle((int)AS_INT(args[0]));
        } else if (IS_STRING(args[0])) {
            target = rt->PyImport_ImportModule ? rt->PyImport_ImportModule(AS_CSTRING(args[0])) : NULL;
            needDecRef = (target != NULL);
        }

        if (target && rt->PyObject_HasAttrString) {
            int has = rt->PyObject_HasAttrString(target, attrName);
            if (needDecRef) rt->Py_DecRef(target);
            return BOOL_VAL(has != 0);
        }
        if (needDecRef) rt->Py_DecRef(target);
    }

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value dummy;
        return BOOL_VAL(dictGet(dict, args[1], &dummy));
    }
    return FALSE_VAL;
}

Value pythonDelAttrNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) return FALSE_VAL;
    const char* attrName = AS_CSTRING(args[1]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr target = NULL;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                target = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            target = getPyHandle((int)AS_INT(args[0]));
        }

        if (target && rt->PyObject_SetAttrString) {
            int rc = rt->PyObject_SetAttrString(target, attrName, NULL);
            if (rc != 0) {
                if (rt->PyErr_Clear) rt->PyErr_Clear();
                return FALSE_VAL;
            }
            return TRUE_VAL;
        }
    }

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        return BOOL_VAL(dictDelete(dict, args[1]));
    }
    return FALSE_VAL;
}

Value pythonStrNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr target = NULL;
        bool needDecRef = false;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                target = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            target = getPyHandle((int)AS_INT(args[0]));
        }
        if (!target) {
            target = rudyValueToPyObject(rt, args[0]);
            needDecRef = (target != NULL);
        }

        if (target && rt->PyObject_Str) {
            PyObjectPtr s = rt->PyObject_Str(target);
            if (needDecRef) rt->Py_DecRef(target);
            if (s && rt->PyUnicode_AsUTF8) {
                const char* str = rt->PyUnicode_AsUTF8(s);
                Value res = OBJ_VAL(copyString(str ? str : "", str ? (int)strlen(str) : 0));
                rt->Py_DecRef(s);
                return res;
            }
        }
    }

    if (IS_STRING(args[0])) return args[0];
    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value rVal;
        if (dictGetByCString(dict, "__repr__", &rVal) && IS_STRING(rVal)) return rVal;
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "<PyObject>");
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

Value pythonReprNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr target = NULL;
        bool needDecRef = false;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                target = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            target = getPyHandle((int)AS_INT(args[0]));
        }
        if (!target) {
            target = rudyValueToPyObject(rt, args[0]);
            needDecRef = (target != NULL);
        }

        if (target && rt->PyObject_Repr) {
            PyObjectPtr s = rt->PyObject_Repr(target);
            if (needDecRef) rt->Py_DecRef(target);
            if (s && rt->PyUnicode_AsUTF8) {
                const char* str = rt->PyUnicode_AsUTF8(s);
                Value res = OBJ_VAL(copyString(str ? str : "", str ? (int)strlen(str) : 0));
                rt->Py_DecRef(s);
                return res;
            }
        }
    }

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value rVal;
        if (dictGetByCString(dict, "__repr__", &rVal) && IS_STRING(rVal)) return rVal;
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "<PyObject>");
    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

Value pythonLenNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    int64_t sz = pythonSizeNative(args[0]);
    if (sz >= 0) return INT_VAL(sz);
    if (IS_LIST(args[0])) return INT_VAL((int64_t)AS_LIST(args[0])->items.count);
    if (IS_DICT(args[0])) return INT_VAL((int64_t)AS_DICT(args[0])->count);
    if (IS_STRING(args[0])) return INT_VAL((int64_t)AS_STRING(args[0])->length);
    return NONE_VAL;
}

Value pythonIsInstanceNative(int argCount, Value* args) {
    if (argCount < 2) return FALSE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized && rt->PyObject_IsInstance) {
        PyObjectPtr target = NULL;
        bool needDecRef = false;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                target = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            target = getPyHandle((int)AS_INT(args[0]));
        }
        if (!target) {
            target = rudyValueToPyObject(rt, args[0]);
            needDecRef = (target != NULL);
        }

        if (target) {
            PyObjectPtr typeObj = NULL;
            bool typeNeedDecRef = false;
            if (IS_STRING(args[1])) {
                const char* tn = AS_CSTRING(args[1]);
                if (strcmp(tn, "int") == 0) typeObj = rt->pyIntType;
                else if (strcmp(tn, "float") == 0) typeObj = rt->pyFloatType;
                else if (strcmp(tn, "str") == 0) typeObj = rt->pyStrType;
                else if (strcmp(tn, "list") == 0) typeObj = rt->pyListType;
                else if (strcmp(tn, "tuple") == 0) typeObj = rt->pyTupleType;
                else if (strcmp(tn, "dict") == 0) typeObj = rt->pyDictType;
                else if (strcmp(tn, "bool") == 0) typeObj = rt->pyBoolType;
                else {
                    PyObjectPtr builtins = rt->PyImport_ImportModule ? rt->PyImport_ImportModule("builtins") : NULL;
                    if (builtins && rt->PyObject_GetAttrString) {
                        typeObj = rt->PyObject_GetAttrString(builtins, tn);
                        typeNeedDecRef = (typeObj != NULL);
                        rt->Py_DecRef(builtins);
                    }
                }
            } else if (IS_DICT(args[1])) {
                ObjDict* d = AS_DICT(args[1]);
                Value hVal;
                if (dictGetByCString(d, "__handle__", &hVal) && IS_INT(hVal)) {
                    typeObj = getPyHandle((int)AS_INT(hVal));
                }
            }

            if (typeObj) {
                int res = rt->PyObject_IsInstance(target, typeObj);
                if (typeNeedDecRef) rt->Py_DecRef(typeObj);
                if (needDecRef) rt->Py_DecRef(target);
                if (res < 0) {
                    if (rt->PyErr_Clear) rt->PyErr_Clear();
                    return FALSE_VAL;
                }
                return BOOL_VAL(res != 0);
            }
            if (needDecRef) rt->Py_DecRef(target);
        }
    }

    if (IS_STRING(args[1])) {
        const char* tn = AS_CSTRING(args[1]);
        if (strcmp(tn, "int") == 0) return BOOL_VAL(IS_INT(args[0]));
        if (strcmp(tn, "float") == 0) return BOOL_VAL(IS_NUMBER(args[0]));
        if (strcmp(tn, "str") == 0) return BOOL_VAL(IS_STRING(args[0]));
        if (strcmp(tn, "list") == 0) return BOOL_VAL(IS_LIST(args[0]));
        if (strcmp(tn, "dict") == 0) return BOOL_VAL(IS_DICT(args[0]));
        if (strcmp(tn, "bool") == 0) return BOOL_VAL(IS_BOOL(args[0]));
    }
    return FALSE_VAL;
}

Value pythonToRudyNative(int argCount, Value* args) {
    if (argCount < 1) return NONE_VAL;
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized && IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value hVal;
        if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
            PyObjectPtr target = getPyHandle((int)AS_INT(hVal));
            if (target) {
                return pyObjectToRudyValue(rt, target);
            }
        }
    }
    return args[0];
}

Value pythonTupleNative(int argCount, Value* args) {
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt || !rt->isInitialized || !rt->PyTuple_New) {
        runtimeError("CPython runtime not initialized.");
        return NONE_VAL;
    }
    PyObjectPtr tupleObj = NULL;
    if (argCount == 1 && IS_LIST(args[0])) {
        ObjList* list = AS_LIST(args[0]);
        tupleObj = rt->PyTuple_New((Py_ssize_t_shim)list->items.count);
        for (int i = 0; i < list->items.count; i++) {
            PyObjectPtr item = rudyValueToPyObject(rt, list->items.values[i]);
            rt->PyTuple_SetItem(tupleObj, (Py_ssize_t_shim)i, item);
        }
    } else {
        tupleObj = rt->PyTuple_New((Py_ssize_t_shim)argCount);
        for (int i = 0; i < argCount; i++) {
            PyObjectPtr item = rudyValueToPyObject(rt, args[i]);
            rt->PyTuple_SetItem(tupleObj, (Py_ssize_t_shim)i, item);
        }
    }
    int h = registerPyHandle(rt, tupleObj);
    ObjDict* dict = newDict();
    dict->isPyHandle = true;
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("__type__", 8)), OBJ_VAL(copyString("PyTuple", 7)));
    dictSet(dict, OBJ_VAL(copyString("__handle__", 10)), INT_VAL(h));
    if (rt->PyObject_Str) {
        PyObjectPtr strObj = rt->PyObject_Str(tupleObj);
        if (strObj) {
            const char* s = rt->PyUnicode_AsUTF8(strObj);
            if (s) dictSet(dict, OBJ_VAL(copyString("__repr__", 8)), OBJ_VAL(copyString(s, (int)strlen(s))));
            rt->Py_DecRef(strObj);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

