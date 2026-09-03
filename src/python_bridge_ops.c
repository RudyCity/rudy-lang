#include "rudy/python_bridge_internal.h"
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
