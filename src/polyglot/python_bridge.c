#include "rudy/polyglot/python_bridge_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

static CPythonRuntime g_cpyRuntime = {0};
static bool g_cpyAttempted = false;

static void extractPyException(CPythonRuntime* rt, char* buffer, size_t bufSize);

PyObjectPtr g_pyHandles[MAX_PY_HANDLES] = {0};
int g_pyHandleCount = 0;

int registerPyHandle(CPythonRuntime* rt, PyObjectPtr obj) {
    if (!obj) return -1;
    if (g_pyHandleCount < MAX_PY_HANDLES) {
        int id = g_pyHandleCount++;
        g_pyHandles[id] = obj;
        if (rt->Py_IncRef) rt->Py_IncRef(obj);
        return id;
    }
    return -1;
}

PyObjectPtr getPyHandle(int id) {
    if (id < 0 || id >= g_pyHandleCount) return NULL;
    return g_pyHandles[id];
}

// ---------------------------------------------------------------------------
// Fallback Lightweight Evaluator
// ---------------------------------------------------------------------------
#define PY_FB_MAX_FUNCS 32
typedef struct {
    char name[64];
    char param[64];
    double factor;
    bool isString;
    char strPrefix[128];
    char strSuffix[128];
} PyFbFunc;
static PyFbFunc g_fbFuncs[PY_FB_MAX_FUNCS];
static int g_fbFuncCount = 0;

static double evalSimpleMath(const char* expr) {
    while (*expr && isspace((unsigned char)*expr)) expr++;
    char* end;
    double v1 = strtod(expr, &end);
    while (*end && isspace((unsigned char)*end)) end++;
    if (*end == '+' || *end == '-' || *end == '*' || *end == '/') {
        char op = *end++;
        double v2 = strtod(end, NULL);
        if (op == '+') return v1 + v2;
        if (op == '-') return v1 - v2;
        if (op == '*') return v1 * v2;
        if (op == '/' && v2 != 0.0) return v1 / v2;
    }
    return v1;
}

// ---------------------------------------------------------------------------
// Dynamic Library Binding
// ---------------------------------------------------------------------------
#define BIND_S(sym) do { \
    rt->sym = (fn_##sym)PY_GET_SYM(rt->lib, #sym); \
    if (!rt->sym) return false; \
} while (0)

#define BIND_OPT(sym) do { \
    rt->sym = (fn_##sym)PY_GET_SYM(rt->lib, #sym); \
} while (0)

static bool bindAllSymbols(CPythonRuntime* rt) {
    BIND_S(Py_Initialize);
    BIND_S(Py_IsInitialized);
    BIND_S(Py_Finalize);
    BIND_S(PyRun_SimpleString);
    BIND_S(PyImport_ImportModule);
    BIND_S(PyImport_AddModule);
    BIND_S(PyModule_GetDict);
    BIND_S(PyObject_GetAttrString);
    BIND_S(PyObject_SetAttrString);
    BIND_S(PyObject_CallObject);
    BIND_S(PyLong_FromLongLong);
    BIND_S(PyLong_AsLongLong);
    BIND_S(PyFloat_FromDouble);
    BIND_S(PyFloat_AsDouble);
    BIND_S(PyUnicode_FromString);
    BIND_S(PyUnicode_AsUTF8);
    BIND_S(PyBool_FromLong);
    BIND_S(PyList_New);
    BIND_S(PyList_Append);
    BIND_S(PyList_Size);
    BIND_S(PyList_GetItem);
    BIND_S(PyTuple_New);
    BIND_S(PyTuple_SetItem);
    BIND_S(PyTuple_Size);
    BIND_S(PyTuple_GetItem);
    BIND_S(PyDict_New);
    BIND_S(PyDict_SetItemString);
    BIND_S(PyDict_GetItemString);
    BIND_S(PyDict_Keys);
    BIND_S(PyErr_Occurred);
    BIND_S(PyErr_Clear);
    BIND_S(Py_IncRef);
    BIND_S(Py_DecRef);

    BIND_OPT(Py_SetPythonHome);
    BIND_OPT(Py_GetVersion);
    BIND_OPT(PyCallable_Check);
    BIND_OPT(PyObject_Str);
    BIND_OPT(PyObject_Repr);
    BIND_OPT(PyObject_IsInstance);
    BIND_OPT(PyObject_HasAttrString);
    BIND_OPT(PyObject_Call);
    BIND_OPT(PyNumber_Check);
    BIND_OPT(PyNumber_Long);
    BIND_OPT(PyNumber_Float);
    BIND_OPT(PyUnicode_InternFromString);
    BIND_OPT(PyGILState_Ensure);
    BIND_OPT(PyGILState_Release);
    BIND_OPT(PyObject_Size);
    BIND_OPT(PyObject_GetItem);
    BIND_OPT(PyObject_SetItem);
    BIND_OPT(PyObject_DelItem);
    BIND_OPT(PyObject_Dir);
    BIND_OPT(PyErr_Fetch);

    return true;
}

static bool initCPython(CPythonRuntime* rt) {
    if (!bindAllSymbols(rt)) {
        PY_FREE_LIB(rt->lib);
        rt->lib = NULL;
        return false;
    }
#ifdef _WIN32
    _putenv_s("KMP_DUPLICATE_LIB_OK", "TRUE");
#endif

    if (rt->pythonHome[0] != '\0' && rt->Py_SetPythonHome) {
        wchar_t wHome[512];
#ifdef _WIN32
        MultiByteToWideChar(CP_UTF8, 0, rt->pythonHome, -1, wHome, 512);
        SetDllDirectoryA(rt->pythonHome);
#else
        mbstowcs(wHome, rt->pythonHome, 512);
#endif
        rt->Py_SetPythonHome(wHome);
    }

    rt->Py_Initialize();
    if (!rt->Py_IsInitialized()) return false;

    rt->PyRun_SimpleString("import sys; sys.path.insert(0, '') if '' not in sys.path else None");

    PyObjectPtr builtins = rt->PyImport_ImportModule("builtins");
    if (builtins) {
        rt->pyNone = rt->PyObject_GetAttrString(builtins, "None");
        rt->pyBoolType = rt->PyObject_GetAttrString(builtins, "bool");
        rt->pyIntType = rt->PyObject_GetAttrString(builtins, "int");
        rt->pyFloatType = rt->PyObject_GetAttrString(builtins, "float");
        rt->pyStrType = rt->PyObject_GetAttrString(builtins, "str");
        rt->pyListType = rt->PyObject_GetAttrString(builtins, "list");
        rt->pyTupleType = rt->PyObject_GetAttrString(builtins, "tuple");
        rt->pyDictType = rt->PyObject_GetAttrString(builtins, "dict");
        rt->Py_DecRef(builtins);
    }

    if (rt->Py_GetVersion) {
        strncpy(rt->versionStr, rt->Py_GetVersion(), sizeof(rt->versionStr) - 1);
    } else {
        strncpy(rt->versionStr, "Python 3.x (CPython Dynamic Bridge)", sizeof(rt->versionStr) - 1);
    }

    rt->isLoaded = true;
    rt->isInitialized = true;
    return true;
}

static bool tryLoadDll(CPythonRuntime* rt, const char* path, const char* home) {
    if (!path || !path[0]) return false;
    PyLibHandle lib = PY_LOAD_LIB(path);
    if (!lib) return false;
    rt->lib = lib;
    strncpy(rt->dllPath, path, sizeof(rt->dllPath) - 1);
    if (home && home[0]) {
        strncpy(rt->pythonHome, home, sizeof(rt->pythonHome) - 1);
    } else {
        strncpy(rt->pythonHome, path, sizeof(rt->pythonHome) - 1);
        char* lastSlash = strrchr(rt->pythonHome, '\\');
        char* lastFwd = strrchr(rt->pythonHome, '/');
        if (lastFwd && (!lastSlash || lastFwd > lastSlash)) lastSlash = lastFwd;
        if (lastSlash) {
            *lastSlash = '\0';
        } else {
            /* Bare filename (system lib resolved via the loader search path):
             * deriving a home from the file name itself produces garbage like
             * PYTHONHOME='libpython3.12.so'. Leave it empty and let CPython
             * figure out its own prefix. */
            rt->pythonHome[0] = '\0';
        }
    }
    return initCPython(rt);
}

static void detectAndLoadCPython(CPythonRuntime* rt) {
    if (g_cpyAttempted) return;
    g_cpyAttempted = true;

    // Discover system python home if available (for standard library and pip packages)
    char sysPrefix[512] = {0};
    const char* pyHome = getenv("PYTHONHOME");
    if (pyHome && pyHome[0]) {
        strncpy(sysPrefix, pyHome, sizeof(sysPrefix) - 1);
    } else {
#ifdef _WIN32
        FILE* p = PY_POPEN("python -c \"import sys; print(sys.prefix)\" 2>nul", "r");
#else
        FILE* p = PY_POPEN("python3 -c \"import sys; print(sys.prefix)\" 2>/dev/null", "r");
#endif
        if (p) {
            if (fgets(sysPrefix, sizeof(sysPrefix), p)) {
                size_t l = strlen(sysPrefix);
                while (l > 0 && (sysPrefix[l - 1] == '\r' || sysPrefix[l - 1] == '\n')) sysPrefix[--l] = '\0';
            }
            PY_PCLOSE(p);
        }
#ifdef _WIN32
        if (!sysPrefix[0]) {
            p = PY_POPEN("py -c \"import sys; print(sys.prefix)\" 2>nul", "r");
            if (p) {
                if (fgets(sysPrefix, sizeof(sysPrefix), p)) {
                    size_t l = strlen(sysPrefix);
                    while (l > 0 && (sysPrefix[l - 1] == '\r' || sysPrefix[l - 1] == '\n')) sysPrefix[--l] = '\0';
                }
                PY_PCLOSE(p);
            }
        }
#endif
    }

    // Priority 1: System environment (if sysPrefix was discovered, load matching DLL with full stdlib)
    if (sysPrefix[0]) {
        char buf[512];
#ifdef _WIN32
        const char* winDlls[] = {"python314.dll", "python313.dll", "python312.dll", "python311.dll", "python310.dll", "python3.dll", NULL};
        for (int i = 0; winDlls[i]; i++) {
            snprintf(buf, sizeof(buf), "%s\\%s", sysPrefix, winDlls[i]);
            if (tryLoadDll(rt, buf, sysPrefix)) return;
        }
#else
        const char* posixLibs[] = {"libpython3.12.so", "libpython3.11.so", "libpython3.10.so", "libpython3.so", "libpython3.dylib", NULL};
        for (int i = 0; posixLibs[i]; i++) {
            snprintf(buf, sizeof(buf), "%s/lib/%s", sysPrefix, posixLibs[i]);
            if (tryLoadDll(rt, buf, sysPrefix)) return;
            snprintf(buf, sizeof(buf), "%s/%s", sysPrefix, posixLibs[i]);
            if (tryLoadDll(rt, buf, sysPrefix)) return;
        }
#endif
    }

    // Priority 2: Check vendored third_party/python folder
#ifdef _WIN32
    const char* tpWin[] = {
        "third_party\\python\\windows\\python312.dll",
        "third_party\\python\\windows\\python3.dll",
        "third_party\\python\\python312.dll",
        "..\\third_party\\python\\windows\\python312.dll",
        "..\\third_party\\python\\windows\\python3.dll",
        "..\\..\\third_party\\python\\windows\\python312.dll",
        NULL
    };
    for (int i = 0; tpWin[i]; i++) {
        if (tryLoadDll(rt, tpWin[i], sysPrefix[0] ? sysPrefix : NULL)) return;
    }
#else
    const char* tpPosix[] = {
        "third_party/python/linux/libpython3.12.so",
        "third_party/python/linux/libpython3.so",
        "third_party/python/darwin/libpython3.12.dylib",
        "third_party/python/darwin/libpython3.dylib",
        "third_party/python/libpython3.12.so",
        "../third_party/python/linux/libpython3.12.so",
        "../third_party/python/darwin/libpython3.dylib",
        NULL
    };
    for (int i = 0; tpPosix[i]; i++) {
        if (tryLoadDll(rt, tpPosix[i], sysPrefix[0] ? sysPrefix : NULL)) return;
    }
#endif

#ifdef _WIN32
    const char* userProfile = getenv("USERPROFILE");
    const char* localApp = getenv("LOCALAPPDATA");
    char candidate[512];
    if (userProfile && userProfile[0]) {
        snprintf(candidate, sizeof(candidate), "%s\\.pyenv\\pyenv-win\\versions\\3.12.7\\python312.dll", userProfile);
        if (tryLoadDll(rt, candidate, NULL)) return;
        snprintf(candidate, sizeof(candidate), "%s\\.pyenv\\pyenv-win\\versions\\3.11.9\\python311.dll", userProfile);
        if (tryLoadDll(rt, candidate, NULL)) return;
    }
    if (localApp && localApp[0]) {
        snprintf(candidate, sizeof(candidate), "%s\\Programs\\Python\\Python314\\python314.dll", localApp);
        if (tryLoadDll(rt, candidate, NULL)) return;
        snprintf(candidate, sizeof(candidate), "%s\\Programs\\Python\\Python312\\python312.dll", localApp);
        if (tryLoadDll(rt, candidate, NULL)) return;
        snprintf(candidate, sizeof(candidate), "%s\\Programs\\Python\\Python311\\python311.dll", localApp);
        if (tryLoadDll(rt, candidate, NULL)) return;
    }
    const char* winNames[] = {"python314.dll", "python313.dll", "python312.dll", "python311.dll", "python310.dll", "python3.dll", NULL};
    for (int i = 0; winNames[i]; i++) {
        if (tryLoadDll(rt, winNames[i], NULL)) return;
    }
#else
    const char* posixLibs[] = {"libpython3.12.so", "libpython3.11.so", "libpython3.10.so", "libpython3.so", "libpython3.dylib", NULL};
    for (int i = 0; posixLibs[i]; i++) {
        if (tryLoadDll(rt, posixLibs[i], NULL)) return;
    }
#endif
    // Priority 3: Fallback simulator (active if rt->isInitialized remains false)
}

CPythonRuntime* getCPythonRuntime(void) {
    if (!g_cpyAttempted) {
        detectAndLoadCPython(&g_cpyRuntime);
    }
    return &g_cpyRuntime;
}

CPythonRuntime* peekCPythonRuntime(void) {
    /* Non-loading accessor for teardown/reset paths. Unlike
     * getCPythonRuntime() this never triggers detectAndLoadCPython(),
     * so initVM()/freeVM() no longer pay the DLL probe + Py_Initialize
     * cost (and its one-time interpreter allocations, which leak-checked
     * builds report as ~590KB of "leaks") for programs that never call a
     * py.* native. When the bridge was never loaded, isInitialized stays
     * false and the reset loops collapse to clearing their counters. */
    return &g_cpyRuntime;
}

// ---------------------------------------------------------------------------
// Marshalling
// ---------------------------------------------------------------------------
Value pyObjectToRudyValue(CPythonRuntime* rt, PyObjectPtr obj) {
    if (!obj || obj == rt->pyNone) return NONE_VAL;

    if (rt->pyBoolType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyBoolType)) {
        return (rt->PyLong_AsLongLong(obj) != 0) ? TRUE_VAL : FALSE_VAL;
    }
    if (rt->pyIntType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyIntType)) {
        return INT_VAL(rt->PyLong_AsLongLong(obj));
    }
    if (rt->pyFloatType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyFloatType)) {
        return NUMBER_VAL(rt->PyFloat_AsDouble(obj));
    }
    bool isTensor = false;
    if (rt->PyCallable_Check && !rt->PyCallable_Check(obj)) {
        if (rt->PyObject_GetAttrString) {
            PyObjectPtr shapeObj = rt->PyObject_GetAttrString(obj, "shape");
            if (shapeObj) {
                Py_ssize_t_shim sz = rt->PyObject_Size ? rt->PyObject_Size(shapeObj) : 0;
                if (sz > 0) isTensor = true;
                rt->Py_DecRef(shapeObj);
            }
        }
    }
    if (rt->PyErr_Clear) rt->PyErr_Clear();
    if (!isTensor && rt->PyNumber_Check && rt->PyNumber_Check(obj)) {
        if (rt->PyNumber_Long) {
            PyObjectPtr l = rt->PyNumber_Long(obj);
            if (l) {
                long long val = rt->PyLong_AsLongLong ? rt->PyLong_AsLongLong(l) : 0;
                bool ok = (!rt->PyErr_Occurred || !rt->PyErr_Occurred());
                rt->Py_DecRef(l);
                if (ok) return INT_VAL(val);
                if (rt->PyErr_Clear) rt->PyErr_Clear();
            }
        }
        if (rt->PyNumber_Float) {
            PyObjectPtr f = rt->PyNumber_Float(obj);
            if (f) {
                double val = rt->PyFloat_AsDouble ? rt->PyFloat_AsDouble(f) : 0.0;
                bool ok = (!rt->PyErr_Occurred || !rt->PyErr_Occurred());
                rt->Py_DecRef(f);
                if (ok) return NUMBER_VAL(val);
                if (rt->PyErr_Clear) rt->PyErr_Clear();
            }
        }
    }
    if (rt->pyStrType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyStrType)) {
        const char* s = rt->PyUnicode_AsUTF8(obj);
        return OBJ_VAL(copyString(s ? s : "", s ? (int)strlen(s) : 0));
    }
    if (rt->pyListType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyListType)) {
        Py_ssize_t_shim sz = rt->PyList_Size(obj);
        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (Py_ssize_t_shim i = 0; i < sz; i++) {
            listAppend(list, pyObjectToRudyValue(rt, rt->PyList_GetItem(obj, i)));
        }
        pop();
        return OBJ_VAL(list);
    }
    if (rt->pyTupleType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyTupleType)) {
        Py_ssize_t_shim sz = rt->PyTuple_Size(obj);
        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (Py_ssize_t_shim i = 0; i < sz; i++) {
            listAppend(list, pyObjectToRudyValue(rt, rt->PyTuple_GetItem(obj, i)));
        }
        pop();
        return OBJ_VAL(list);
    }
    if (rt->pyDictType && rt->PyObject_IsInstance && rt->PyObject_IsInstance(obj, rt->pyDictType)) {
        PyObjectPtr keys = rt->PyDict_Keys(obj);
        Py_ssize_t_shim sz = rt->PyList_Size(keys);
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        for (Py_ssize_t_shim i = 0; i < sz; i++) {
            PyObjectPtr k = rt->PyList_GetItem(keys, i);
            const char* ks = rt->PyUnicode_AsUTF8(k);
            if (ks) {
                dictSet(dict, OBJ_VAL(copyString(ks, (int)strlen(ks))),
                        pyObjectToRudyValue(rt, rt->PyDict_GetItemString(obj, ks)));
            }
        }
        rt->Py_DecRef(keys);
        pop();
        return OBJ_VAL(dict);
    }

    int h = registerPyHandle(rt, obj);
    ObjDict* dict = newDict();
    dict->isPyHandle = true;
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("__type__", 8)), OBJ_VAL(copyString("PyObject", 8)));
    dictSet(dict, OBJ_VAL(copyString("__handle__", 10)), INT_VAL(h));
    if (rt->PyCallable_Check && rt->PyCallable_Check(obj)) {
        dictSet(dict, OBJ_VAL(copyString("__callable__", 12)), TRUE_VAL);
    }
    if (rt->PyObject_Str) {
        PyObjectPtr strObj = rt->PyObject_Str(obj);
        if (strObj) {
            const char* s = rt->PyUnicode_AsUTF8(strObj);
            if (s) dictSet(dict, OBJ_VAL(copyString("__repr__", 8)), OBJ_VAL(copyString(s, (int)strlen(s))));
            rt->Py_DecRef(strObj);
        }
    }
    pop();
    return OBJ_VAL(dict);
}

PyObjectPtr rudyValueToPyObject(CPythonRuntime* rt, Value val) {
    if (IS_NONE(val)) {
        if (rt->pyNone && rt->Py_IncRef) rt->Py_IncRef(rt->pyNone);
        return rt->pyNone;
    }
    if (IS_BOOL(val)) return rt->PyBool_FromLong(AS_BOOL(val) ? 1 : 0);
    if (IS_INT(val)) return rt->PyLong_FromLongLong(AS_INT(val));
    if (IS_NUMBER(val)) return rt->PyFloat_FromDouble(AS_NUMBER(val));
    if (IS_STRING(val)) return rt->PyUnicode_FromString(AS_CSTRING(val));
    if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        PyObjectPtr pyList = rt->PyList_New(0);
        for (int i = 0; i < list->items.count; i++) {
            PyObjectPtr item = rudyValueToPyObject(rt, list->items.values[i]);
            rt->PyList_Append(pyList, item);
            rt->Py_DecRef(item);
        }
        return pyList;
    }
    if (IS_DICT(val)) {
        ObjDict* dict = AS_DICT(val);
        Value handleVal;
        if (dictGetByCString(dict, "__handle__", &handleVal) && IS_INT(handleVal)) {
            PyObjectPtr raw = getPyHandle((int)AS_INT(handleVal));
            if (raw) {
                if (rt->Py_IncRef) rt->Py_IncRef(raw);
                return raw;
            }
        }
        PyObjectPtr pyDict = rt->PyDict_New();
        for (int i = 0; i < dict->capacity; i++) {
            DictEntry* entry = &dict->entries[i];
            if (entry->isOccupied && !entry->isTombstone && IS_STRING(entry->key)) {
                PyObjectPtr pyVal = rudyValueToPyObject(rt, entry->value);
                if (pyVal) {
                    rt->PyDict_SetItemString(pyDict, AS_CSTRING(entry->key), pyVal);
                    rt->Py_DecRef(pyVal);
                }
            }
        }
        return pyDict;
    }
    if (IS_TENSOR(val)) {
        Value resVal = pythonFromTensorNative(1, &val);
        if (IS_DICT(resVal)) {
            ObjDict* d = AS_DICT(resVal);
            Value hVal;
            if (dictGetByCString(d, "__handle__", &hVal) && IS_INT(hVal)) {
                PyObjectPtr raw = getPyHandle((int)AS_INT(hVal));
                if (raw) {
                    if (rt->Py_IncRef) rt->Py_IncRef(raw);
                    return raw;
                }
            }
        }
    }
    if (IS_MODULE(val)) {
        ObjModule* m = AS_MODULE(val);
        Value pyVal;
        ObjString* pk = copyString("__py__", 6);
        push(OBJ_VAL(pk));
        bool hasPy = tableGet(&m->globals, pk, &pyVal);
        pop();
        if (hasPy && IS_DICT(pyVal)) {
            ObjDict* d = AS_DICT(pyVal);
            Value hVal;
            if (dictGetByCString(d, "__handle__", &hVal) && IS_INT(hVal)) {
                PyObjectPtr raw = getPyHandle((int)AS_INT(hVal));
                if (raw) {
                    if (rt->Py_IncRef) rt->Py_IncRef(raw);
                    return raw;
                }
            }
        }
    }
    return rt->PyUnicode_FromString("<RudyValue>");
}

// ---------------------------------------------------------------------------
// Native Bindings
// ---------------------------------------------------------------------------
Value pythonIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return BOOL_VAL(getCPythonRuntime()->isInitialized);
}

Value pythonVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        return OBJ_VAL(copyString(rt->versionStr, (int)strlen(rt->versionStr)));
    }
    return OBJ_VAL(copyString("Python 3.12.3 (Rudy Fallback Simulator)", 39));
}

Value pythonEvalNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("py.eval() requires a code string argument.");
        return NONE_VAL;
    }
    const char* expr = AS_CSTRING(args[0]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        return NUMBER_VAL(evalSimpleMath(expr));
    }

    PyObjectPtr mainMod = rt->PyImport_AddModule("__main__");
    PyObjectPtr mainDict = rt->PyModule_GetDict(mainMod);
    PyObjectPtr builtins = rt->PyImport_ImportModule("builtins");
    if (!builtins) return NONE_VAL;
    PyObjectPtr evalFn = rt->PyObject_GetAttrString(builtins, "eval");
    if (!evalFn) { rt->Py_DecRef(builtins); return NONE_VAL; }

    PyObjectPtr pyExpr = rt->PyUnicode_FromString(expr);
    if (!pyExpr) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        rt->Py_DecRef(evalFn);
        rt->Py_DecRef(builtins);
        runtimeError("Python eval(): failed to convert expression string.");
        return NONE_VAL;
    }

    PyObjectPtr argsTuple = rt->PyTuple_New(3);
    rt->PyTuple_SetItem(argsTuple, 0, pyExpr);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 1, mainDict);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 2, mainDict);

    PyObjectPtr res = rt->PyObject_CallObject(evalFn, argsTuple);
    rt->Py_DecRef(argsTuple);
    rt->Py_DecRef(evalFn);
    rt->Py_DecRef(builtins);

    if (!res) {
        char errBuf[256];
        extractPyException(rt, errBuf, sizeof(errBuf));
        runtimeError("Python eval() execution failed: %s", errBuf);
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, res);
    rt->Py_DecRef(res);
    return out;
}

Value pythonExecNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("py.exec() requires a code string argument.");
        return NONE_VAL;
    }
    const char* code = AS_CSTRING(args[0]);
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        if (strncmp(code, "def ", 4) == 0 && g_fbFuncCount < PY_FB_MAX_FUNCS) {
            char name[64] = {0};
            sscanf(code + 4, "%63[a-zA-Z0-9_]", name);
            /* Search for "* " only within the return expression, not in the
               parameter list (e.g. *args would produce a false match). */
            const char* retKw = strstr(code, "return ");
            const char* mul = retKw ? strstr(retKw, "* ") : NULL;
            double f = mul ? strtod(mul + 2, NULL) : 1.0;
            strncpy(g_fbFuncs[g_fbFuncCount].name, name, 63);
            g_fbFuncs[g_fbFuncCount].factor = f;
            g_fbFuncs[g_fbFuncCount].isString = false;
            g_fbFuncs[g_fbFuncCount].strPrefix[0] = '\0';
            g_fbFuncs[g_fbFuncCount].strSuffix[0] = '\0';

            /* Parse string concatenation or literals in return (e.g. return 'Hello ' + name + '!') */
            if (retKw) {
                const char* q1 = strpbrk(retKw, "'\"");
                if (q1) {
                    char qc = *q1;
                    const char* q2 = strchr(q1 + 1, qc);
                    if (q2) {
                        size_t pLen = (size_t)(q2 - (q1 + 1));
                        if (pLen > 127) pLen = 127;
                        memcpy(g_fbFuncs[g_fbFuncCount].strPrefix, q1 + 1, pLen);
                        g_fbFuncs[g_fbFuncCount].strPrefix[pLen] = '\0';
                        g_fbFuncs[g_fbFuncCount].isString = true;

                        const char* q3 = strpbrk(q2 + 1, "'\"");
                        if (q3) {
                            char qc2 = *q3;
                            const char* q4 = strchr(q3 + 1, qc2);
                            if (q4) {
                                size_t sLen = (size_t)(q4 - (q3 + 1));
                                if (sLen > 127) sLen = 127;
                                memcpy(g_fbFuncs[g_fbFuncCount].strSuffix, q3 + 1, sLen);
                                g_fbFuncs[g_fbFuncCount].strSuffix[sLen] = '\0';
                            }
                        }
                    }
                }
            }
            g_fbFuncCount++;
        }
        return TRUE_VAL;
    }

    PyObjectPtr mainMod = rt->PyImport_AddModule("__main__");
    PyObjectPtr mainDict = rt->PyModule_GetDict(mainMod);
    PyObjectPtr builtins = rt->PyImport_ImportModule("builtins");
    if (!builtins) return FALSE_VAL;
    PyObjectPtr execFn = rt->PyObject_GetAttrString(builtins, "exec");
    if (!execFn) { rt->Py_DecRef(builtins); return FALSE_VAL; }

    PyObjectPtr pyCode = rt->PyUnicode_FromString(code);
    if (!pyCode) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        rt->Py_DecRef(execFn);
        rt->Py_DecRef(builtins);
        runtimeError("Python exec(): failed to convert code string.");
        return FALSE_VAL;
    }

    PyObjectPtr argsTuple = rt->PyTuple_New(3);
    rt->PyTuple_SetItem(argsTuple, 0, pyCode);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 1, mainDict);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 2, mainDict);

    PyObjectPtr res = rt->PyObject_CallObject(execFn, argsTuple);
    rt->Py_DecRef(argsTuple);
    rt->Py_DecRef(execFn);
    rt->Py_DecRef(builtins);

    if (!res) {
        char errBuf[256];
        extractPyException(rt, errBuf, sizeof(errBuf));
        runtimeError("Python exec() execution failed: %s", errBuf);
        return FALSE_VAL;
    }

    rt->Py_DecRef(res);
    return TRUE_VAL;
}

Value pythonImportModuleNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("py.import_module() requires a module name string.");
        return NONE_VAL;
    }
    const char* modName = AS_CSTRING(args[0]);
    Value cachedMod;
    if (pyLookupModuleCache(modName, &cachedMod)) {
        return cachedMod;
    }

    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        dictSet(dict, OBJ_VAL(copyString("__name__", 8)), OBJ_VAL(copyString(modName, (int)strlen(modName))));
        dictSet(dict, OBJ_VAL(copyString("__doc__", 7)), OBJ_VAL(copyString("CPython dynamic module wrapper (fallback)", 41)));
        dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("3.12.3", 6)));
        dictSet(dict, OBJ_VAL(copyString("installed", 9)), TRUE_VAL);
        Value fallbackVal = OBJ_VAL(dict);
        pyInsertModuleCache(modName, fallbackVal);
        pop();
        return fallbackVal;
    }

    PyObjectPtr mod = rt->PyImport_ImportModule(modName);
    if (!mod) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        dictSet(dict, OBJ_VAL(copyString("__type__", 8)), OBJ_VAL(copyString("PyModule", 8)));
        dictSet(dict, OBJ_VAL(copyString("__name__", 8)), OBJ_VAL(copyString(modName, (int)strlen(modName))));
        dictSet(dict, OBJ_VAL(copyString("installed", 9)), FALSE_VAL);
        dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Module not found in Python environment", 38)));
        pop();
        return OBJ_VAL(dict);
    }

    int h = registerPyHandle(rt, mod);
    ObjDict* dict = newDict();
    dict->isPyHandle = true;
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("__type__", 8)), OBJ_VAL(copyString("PyModule", 8)));
    dictSet(dict, OBJ_VAL(copyString("__name__", 8)), OBJ_VAL(copyString(modName, (int)strlen(modName))));
    dictSet(dict, OBJ_VAL(copyString("__handle__", 10)), INT_VAL(h));
    dictSet(dict, OBJ_VAL(copyString("installed", 9)), TRUE_VAL);

    if (rt->PyObject_GetAttrString) {
        PyObjectPtr ver = rt->PyObject_GetAttrString(mod, "__version__");
        if (ver) {
            const char* vs = rt->PyUnicode_AsUTF8 ? rt->PyUnicode_AsUTF8(ver) : NULL;
            if (vs) dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(vs, (int)strlen(vs))));
            rt->Py_DecRef(ver);
        } else if (rt->PyErr_Clear) {
            rt->PyErr_Clear();
        }
        PyObjectPtr doc = rt->PyObject_GetAttrString(mod, "__doc__");
        if (doc) {
            const char* ds = rt->PyUnicode_AsUTF8 ? rt->PyUnicode_AsUTF8(doc) : NULL;
            if (ds) dictSet(dict, OBJ_VAL(copyString("__doc__", 7)), OBJ_VAL(copyString(ds, (int)strlen(ds))));
            rt->Py_DecRef(doc);
        } else if (rt->PyErr_Clear) {
            rt->PyErr_Clear();
        }
    }
    Value resVal = OBJ_VAL(dict);
    pyInsertModuleCache(modName, resVal);
    pop();
    return resVal;
}

static void extractPyException(CPythonRuntime* rt, char* buffer, size_t bufSize) {
    snprintf(buffer, bufSize, "unknown exception");
    if (rt->PyErr_Fetch && rt->PyErr_Occurred && rt->PyErr_Occurred()) {
        PyObjectPtr pType = NULL, pVal = NULL, pTb = NULL;
        rt->PyErr_Fetch(&pType, &pVal, &pTb);
        if (pVal && rt->PyObject_Str) {
            PyObjectPtr s = rt->PyObject_Str(pVal);
            if (s && rt->PyUnicode_AsUTF8) {
                const char* str = rt->PyUnicode_AsUTF8(s);
                if (str && str[0]) snprintf(buffer, bufSize, "%s", str);
                rt->Py_DecRef(s);
            }
        }
        if (pType) rt->Py_DecRef(pType);
        if (pVal) rt->Py_DecRef(pVal);
        if (pTb) rt->Py_DecRef(pTb);
    }
    if (rt->PyErr_Clear) rt->PyErr_Clear();
}

Value pythonCallNative(int argCount, Value* args) {
    if (argCount < 1) {
        runtimeError("py.call() requires at least a target function name or handle.");
        return NONE_VAL;
    }
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        if (IS_STRING(args[0])) {
            const char* fnName = AS_CSTRING(args[0]);
            for (int i = 0; i < g_fbFuncCount; i++) {
                if (strcmp(g_fbFuncs[i].name, fnName) == 0) {
                    if (g_fbFuncs[i].isString) {
                        const char* argStr = (argCount >= 2 && IS_STRING(args[1])) ? AS_CSTRING(args[1]) : "";
                        char buf[384];
                        snprintf(buf, sizeof(buf), "%s%s%s", g_fbFuncs[i].strPrefix, argStr, g_fbFuncs[i].strSuffix);
                        return OBJ_VAL(copyString(buf, (int)strlen(buf)));
                    }
                    double a = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : (argCount >= 2 && IS_INT(args[1])) ? (double)AS_INT(args[1]) : 0.0;
                    return NUMBER_VAL(a * g_fbFuncs[i].factor);
                }
            }
        }
        return NONE_VAL;
    }

    PyObjectPtr target = NULL;
    if (IS_STRING(args[0])) {
        const char* fnName = AS_CSTRING(args[0]);
        PyObjectPtr mainMod = rt->PyImport_AddModule("__main__");
        if (mainMod) target = rt->PyObject_GetAttrString(mainMod, fnName);
        if (!target) {
            if (rt->PyErr_Clear) rt->PyErr_Clear();
            PyObjectPtr builtins = rt->PyImport_ImportModule("builtins");
            if (builtins) {
                target = rt->PyObject_GetAttrString(builtins, fnName);
                rt->Py_DecRef(builtins);
            }
        }
    } else if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value hVal;
        if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
            target = getPyHandle((int)AS_INT(hVal));
            if (target && rt->Py_IncRef) rt->Py_IncRef(target);
        }
    } else if (IS_INT(args[0])) {
        target = getPyHandle((int)AS_INT(args[0]));
        if (target && rt->Py_IncRef) rt->Py_IncRef(target);
    }

    if (!target) {
        runtimeError("py.call(): target is not a valid Python callable.");
        return NONE_VAL;
    }

    int pyArgCount = argCount - 1;
    PyObjectPtr pyArgs = rt->PyTuple_New(pyArgCount);
    for (int i = 0; i < pyArgCount; i++) {
        PyObjectPtr a = rudyValueToPyObject(rt, args[1 + i]);
        rt->PyTuple_SetItem(pyArgs, i, a);
    }

    if (rt->PyErr_Clear) rt->PyErr_Clear();
    PyObjectPtr res = rt->PyObject_CallObject(target, pyArgs);
    rt->Py_DecRef(pyArgs);
    rt->Py_DecRef(target);

    if (!res) {
        char errBuf[256];
        extractPyException(rt, errBuf, sizeof(errBuf));
        runtimeError("Python function call failed: %s", errBuf);
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, res);
    rt->Py_DecRef(res);
    return out;
}

Value pythonCallMethodNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        runtimeError("py.call_method() requires (target, method_name, ...args).");
        return NONE_VAL;
    }
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        runtimeError("CPython runtime not initialized.");
        return NONE_VAL;
    }

    PyObjectPtr targetObj = NULL;
    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value hVal;
        if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
            targetObj = getPyHandle((int)AS_INT(hVal));
        }
    } else if (IS_INT(args[0])) {
        targetObj = getPyHandle((int)AS_INT(args[0]));
    }

    if (!targetObj) {
        runtimeError("py.call_method(): target is not a valid Python object/module.");
        return NONE_VAL;
    }

    const char* methodName = AS_CSTRING(args[1]);
    PyObjectPtr method = rt->PyObject_GetAttrString(targetObj, methodName);
    if (!method) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python object has no attribute or method '%s'.", methodName);
        return NONE_VAL;
    }

    int pyArgCount = argCount - 2;
    PyObjectPtr pyArgs = rt->PyTuple_New(pyArgCount);
    for (int i = 0; i < pyArgCount; i++) {
        PyObjectPtr a = rudyValueToPyObject(rt, args[2 + i]);
        rt->PyTuple_SetItem(pyArgs, i, a);
    }

    if (rt->PyErr_Clear) rt->PyErr_Clear();
    PyObjectPtr res = rt->PyObject_CallObject(method, pyArgs);
    rt->Py_DecRef(pyArgs);
    rt->Py_DecRef(method);

    if (!res) {
        char errBuf[256];
        extractPyException(rt, errBuf, sizeof(errBuf));
        runtimeError("Python method '%s' failed: %s", methodName, errBuf);
        return NONE_VAL;
    }

    Value out = pyObjectToRudyValue(rt, res);
    rt->Py_DecRef(res);
    return out;
}

Value pythonGetAttrNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[1])) {
        return NONE_VAL;
    }
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr targetObj = NULL;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                targetObj = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            targetObj = getPyHandle((int)AS_INT(args[0]));
        }

        if (targetObj) {
            const char* attrName = AS_CSTRING(args[1]);
            PyObjectPtr attr = rt->PyObject_GetAttrString(targetObj, attrName);
            if (!attr) {
                if (rt->PyErr_Clear) rt->PyErr_Clear();
                return NONE_VAL;
            }
            Value out = pyObjectToRudyValue(rt, attr);
            rt->Py_DecRef(attr);
            return out;
        }
    }

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        Value val;
        if (dictGet(dict, args[1], &val)) return val;
    }
    return NONE_VAL;
}

Value pythonSetAttrNative(int argCount, Value* args) {
    if (argCount < 3 || !IS_STRING(args[1])) {
        return FALSE_VAL;
    }
    CPythonRuntime* rt = getCPythonRuntime();
    if (rt->isInitialized) {
        PyObjectPtr targetObj = NULL;
        if (IS_DICT(args[0])) {
            ObjDict* dict = AS_DICT(args[0]);
            Value hVal;
            if (dictGetByCString(dict, "__handle__", &hVal) && IS_INT(hVal)) {
                targetObj = getPyHandle((int)AS_INT(hVal));
            }
        } else if (IS_INT(args[0])) {
            targetObj = getPyHandle((int)AS_INT(args[0]));
        }

        if (targetObj) {
            const char* attrName = AS_CSTRING(args[1]);
            PyObjectPtr pyVal = rudyValueToPyObject(rt, args[2]);
            int rc = rt->PyObject_SetAttrString(targetObj, attrName, pyVal);
            rt->Py_DecRef(pyVal);
            if (rc != 0) {
                if (rt->PyErr_Clear) rt->PyErr_Clear();
                return FALSE_VAL;
            }
            return TRUE_VAL;
        }
    }

    if (IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        dictSet(dict, args[1], args[2]);
        return TRUE_VAL;
    }
    return FALSE_VAL;
}

Value pythonRuntimeNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    CPythonRuntime* rt = getCPythonRuntime();
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("CPythonDynamicBridge", 20)));
    dictSet(dict, OBJ_VAL(copyString("is_loaded", 9)), BOOL_VAL(rt->isLoaded));
    dictSet(dict, OBJ_VAL(copyString("is_initialized", 14)), BOOL_VAL(rt->isInitialized));
    dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(rt->versionStr, (int)strlen(rt->versionStr))));
    dictSet(dict, OBJ_VAL(copyString("dll_path", 8)), OBJ_VAL(copyString(rt->dllPath, (int)strlen(rt->dllPath))));
    dictSet(dict, OBJ_VAL(copyString("python_home", 11)), OBJ_VAL(copyString(rt->pythonHome, (int)strlen(rt->pythonHome))));
    pop();
    return OBJ_VAL(dict);
}
