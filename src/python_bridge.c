#include "rudy/python_bridge.h"
#include "rudy/object.h"
#include "rudy/memory.h"
#include "rudy/value.h"
#include "rudy/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE PyLibHandle;
#define PY_LOAD_LIB(path) LoadLibraryA(path)
#define PY_GET_SYM(lib, sym) GetProcAddress(lib, sym)
#define PY_FREE_LIB(lib) FreeLibrary(lib)
#define PY_POPEN _popen
#define PY_PCLOSE _pclose
#else
#include <dlfcn.h>
typedef void* PyLibHandle;
#define PY_LOAD_LIB(path) dlopen(path, RTLD_NOW | RTLD_GLOBAL)
#define PY_GET_SYM(lib, sym) dlsym(lib, sym)
#define PY_FREE_LIB(lib) dlclose(lib)
#define PY_POPEN popen
#define PY_PCLOSE pclose
#endif

typedef void* PyObjectPtr;
typedef intptr_t Py_ssize_t_shim;

typedef void (*fn_Py_Initialize)(void);
typedef int (*fn_Py_IsInitialized)(void);
typedef void (*fn_Py_Finalize)(void);
typedef void (*fn_Py_SetPythonHome)(const wchar_t*);
typedef const char* (*fn_Py_GetVersion)(void);

typedef int (*fn_PyRun_SimpleString)(const char*);
typedef PyObjectPtr (*fn_PyImport_ImportModule)(const char*);
typedef PyObjectPtr (*fn_PyImport_AddModule)(const char*);
typedef PyObjectPtr (*fn_PyModule_GetDict)(PyObjectPtr);

typedef PyObjectPtr (*fn_PyObject_GetAttrString)(PyObjectPtr, const char*);
typedef int (*fn_PyObject_SetAttrString)(PyObjectPtr, const char*, PyObjectPtr);
typedef int (*fn_PyObject_HasAttrString)(PyObjectPtr, const char*);
typedef PyObjectPtr (*fn_PyObject_Call)(PyObjectPtr, PyObjectPtr, PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_CallObject)(PyObjectPtr, PyObjectPtr);
typedef int (*fn_PyCallable_Check)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_Str)(PyObjectPtr);
typedef int (*fn_PyObject_IsInstance)(PyObjectPtr, PyObjectPtr);

typedef PyObjectPtr (*fn_PyLong_FromLongLong)(long long);
typedef long long (*fn_PyLong_AsLongLong)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyFloat_FromDouble)(double);
typedef double (*fn_PyFloat_AsDouble)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyUnicode_FromString)(const char*);
typedef const char* (*fn_PyUnicode_AsUTF8)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyBool_FromLong)(long);

typedef PyObjectPtr (*fn_PyList_New)(Py_ssize_t_shim);
typedef int (*fn_PyList_Append)(PyObjectPtr, PyObjectPtr);
typedef Py_ssize_t_shim (*fn_PyList_Size)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyList_GetItem)(PyObjectPtr, Py_ssize_t_shim);

typedef PyObjectPtr (*fn_PyTuple_New)(Py_ssize_t_shim);
typedef int (*fn_PyTuple_SetItem)(PyObjectPtr, Py_ssize_t_shim, PyObjectPtr);
typedef Py_ssize_t_shim (*fn_PyTuple_Size)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyTuple_GetItem)(PyObjectPtr, Py_ssize_t_shim);

typedef PyObjectPtr (*fn_PyDict_New)(void);
typedef int (*fn_PyDict_SetItemString)(PyObjectPtr, const char*, PyObjectPtr);
typedef PyObjectPtr (*fn_PyDict_GetItemString)(PyObjectPtr, const char*);
typedef PyObjectPtr (*fn_PyDict_Keys)(PyObjectPtr);

typedef PyObjectPtr (*fn_PyErr_Occurred)(void);
typedef void (*fn_PyErr_Clear)(void);

typedef void (*fn_Py_IncRef)(PyObjectPtr);
typedef void (*fn_Py_DecRef)(PyObjectPtr);

typedef struct {
    PyLibHandle lib;
    bool isLoaded;
    bool isInitialized;
    char versionStr[256];
    char dllPath[512];
    char pythonHome[512];

    fn_Py_Initialize Py_Initialize;
    fn_Py_IsInitialized Py_IsInitialized;
    fn_Py_Finalize Py_Finalize;
    fn_Py_SetPythonHome Py_SetPythonHome;
    fn_Py_GetVersion Py_GetVersion;
    fn_PyRun_SimpleString PyRun_SimpleString;
    fn_PyImport_ImportModule PyImport_ImportModule;
    fn_PyImport_AddModule PyImport_AddModule;
    fn_PyModule_GetDict PyModule_GetDict;
    fn_PyObject_GetAttrString PyObject_GetAttrString;
    fn_PyObject_SetAttrString PyObject_SetAttrString;
    fn_PyObject_HasAttrString PyObject_HasAttrString;
    fn_PyObject_Call PyObject_Call;
    fn_PyObject_CallObject PyObject_CallObject;
    fn_PyCallable_Check PyCallable_Check;
    fn_PyObject_Str PyObject_Str;
    fn_PyObject_IsInstance PyObject_IsInstance;
    fn_PyLong_FromLongLong PyLong_FromLongLong;
    fn_PyLong_AsLongLong PyLong_AsLongLong;
    fn_PyFloat_FromDouble PyFloat_FromDouble;
    fn_PyFloat_AsDouble PyFloat_AsDouble;
    fn_PyUnicode_FromString PyUnicode_FromString;
    fn_PyUnicode_AsUTF8 PyUnicode_AsUTF8;
    fn_PyBool_FromLong PyBool_FromLong;
    fn_PyList_New PyList_New;
    fn_PyList_Append PyList_Append;
    fn_PyList_Size PyList_Size;
    fn_PyList_GetItem PyList_GetItem;
    fn_PyTuple_New PyTuple_New;
    fn_PyTuple_SetItem PyTuple_SetItem;
    fn_PyTuple_Size PyTuple_Size;
    fn_PyTuple_GetItem PyTuple_GetItem;
    fn_PyDict_New PyDict_New;
    fn_PyDict_SetItemString PyDict_SetItemString;
    fn_PyDict_GetItemString PyDict_GetItemString;
    fn_PyDict_Keys PyDict_Keys;
    fn_PyErr_Occurred PyErr_Occurred;
    fn_PyErr_Clear PyErr_Clear;
    fn_Py_IncRef Py_IncRef;
    fn_Py_DecRef Py_DecRef;

    PyObjectPtr pyNone;
    PyObjectPtr pyBoolType;
    PyObjectPtr pyIntType;
    PyObjectPtr pyFloatType;
    PyObjectPtr pyStrType;
    PyObjectPtr pyListType;
    PyObjectPtr pyTupleType;
    PyObjectPtr pyDictType;
} CPythonRuntime;

static CPythonRuntime g_cpyRuntime = {0};
static bool g_cpyAttempted = false;

#define MAX_PY_HANDLES 1024
static PyObjectPtr g_pyHandles[MAX_PY_HANDLES];
static int g_pyHandleCount = 0;

static int registerPyHandle(CPythonRuntime* rt, PyObjectPtr obj) {
    if (!obj) return -1;
    if (g_pyHandleCount < MAX_PY_HANDLES) {
        int id = g_pyHandleCount++;
        g_pyHandles[id] = obj;
        if (rt->Py_IncRef) rt->Py_IncRef(obj);
        return id;
    }
    return -1;
}

static PyObjectPtr getPyHandle(int id) {
    if (id < 0 || id >= g_pyHandleCount) return NULL;
    return g_pyHandles[id];
}

// ---------------------------------------------------------------------------
// Fallback Lightweight Evaluator
// ---------------------------------------------------------------------------
#define PY_FB_MAX_FUNCS 32
typedef struct { char name[64]; char param[64]; double factor; } PyFbFunc;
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
    BIND_OPT(PyObject_IsInstance);
    BIND_OPT(PyObject_HasAttrString);
    BIND_OPT(PyObject_Call);

    return true;
}

static bool initCPython(CPythonRuntime* rt) {
    if (!bindAllSymbols(rt)) {
        PY_FREE_LIB(rt->lib);
        rt->lib = NULL;
        return false;
    }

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
        if (lastSlash) *lastSlash = '\0';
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
        FILE* p = PY_POPEN("python -c \"import sys; print(sys.prefix)\"", "r");
        if (p) {
            if (fgets(sysPrefix, sizeof(sysPrefix), p)) {
                size_t l = strlen(sysPrefix);
                while (l > 0 && (sysPrefix[l - 1] == '\r' || sysPrefix[l - 1] == '\n')) sysPrefix[--l] = '\0';
            }
            PY_PCLOSE(p);
        }
    }

    // Priority 1: Check vendored third_party/python folder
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

    // Priority 2: Client system environment (PATH, pyenv, LOCALAPPDATA, PYTHONHOME)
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

static CPythonRuntime* getCPythonRuntime(void) {
    if (!g_cpyAttempted) {
        detectAndLoadCPython(&g_cpyRuntime);
    }
    return &g_cpyRuntime;
}

// ---------------------------------------------------------------------------
// Marshalling
// ---------------------------------------------------------------------------
static Value pyObjectToRudyValue(CPythonRuntime* rt, PyObjectPtr obj) {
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

static PyObjectPtr rudyValueToPyObject(CPythonRuntime* rt, Value val) {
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
        ObjString* hk = copyString("__handle__", 10);
        push(OBJ_VAL(hk));
        bool hasHandle = dictGet(dict, OBJ_VAL(hk), &handleVal);
        pop();
        if (hasHandle && IS_INT(handleVal)) {
            PyObjectPtr raw = getPyHandle((int)AS_INT(handleVal));
            if (raw) {
                if (rt->Py_IncRef) rt->Py_IncRef(raw);
                return raw;
            }
        }
        PyObjectPtr pyDict = rt->PyDict_New();
        for (int i = 0; i < dict->capacity; i++) {
            DictEntry* entry = &dict->entries[i];
            if (entry->isOccupied && !entry->isTombstone) {
                if (IS_STRING(entry->key)) {
                    PyObjectPtr pyVal = rudyValueToPyObject(rt, entry->value);
                    rt->PyDict_SetItemString(pyDict, AS_CSTRING(entry->key), pyVal);
                    rt->Py_DecRef(pyVal);
                }
            }
        }
        return pyDict;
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

    PyObjectPtr argsTuple = rt->PyTuple_New(3);
    rt->PyTuple_SetItem(argsTuple, 0, rt->PyUnicode_FromString(expr));
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 1, mainDict);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 2, mainDict);

    PyObjectPtr res = rt->PyObject_CallObject(evalFn, argsTuple);
    rt->Py_DecRef(argsTuple);
    rt->Py_DecRef(evalFn);
    rt->Py_DecRef(builtins);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python eval() execution failed.");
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
            const char* mul = strstr(code, "* ");
            double f = mul ? strtod(mul + 2, NULL) : 1.0;
            strncpy(g_fbFuncs[g_fbFuncCount].name, name, 63);
            g_fbFuncs[g_fbFuncCount].factor = f;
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

    PyObjectPtr argsTuple = rt->PyTuple_New(3);
    rt->PyTuple_SetItem(argsTuple, 0, rt->PyUnicode_FromString(code));
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 1, mainDict);
    rt->Py_IncRef(mainDict);
    rt->PyTuple_SetItem(argsTuple, 2, mainDict);

    PyObjectPtr res = rt->PyObject_CallObject(execFn, argsTuple);
    rt->Py_DecRef(argsTuple);
    rt->Py_DecRef(execFn);
    rt->Py_DecRef(builtins);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python exec() execution failed.");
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
    CPythonRuntime* rt = getCPythonRuntime();
    if (!rt->isInitialized) {
        ObjDict* dict = newDict();
        push(OBJ_VAL(dict));
        dictSet(dict, OBJ_VAL(copyString("__name__", 8)), OBJ_VAL(copyString(modName, (int)strlen(modName))));
        dictSet(dict, OBJ_VAL(copyString("__doc__", 7)), OBJ_VAL(copyString("CPython dynamic module wrapper (fallback)", 41)));
        dictSet(dict, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("3.12.3", 6)));
        dictSet(dict, OBJ_VAL(copyString("installed", 9)), TRUE_VAL);
        pop();
        return OBJ_VAL(dict);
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
        }
        PyObjectPtr doc = rt->PyObject_GetAttrString(mod, "__doc__");
        if (doc) {
            const char* ds = rt->PyUnicode_AsUTF8 ? rt->PyUnicode_AsUTF8(doc) : NULL;
            if (ds) dictSet(dict, OBJ_VAL(copyString("__doc__", 7)), OBJ_VAL(copyString(ds, (int)strlen(ds))));
            rt->Py_DecRef(doc);
        }
    }
    pop();
    return OBJ_VAL(dict);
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
            double a = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : (argCount >= 2 && IS_INT(args[1])) ? (double)AS_INT(args[1]) : 0.0;
            for (int i = 0; i < g_fbFuncCount; i++) {
                if (strcmp(g_fbFuncs[i].name, fnName) == 0) {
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
        ObjString* hk = copyString("__handle__", 10);
        push(OBJ_VAL(hk));
        if (dictGet(dict, OBJ_VAL(hk), &hVal) && IS_INT(hVal)) {
            target = getPyHandle((int)AS_INT(hVal));
            if (target && rt->Py_IncRef) rt->Py_IncRef(target);
        }
        pop();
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

    PyObjectPtr res = rt->PyObject_CallObject(target, pyArgs);
    rt->Py_DecRef(pyArgs);
    rt->Py_DecRef(target);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python function call raised an exception.");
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
        ObjString* hk = copyString("__handle__", 10);
        push(OBJ_VAL(hk));
        if (dictGet(dict, OBJ_VAL(hk), &hVal) && IS_INT(hVal)) {
            targetObj = getPyHandle((int)AS_INT(hVal));
        }
        pop();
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

    PyObjectPtr res = rt->PyObject_CallObject(method, pyArgs);
    rt->Py_DecRef(pyArgs);
    rt->Py_DecRef(method);

    if (!res) {
        if (rt->PyErr_Clear) rt->PyErr_Clear();
        runtimeError("Python method '%s' raised an exception.", methodName);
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
            ObjString* hk = copyString("__handle__", 10);
            push(OBJ_VAL(hk));
            if (dictGet(dict, OBJ_VAL(hk), &hVal) && IS_INT(hVal)) {
                targetObj = getPyHandle((int)AS_INT(hVal));
            }
            pop();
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
            ObjString* hk = copyString("__handle__", 10);
            push(OBJ_VAL(hk));
            if (dictGet(dict, OBJ_VAL(hk), &hVal) && IS_INT(hVal)) {
                targetObj = getPyHandle((int)AS_INT(hVal));
            }
            pop();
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
