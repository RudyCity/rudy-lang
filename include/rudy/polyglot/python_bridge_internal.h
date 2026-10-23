#ifndef RUDY_PYTHON_BRIDGE_INTERNAL_H
#define RUDY_PYTHON_BRIDGE_INTERNAL_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/polyglot/python_bridge.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE PyLibHandle;
#define PY_LOAD_LIB(path) LoadLibraryA(path)
#define PY_GET_SYM(lib, name) GetProcAddress(lib, name)
#define PY_CLOSE_LIB(lib) FreeLibrary(lib)
#define PY_FREE_LIB(lib) FreeLibrary(lib)
#define PY_POPEN _popen
#define PY_PCLOSE _pclose
#else
#include <dlfcn.h>
typedef void* PyLibHandle;
#define PY_LOAD_LIB(path) dlopen(path, RTLD_LAZY | RTLD_GLOBAL)
#define PY_GET_SYM(lib, name) dlsym(lib, name)
#define PY_CLOSE_LIB(lib) dlclose(lib)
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
typedef int (*fn_PyObject_IsInstance)(PyObjectPtr, PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_Repr)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_Str)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyLong_FromLongLong)(long long);
typedef long long (*fn_PyLong_AsLongLong)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyFloat_FromDouble)(double);
typedef double (*fn_PyFloat_AsDouble)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyBool_FromLong)(long);
typedef PyObjectPtr (*fn_PyUnicode_FromString)(const char*);
typedef PyObjectPtr (*fn_PyUnicode_InternFromString)(const char*);
typedef const char* (*fn_PyUnicode_AsUTF8)(PyObjectPtr);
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
typedef int (*fn_PyNumber_Check)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyNumber_Long)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyNumber_Float)(PyObjectPtr);
typedef int (*fn_PyGILState_Ensure)(void);
typedef void (*fn_PyGILState_Release)(int);
typedef Py_ssize_t_shim (*fn_PyObject_Size)(PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_GetItem)(PyObjectPtr, PyObjectPtr);
typedef int (*fn_PyObject_SetItem)(PyObjectPtr, PyObjectPtr, PyObjectPtr);
typedef int (*fn_PyObject_DelItem)(PyObjectPtr, PyObjectPtr);
typedef PyObjectPtr (*fn_PyObject_Dir)(PyObjectPtr);
typedef void (*fn_PyErr_Fetch)(PyObjectPtr*, PyObjectPtr*, PyObjectPtr*);

typedef struct {
    bool isLoaded;
    bool isInitialized;
    PyLibHandle lib;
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
    fn_PyObject_IsInstance PyObject_IsInstance;
    fn_PyObject_Repr PyObject_Repr;
    fn_PyObject_Str PyObject_Str;
    fn_PyLong_FromLongLong PyLong_FromLongLong;
    fn_PyLong_AsLongLong PyLong_AsLongLong;
    fn_PyFloat_FromDouble PyFloat_FromDouble;
    fn_PyFloat_AsDouble PyFloat_AsDouble;
    fn_PyBool_FromLong PyBool_FromLong;
    fn_PyUnicode_FromString PyUnicode_FromString;
    fn_PyUnicode_InternFromString PyUnicode_InternFromString;
    fn_PyUnicode_AsUTF8 PyUnicode_AsUTF8;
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
    fn_PyNumber_Check PyNumber_Check;
    fn_PyNumber_Long PyNumber_Long;
    fn_PyNumber_Float PyNumber_Float;
    fn_PyGILState_Ensure PyGILState_Ensure;
    fn_PyGILState_Release PyGILState_Release;
    fn_PyObject_Size PyObject_Size;
    fn_PyObject_GetItem PyObject_GetItem;
    fn_PyObject_SetItem PyObject_SetItem;
    fn_PyObject_DelItem PyObject_DelItem;
    fn_PyObject_Dir PyObject_Dir;
    fn_PyErr_Fetch PyErr_Fetch;

    PyObjectPtr pyNone;
    PyObjectPtr pyBoolType;
    PyObjectPtr pyIntType;
    PyObjectPtr pyFloatType;
    PyObjectPtr pyStrType;
    PyObjectPtr pyListType;
    PyObjectPtr pyTupleType;
    PyObjectPtr pyDictType;
} CPythonRuntime;

#define MAX_PY_HANDLES 65536
extern PyObjectPtr g_pyHandles[MAX_PY_HANDLES];
extern int g_pyHandleCount;

CPythonRuntime* getCPythonRuntime(void);
CPythonRuntime* peekCPythonRuntime(void);  /* non-loading accessor for teardown paths */
int registerPyHandle(CPythonRuntime* rt, PyObjectPtr obj);
PyObjectPtr getPyHandle(int id);
Value pyObjectToRudyValue(CPythonRuntime* rt, PyObjectPtr obj);
PyObjectPtr rudyValueToPyObject(CPythonRuntime* rt, Value val);
bool pyLookupModuleCache(const char* name, Value* outVal);
void pyInsertModuleCache(const char* name, Value val);

Value pythonGetItemNative(Value receiver, Value indexVal);
bool pythonSetItemNative(Value receiver, Value indexVal, Value value);
int64_t pythonSizeNative(Value receiver);
void pyClearModuleCache(void);
void pyResetHandles(void);
void pyResetBridge(void);
void pyMarkRoots(void);

#endif // RUDY_PYTHON_BRIDGE_INTERNAL_H
