#ifndef RUDY_EMBED_H
#define RUDY_EMBED_H

#include "rudy/common.h"
#include "rudy/runtime/vm.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline void rudy_init(void) {
    initVM();
}

static inline void rudy_free(void) {
    freeVM();
}

static inline int rudy_eval(const char* code) {
    InterpretResult result = interpret(code);
    return (result == INTERPRET_OK) ? 0 : (int)result;
}

static inline void rudy_register_fn(const char* name, NativeFn fn, int arity) {
    defineNative(name, fn, arity);
}

static inline void rudy_set_global_num(const char* name, double val) {
    tableSet(&vm.globals, copyString(name, (int)strlen(name)), FLOAT_VAL(val));
}

static inline void rudy_set_global_str(const char* name, const char* val) {
    tableSet(&vm.globals, copyString(name, (int)strlen(name)), OBJ_VAL(copyString(val, (int)strlen(val))));
}

static inline bool rudy_get_global_num(const char* name, double* outVal) {
    Value v;
    if (tableGet(&vm.globals, copyString(name, (int)strlen(name)), &v) && (IS_FLOAT(v) || IS_INT(v))) {
        *outVal = AS_NUMBER(v);
        return true;
    }
    return false;
}

#ifdef __cplusplus
}
#endif

#endif // RUDY_EMBED_H