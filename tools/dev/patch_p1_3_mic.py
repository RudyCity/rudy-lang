#!/usr/bin/env python3
"""P1-3: Generation-guarded monomorphic inline caching for method dispatch.

Edits (exact-match, idempotent, line-ending tolerant, atomic):
  include/rudy/runtime/vm.h      - MicMethodEntry + VM fields + API decls
  src/runtime/vm_core.c          - initVM zeroes the cache
  src/runtime/vm_call.c          - MIC helpers + vmInvokeMethodFast;
                                   invokeFromClass/invoke rewire;
                                   defineMethod invalidation
  src/runtime/vm_ops_oop.c       - GET method-bind via MIC; SET-class and
                                   inherit invalidation
  src/core/memory.c              - GC rooting for MIC + legacy memo/PIC
  src/stdlib/builtin_reflect.c   - setattr-on-class invalidation
  benchmarks/run.py              - register 2 new OOP benches

Legacy lastGetProp*/picTable fields stay in the VM struct (now write-free on
the rewired paths) and are GC-rooted defensively.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

edits_done = []
misses = []


def read(p):
    with open(p, "rb") as f:
        return f.read()


def write_atomic(p, data):
    tmp = p + ".patchtmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)


def sub(path, old, new, label):
    """Exact byte replace with CRLF tolerance. Idempotent via new-marker check."""
    p = os.path.join(ROOT, path)
    data = read(p)
    new_lf = new.encode("utf-8")
    new_crlf = new.replace("\n", "\r\n").encode("utf-8")
    if new_lf in data or new_crlf in data:
        edits_done.append("SKIP (already applied): %s" % label)
        return
    old_lf = old.encode("utf-8")
    if old_lf in data:
        data = data.replace(old_lf, new_lf, 1)
        write_atomic(p, data)
        edits_done.append("OK: %s" % label)
        return
    old_crlf = old.replace("\n", "\r\n").encode("utf-8")
    if old_crlf in data:
        data = data.replace(old_crlf, new_crlf, 1)
        write_atomic(p, data)
        edits_done.append("OK (crlf): %s" % label)
        return
    misses.append("%s: %s" % (path, label))


# ------------------------------------------------------------------ vm.h ----
sub(
    "include/rudy/runtime/vm.h",
    """#define PIC_CAPACITY 4

typedef struct {
    CallFrame frames[FRAMES_MAX];""",
    """#define PIC_CAPACITY 4

// P1-3: Generation-guarded monomorphic method resolution cache. Keyed by
// (class, interned method name); every class-method-table mutation bumps
// vm.methodGen so stale entries self-invalidate on their next probe.
typedef struct {
    ObjClass* klass;   // NULL = empty slot
    ObjString* name;
    Value method;      // the raw class-table value (closure or native)
    uint64_t gen;
} MicMethodEntry;

#define MIC_METHOD_CAPACITY 512 // power of two

typedef struct {
    CallFrame frames[FRAMES_MAX];""",
    "vm.h: MicMethodEntry struct",
)

sub(
    "include/rudy/runtime/vm.h",
    """    PicEntry picTable[PIC_CAPACITY];
    int picHead;""",
    """    PicEntry picTable[PIC_CAPACITY];
    int picHead;

    // P1-3: monomorphic method cache + invalidation generation
    MicMethodEntry micMethods[MIC_METHOD_CAPACITY];
    uint64_t methodGen;""",
    "vm.h: VM fields",
)

sub(
    "include/rudy/runtime/vm.h",
    """bool vmCall(ObjClosure* closure, int argCount);""",
    """bool vmCall(ObjClosure* closure, int argCount);
void vmInvalidateMethodCaches(void);
MicMethodEntry* vmMicMethodProbe(ObjClass* klass, ObjString* name);
void vmMicMethodRecord(ObjClass* klass, ObjString* name, Value method);
int vmInvokeMethodFast(ObjString* name, int argCount);""",
    "vm.h: API decls",
)

# ------------------------------------------------------------ vm_core.c ----
sub(
    "src/runtime/vm_core.c",
    """    memset(vm.picTable, 0, sizeof(vm.picTable));
    vm.picHead = 0;""",
    """    memset(vm.picTable, 0, sizeof(vm.picTable));
    vm.picHead = 0;
    memset(vm.micMethods, 0, sizeof(vm.micMethods));
    vm.methodGen = 0;""",
    "vm_core.c: initVM zeroes MIC",
)

# ------------------------------------------------------------- vm_call.c ----
sub(
    "src/runtime/vm_call.c",
    """    vm.stackTop -= totalArgs;
    push(result);
    return true;
}

bool callValue(Value callee, int argCount) {""",
    """    vm.stackTop -= totalArgs;
    push(result);
    return true;
}

// ---------------------------------------------------------------------------
// P1-3: generation-guarded monomorphic method resolution cache.
// Key: (class, interned name). All class-method-table mutations bump
// vm.methodGen (defineMethod, class attribute set, inherit, reflect setattr),
// so a cached entry is valid iff e->gen == vm.methodGen. Strings are interned;
// klass/name/method are GC-rooted in markRoots().
// ---------------------------------------------------------------------------

void vmInvalidateMethodCaches(void) {
    vm.methodGen++;
}

MicMethodEntry* vmMicMethodProbe(ObjClass* klass, ObjString* name) {
    uint32_t idx = (uint32_t)(((size_t)klass >> 4) ^ name->hash) & (MIC_METHOD_CAPACITY - 1);
    for (int p = 0; p < 4; p++) {
        MicMethodEntry* e = &vm.micMethods[(idx + p) & (MIC_METHOD_CAPACITY - 1)];
        if (e->klass == NULL) return NULL;
        if (e->klass == klass && e->name == name) return e;
    }
    return NULL;
}

void vmMicMethodRecord(ObjClass* klass, ObjString* name, Value method) {
    // Only plain callables are cached; property objects, descriptors and any
    // other exotic table value keep taking the generic resolution path.
    if (!IS_CLOSURE(method) && !IS_NATIVE(method)) return;
    uint32_t idx = (uint32_t)(((size_t)klass >> 4) ^ name->hash) & (MIC_METHOD_CAPACITY - 1);
    for (int p = 0; p < 8; p++) {
        MicMethodEntry* e = &vm.micMethods[(idx + p) & (MIC_METHOD_CAPACITY - 1)];
        if (e->klass == NULL || (e->klass == klass && e->name == name)) {
            e->klass = klass;
            e->name = name;
            e->method = method;
            e->gen = vm.methodGen;
            return;
        }
    }
    MicMethodEntry* evict = &vm.micMethods[idx];
    evict->klass = klass;
    evict->name = name;
    evict->method = method;
    evict->gen = vm.methodGen;
}

// Dispatch a resolved method value exactly like the generic path does.
static bool micDispatchMethod(Value method, int argCount) {
    if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);
    return vmCall(AS_CLOSURE(method), argCount);
}

// OP_INVOKE fast path: field-less instance + valid cache entry -> direct
// dispatch, skipping the generic field scan / memo logic in invoke().
// Returns 1 = dispatched (check exceptions as usual), -1 = dispatched but the
// call failed (treat as INTERPRET_RUNTIME_ERROR), 0 = cache miss (fall back).
int vmInvokeMethodFast(ObjString* name, int argCount) {
    Value receiver = vm.stackTop[-argCount - 1];
    if (!IS_INSTANCE(receiver)) return 0;
    ObjInstance* instance = AS_INSTANCE(receiver);
    MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
    if (e == NULL || e->gen != vm.methodGen) return 0;
    if (IS_NATIVE(e->method)) {
        return invokeNativeMethod(AS_NATIVE(e->method), argCount) ? 1 : -1;
    }
    return vmCall(AS_CLOSURE(e->method), argCount) ? 1 : -1;
}

bool callValue(Value callee, int argCount) {""",
    "vm_call.c: MIC helpers + vmInvokeMethodFast",
)

sub(
    "src/runtime/vm_call.c",
    """bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount) {
    if (vm.lastGetPropClass == klass && vm.lastGetPropName == name && !IS_NONE(vm.lastGetPropValue)) {
        if (IS_NATIVE(vm.lastGetPropValue)) return invokeNativeMethod(AS_NATIVE(vm.lastGetPropValue), argCount);
        return vmCall(AS_CLOSURE(vm.lastGetPropValue), argCount);
    }

    Value method;
    ObjClass* _mstart_currentClass = klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
        if (tableGet(&currentClass->methods, name, &method)) {
            vm.lastGetPropClass = klass;
            vm.lastGetPropName = name;
            vm.lastGetPropValue = method;
            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);
            return vmCall(AS_CLOSURE(method), argCount);
        }
        }

    runtimeError("Undefined method '%s' on class '%s'.", name->chars, klass->name->chars);
    return false;
}""",
    """bool invokeFromClass(ObjClass* klass, ObjString* name, int argCount) {
    // P1-3: generation-guarded cache probe replaces the shared single-entry
    // lastGetProp memo (which thrashed across sites and served stale methods
    // after redefinition).
    MicMethodEntry* e = vmMicMethodProbe(klass, name);
    if (e != NULL && e->gen == vm.methodGen) {
        return micDispatchMethod(e->method, argCount);
    }

    Value method;
    ObjClass* _mstart_currentClass = klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
        if (tableGet(&currentClass->methods, name, &method)) {
            vmMicMethodRecord(klass, name, method);
            if (IS_NATIVE(method)) return invokeNativeMethod(AS_NATIVE(method), argCount);
            return vmCall(AS_CLOSURE(method), argCount);
        }
        }

    runtimeError("Undefined method '%s' on class '%s'.", name->chars, klass->name->chars);
    return false;
}""",
    "vm_call.c: invokeFromClass via MIC",
)

sub(
    "src/runtime/vm_call.c",
    """bool invoke(ObjString* name, int argCount) {
    Value receiver = peek(argCount);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);

        if (vm.lastGetPropClass == instance->klass && vm.lastGetPropName == name && !IS_NONE(vm.lastGetPropValue)) {
            bool hasField = false;
            for (int i = 0; i < instance->fieldCount; i++) {
                if (instance->fieldKeys[i] == name) { hasField = true; break; }
            }
            if (!hasField && instance->fields.count == 0) {
                if (IS_NATIVE(vm.lastGetPropValue)) return invokeNativeMethod(AS_NATIVE(vm.lastGetPropValue), argCount);
                return vmCall(AS_CLOSURE(vm.lastGetPropValue), argCount);
            }
        }

        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                vm.stackTop[-argCount - 1] = instance->fieldVals[i];
                return callValue(instance->fieldVals[i], argCount);
            }
        }

        Value value;
        if (tableGet(&instance->fields, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }

        bool hasMethod = false;
        ObjClass* _mstart_currentClass = instance->klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
            Value mVal;
            if (tableGet(&currentClass->methods, name, &mVal)) {
                hasMethod = true;
                break;
            }
        }

        if (hasMethod) {
            return invokeFromClass(instance->klass, name, argCount);
        }""",
    """bool invoke(ObjString* name, int argCount) {
    Value receiver = peek(argCount);

    if (IS_INSTANCE(receiver)) {
        ObjInstance* instance = AS_INSTANCE(receiver);

        for (int i = 0; i < instance->fieldCount; i++) {
            if (instance->fieldKeys[i] == name) {
                vm.stackTop[-argCount - 1] = instance->fieldVals[i];
                return callValue(instance->fieldVals[i], argCount);
            }
        }

        Value value;
        if (instance->fields.count > 0 && tableGet(&instance->fields, name, &value)) {
            vm.stackTop[-argCount - 1] = value;
            return callValue(value, argCount);
        }

        // P1-3: one probe replaces the memo check + hasMethod MRO pre-walk +
        // second MRO walk inside invokeFromClass. Field shadowing was already
        // handled above, so a valid cache entry can dispatch directly.
        MicMethodEntry* e = vmMicMethodProbe(instance->klass, name);
        if (e != NULL && e->gen == vm.methodGen) {
            return micDispatchMethod(e->method, argCount);
        }

        ObjClass* _mstart_currentClass = instance->klass;
        for (int _idx_currentClass = 0; _idx_currentClass < _mstart_currentClass->mroCount; _idx_currentClass++) {
            ObjClass* currentClass = _mstart_currentClass->mro[_idx_currentClass];
            Value mVal;
            if (tableGet(&currentClass->methods, name, &mVal)) {
                vmMicMethodRecord(instance->klass, name, mVal);
                if (IS_NATIVE(mVal)) return invokeNativeMethod(AS_NATIVE(mVal), argCount);
                return vmCall(AS_CLOSURE(mVal), argCount);
            }
        }""",
    "vm_call.c: invoke() instance path via MIC",
)

sub(
    "src/runtime/vm_call.c",
    """void defineMethod(ObjString* name) {
    Value method = peek(0);
    ObjClass* klass = AS_CLASS(peek(1));
    tableSet(&klass->methods, name, method);
    if (name == vm.initString && IS_CLOSURE(method)) {""",
    """void defineMethod(ObjString* name) {
    Value method = peek(0);
    ObjClass* klass = AS_CLASS(peek(1));
    tableSet(&klass->methods, name, method);
    vmInvalidateMethodCaches(); // P1-3: method table mutated
    if (name == vm.initString && IS_CLOSURE(method)) {""",
    "vm_call.c: defineMethod invalidation",
)

# --------------------------------------------------------- vm_ops_oop.c ----
sub(
    "src/runtime/vm_ops_oop.c",
    """        if (vm.lastGetPropClass == instance->klass && vm.lastGetPropName == name) {
            Value cachedMethod;
            if (tableGet(&instance->klass->methods, name, &cachedMethod)) {
                pop();
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(cachedMethod));
                push(OBJ_VAL(bound));
                return true;
            }
        }
        for (int pi = 0; pi < PIC_CAPACITY; pi++) {
            if (vm.picTable[pi].klass == instance->klass && vm.picTable[pi].name == name) {
                pop();
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(vm.picTable[pi].value));
                push(OBJ_VAL(bound));
                return true;
            }
        }
        Value value;
        if (tableGet(&instance->klass->methods, name, &value)) {
            vm.lastGetPropClass = instance->klass;
            vm.lastGetPropName = name;
            vm.lastGetPropValue = value;
            vm.picTable[vm.picHead].klass = instance->klass;
            vm.picTable[vm.picHead].name = name;
            vm.picTable[vm.picHead].value = value;
            vm.picHead = (vm.picHead + 1) % PIC_CAPACITY;

            pop();
            if (IS_CLOSURE(value)) {
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(value));
                push(OBJ_VAL(bound));
            } else {
                push(value);
            }
            return true;
        }""",
    """        // P1-3: method-as-value fetch through the generation-guarded cache.
        // Replaces the 1-entry lastGetProp memo + 4-slot picTable scan; a
        // valid generation guarantees the entry is fresh (every method-table
        // mutation bumps the generation), so the raw cached value is used.
        Value value;
        bool haveMethod = false;
        MicMethodEntry* micE = vmMicMethodProbe(instance->klass, name);
        if (micE != NULL && micE->gen == vm.methodGen) {
            value = micE->method;
            haveMethod = true;
        }
        if (!haveMethod && tableGet(&instance->klass->methods, name, &value)) {
            vmMicMethodRecord(instance->klass, name, value);
            haveMethod = true;
        }
        if (haveMethod) {
            pop();
            if (IS_CLOSURE(value)) {
                ObjBoundMethod* bound = newBoundMethod(receiver, AS_CLOSURE(value));
                push(OBJ_VAL(bound));
            } else {
                push(value);
            }
            return true;
        }""",
    "vm_ops_oop.c: GET method-bind via MIC",
)

sub(
    "src/runtime/vm_ops_oop.c",
    """    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        Value value = peek(0);
        tableSet(&klass->methods, name, value);
        gcWriteBarrier((Obj*)klass, value);
        if (IS_INSTANCE(value)) {""",
    """    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        Value value = peek(0);
        tableSet(&klass->methods, name, value);
        vmInvalidateMethodCaches(); // P1-3: class method table mutated
        gcWriteBarrier((Obj*)klass, value);
        if (IS_INSTANCE(value)) {""",
    "vm_ops_oop.c: SET-class invalidation",
)

sub(
    "src/runtime/vm_ops_oop.c",
    """bool vmExecuteInherit(uint8_t baseCount) {
    ObjClass* subclass = AS_CLASS(peek(0));""",
    """bool vmExecuteInherit(uint8_t baseCount) {
    vmInvalidateMethodCaches(); // P1-3: MRO build + tableAddAll mutate lookup state
    ObjClass* subclass = AS_CLASS(peek(0));""",
    "vm_ops_oop.c: inherit invalidation",
)

# ------------------------------------------------------------ memory.c ----
sub(
    "src/core/memory.c",
    """    for (int i = 0; i < SMALL_INT_CACHE_MAX; i++) {
        if (vm.smallIntStrs[i] != NULL) {
            markObject((Obj*)vm.smallIntStrs[i]);
        }
    }
    markCompilerRoots();""",
    """    for (int i = 0; i < SMALL_INT_CACHE_MAX; i++) {
        if (vm.smallIntStrs[i] != NULL) {
            markObject((Obj*)vm.smallIntStrs[i]);
        }
    }
    // P1-3: method caches hold strong refs (klass/name/method) - mark them so
    // cached entries cannot dangle after a collection. Also covers the legacy
    // lastGetProp memo + picTable, which were never rooted before this patch.
    for (int i = 0; i < MIC_METHOD_CAPACITY; i++) {
        MicMethodEntry* e = &vm.micMethods[i];
        if (e->klass != NULL) {
            markObject((Obj*)e->klass);
            markObject((Obj*)e->name);
            markValue(e->method);
        }
    }
    if (vm.lastGetPropClass != NULL) {
        markObject((Obj*)vm.lastGetPropClass);
        markObject((Obj*)vm.lastGetPropName);
        markValue(vm.lastGetPropValue);
    }
    for (int i = 0; i < PIC_CAPACITY; i++) {
        if (vm.picTable[i].klass != NULL) {
            markObject((Obj*)vm.picTable[i].klass);
            markObject((Obj*)vm.picTable[i].name);
            markValue(vm.picTable[i].value);
        }
    }
    markCompilerRoots();""",
    "memory.c: GC rooting for MIC + legacy caches",
)

# ----------------------------------------------------- builtin_reflect.c ----
sub(
    "src/stdlib/builtin_reflect.c",
    """    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        tableSet(&klass->methods, name, val);
        gcWriteBarrier((Obj*)klass, val);
        return true;""",
    """    } else if (IS_CLASS(receiver)) {
        ObjClass* klass = AS_CLASS(receiver);
        tableSet(&klass->methods, name, val);
        vmInvalidateMethodCaches(); // P1-3: class method table mutated
        gcWriteBarrier((Obj*)klass, val);
        return true;""",
    "builtin_reflect.c: setattr-on-class invalidation",
)

# ------------------------------------------------------------ run.py ----
sub(
    "benchmarks/run.py",
    """    {"id": "method_call",   "rudy": "method_call.rdy",   "py": "py_method_call.py",   "expected": "1000000",
     "tag": "oop"},""",
    """    {"id": "method_call",   "rudy": "method_call.rdy",   "py": "py_method_call.py",   "expected": "1000000",
     "tag": "oop"},
    {"id": "method_call_poly", "rudy": "method_call_poly.rdy", "py": "py_method_call_poly.py", "expected": "2000004",
     "tag": "oop"},
    {"id": "attribute_heavy", "rudy": "attribute_heavy.rdy", "py": "py_attribute_heavy.py", "expected": "3000000",
     "tag": "oop"},""",
    "run.py: register method_call_poly + attribute_heavy",
)

if misses:
    print("PATCH FAILED - %d miss(es):" % len(misses))
    for m in misses:
        print("  - %s" % m)
    sys.exit(1)

for line in edits_done:
    print(line)
print("PATCH OK (%d edits, %d skipped)" % (
    len([e for e in edits_done if e.startswith("OK")]),
    len([e for e in edits_done if e.startswith("SKIP")])))
