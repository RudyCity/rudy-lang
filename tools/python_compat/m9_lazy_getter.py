from pathlib import Path
f=Path("src/runtime/vm_ops_oop.c")
s=f.read_text(encoding="utf-8-sig")
a="""    Value receiver = peek(0);

    if (IS_TYPE_ALIAS(receiver)) {"""
b="""    Value receiver = peek(0);

    if (IS_LAZY_MODULE(receiver)) {
        ObjLazyModule* deferred = AS_LAZY_MODULE(receiver);
        if (deferred->loaded == NULL) {
            if (deferred->loading) {
                runtimeError("ImportError: circular lazy module evaluation");
                return false;
            }
            deferred->loading = true;
            ObjModule* resolved = vmGetOrLoadModule(deferred->name);
            deferred->loading = false;
            if (resolved == NULL) return false;
            deferred->loaded = resolved;
            gcWriteBarrier((Obj*)deferred, OBJ_VAL(resolved));
        }
        Value value;
        if (tableGet(&deferred->loaded->globals, name, &value)) {
            vm.stackTop[-1] = value;
            return true;
        }
        value = pyModuleResolveAttr(deferred->loaded, name);
        if (!IS_NONE(value)) {
            vm.stackTop[-1] = value;
            return true;
        }
        runtimeError("AttributeError: module '%s' has no attribute '%s'.",
                     objStringChars(deferred->name), objStringChars(name));
        return false;
    }

    if (IS_TYPE_ALIAS(receiver)) {"""
assert s.count(a)==1
f.write_text(s.replace(a,b,1),encoding="utf-8")
print("Deferred module proxy getter resolves and caches on first access")
