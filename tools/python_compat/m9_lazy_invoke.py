from pathlib import Path
def rep(path,a,b):
 q=Path(path);s=q.read_text(encoding="utf-8-sig")
 if s.count(a)!=1:raise RuntimeError(f"{path}: {s.count(a)}")
 q.write_text(s.replace(a,b,1),encoding="utf-8");print(path)
rep("include/rudy/runtime/vm_internal.h",
"bool vmExecuteLazyImport(ObjString* name, ObjString* alias);",
"bool vmExecuteLazyImport(ObjString* name, ObjString* alias);\nObjModule* vmResolveLazyModule(ObjLazyModule* deferred);")
rep("src/runtime/vm_ops_import.c",
"bool vmExecuteLazyImport(ObjString* name, ObjString* alias) {",
"""ObjModule* vmResolveLazyModule(ObjLazyModule* deferred) {
    if (deferred->loaded) return deferred->loaded;
    if (deferred->loading) {
        runtimeError("ImportError: circular lazy module evaluation");
        return NULL;
    }
    deferred->loading = true;
    ObjModule* resolved = vmGetOrLoadModule(deferred->name);
    deferred->loading = false;
    if (resolved == NULL) return NULL;
    deferred->loaded = resolved;
    gcWriteBarrier((Obj*)deferred, OBJ_VAL(resolved));
    return resolved;
}

bool vmExecuteLazyImport(ObjString* name, ObjString* alias) {""")
rep("src/runtime/vm_ops_oop.c",
"""        if (deferred->loaded == NULL) {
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
        }""",
"""        if (vmResolveLazyModule(deferred) == NULL) return false;""")
rep("src/runtime/vm_call.c",
"""    } else if (IS_MODULE(receiver)) {
        ObjModule* module = AS_MODULE(receiver);
        Value value;
        if (tableGet(&module->globals, name, &value)) {""",
"""    } else if (IS_MODULE(receiver) || IS_LAZY_MODULE(receiver)) {
        ObjModule* module = IS_LAZY_MODULE(receiver)
            ? vmResolveLazyModule(AS_LAZY_MODULE(receiver)) : AS_MODULE(receiver);
        if (!module) return false;
        /* VM receiver slot must represent the real resolved callable. */
        Value value;
        if (tableGet(&module->globals, name, &value)) {""")
