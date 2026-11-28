from pathlib import Path
def swap(path,old,new):
    p=Path(path);t=p.read_text(encoding="utf-8-sig")
    if t.count(old)!=1:raise RuntimeError(f"{path}, {t.count(old)} matches {old[:60]}")
    p.write_text(t.replace(old,new,1),encoding="utf-8");print(path)

swap("include/rudy/core/object.h",
"    OBJ_TYPE_ALIAS\n} ObjType;",
"    OBJ_TYPE_ALIAS,\n    OBJ_LAZY_MODULE\n} ObjType;")
swap("include/rudy/core/object.h",
"""struct ObjModule {
    Obj obj;
    ObjString* name;
    Table globals;
};""",
"""struct ObjModule {
    Obj obj;
    ObjString* name;
    Table globals;
};

/* PEP 810: the import statement binds a deferred proxy.
 * Actual loading is triggered on first attribute access. */
typedef struct {
    Obj obj;
    ObjString* name;
    ObjModule* loaded;
    bool loading;
} ObjLazyModule;""")
swap("include/rudy/core/object.h",
"#define IS_TYPE_ALIAS(value)     isObjType(value, OBJ_TYPE_ALIAS)",
"#define IS_TYPE_ALIAS(value)     isObjType(value, OBJ_TYPE_ALIAS)\n#define IS_LAZY_MODULE(value)    isObjType(value, OBJ_LAZY_MODULE)")
swap("include/rudy/core/object.h",
"#define AS_TYPE_ALIAS(value)     ((ObjTypeAlias*)AS_OBJ(value))",
"#define AS_TYPE_ALIAS(value)     ((ObjTypeAlias*)AS_OBJ(value))\n#define AS_LAZY_MODULE(value)    ((ObjLazyModule*)AS_OBJ(value))")
swap("include/rudy/core/object.h","ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver);",
"ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver);\nObjLazyModule* newLazyModule(ObjString* name);")
swap("src/core/object_core.c",
"ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver) {",
"""ObjLazyModule* newLazyModule(ObjString* name) {
    ObjLazyModule* lazy = ALLOCATE_OBJ(ObjLazyModule, OBJ_LAZY_MODULE);
    lazy->name = name;
    lazy->loaded = NULL;
    lazy->loading = false;
    return lazy;
}

ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver) {""")
swap("src/core/memory.c",
"""        case OBJ_TYPE_ALIAS: {
            ObjTypeAlias* alias = (ObjTypeAlias*)object;""",
"""        case OBJ_LAZY_MODULE: {
            ObjLazyModule* lazy = (ObjLazyModule*)object;
            markObject((Obj*)lazy->name);
            markObject((Obj*)lazy->loaded);
            break;
        }
        case OBJ_TYPE_ALIAS: {
            ObjTypeAlias* alias = (ObjTypeAlias*)object;""")
swap("src/core/memory.c",
"""        case OBJ_TYPE_ALIAS:
            FREE(ObjTypeAlias, object);
            break;""",
"""        case OBJ_LAZY_MODULE:
            FREE(ObjLazyModule, object);
            break;
        case OBJ_TYPE_ALIAS:
            FREE(ObjTypeAlias, object);
            break;""")
swap("src/core/memory.c","next->type > (int)OBJ_TYPE_ALIAS","next->type > (int)OBJ_LAZY_MODULE")
swap("src/core/memory.c","o->type > (int)OBJ_TYPE_ALIAS","o->type > (int)OBJ_LAZY_MODULE")
swap("src/stdlib/builtin_core.c",
'                case OBJ_TYPE_ALIAS:   typeName = "TypeAliasType"; break;',
'                case OBJ_TYPE_ALIAS:   typeName = "TypeAliasType"; break;\n                case OBJ_LAZY_MODULE:  typeName = "module"; break;')
p=Path("src/core/object_print.c")
t=p.read_text(encoding="utf-8-sig")
a="        case OBJ_TYPE_ALIAS:"
assert t.count(a)==2
j=t.index(a)
t=t[:j]+'''        case OBJ_LAZY_MODULE:
            printf("<module '%s'>", objStringChars(AS_LAZY_MODULE(value)->name));
            break;
'''+t[j:]
j=t.rindex(a)
t=t[:j]+'''        case OBJ_LAZY_MODULE: {
            ObjString* name = AS_LAZY_MODULE(value)->name;
            char* buffer = (char*)malloc((size_t)name->length + 16);
            if (buffer) snprintf(buffer, (size_t)name->length + 16, "<module '%s'>", objStringChars(name));
            return buffer;
        }
'''+t[j:]
p.write_text(t,encoding="utf-8")
print("src/core/object_print.c")
swap("include/rudy/core/opcode.h",
"    OP_IS_NOT,\n} OpCode;",
"    OP_IS_NOT,\n    OP_LAZY_IMPORT,\n    OP_LAZY_IMPORT_16,\n} OpCode;")
