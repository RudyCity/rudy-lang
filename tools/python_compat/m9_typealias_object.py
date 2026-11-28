from pathlib import Path
def rep(path,a,b):
 f=Path(path);s=f.read_text(encoding="utf-8-sig")
 if s.count(a)!=1:raise RuntimeError((path,s.count(a),a[:90]))
 f.write_text(s.replace(a,b,1),encoding="utf-8")
 print("patched",path)
rep("include/rudy/core/object.h",
"    OBJ_SENTINEL\n} ObjType;",
"    OBJ_SENTINEL,\n    OBJ_TYPE_ALIAS\n} ObjType;")
rep("include/rudy/core/object.h",
"""typedef struct {
    Obj obj;
    ObjString* name;
} ObjSentinel;""",
"""typedef struct {
    Obj obj;
    ObjString* name;
} ObjSentinel;

/* PEP 695 type alias: value is resolved lazily on __value__ access.
 * This subset does not yet support generic type parameters or annotation
 * scopes, but forward refs and once-only thunk caching are native. */
typedef struct {
    Obj obj;
    ObjString* name;
    Value resolver;
    Value cached;
    bool evaluated;
    bool evaluating;
} ObjTypeAlias;""")
rep("include/rudy/core/object.h",
"#define IS_SENTINEL(value)       isObjType(value, OBJ_SENTINEL)",
"#define IS_SENTINEL(value)       isObjType(value, OBJ_SENTINEL)\n#define IS_TYPE_ALIAS(value)     isObjType(value, OBJ_TYPE_ALIAS)")
rep("include/rudy/core/object.h",
"#define AS_SENTINEL(value)       ((ObjSentinel*)AS_OBJ(value))",
"#define AS_SENTINEL(value)       ((ObjSentinel*)AS_OBJ(value))\n#define AS_TYPE_ALIAS(value)     ((ObjTypeAlias*)AS_OBJ(value))")
rep("include/rudy/core/object.h","ObjSentinel* newSentinel(ObjString* name);",
"ObjSentinel* newSentinel(ObjString* name);\nObjTypeAlias* newTypeAlias(ObjString* name, Value resolver);")
rep("src/core/object_core.c","ObjSentinel* newSentinel(ObjString* name) {",
"""ObjTypeAlias* newTypeAlias(ObjString* name, Value resolver) {
    ObjTypeAlias* result = ALLOCATE_OBJ(ObjTypeAlias, OBJ_TYPE_ALIAS);
    result->name = name;
    result->resolver = resolver;
    result->cached = NONE_VAL;
    result->evaluated = false;
    result->evaluating = false;
    return result;
}

ObjSentinel* newSentinel(ObjString* name) {""")
rep("src/core/memory.c",
"""        case OBJ_SENTINEL: {
            markObject((Obj*)(((ObjSentinel*)object)->name));
            break;
        }""",
"""        case OBJ_TYPE_ALIAS: {
            ObjTypeAlias* alias = (ObjTypeAlias*)object;
            markObject((Obj*)alias->name);
            markValue(alias->resolver);
            markValue(alias->cached);
            break;
        }
        case OBJ_SENTINEL: {
            markObject((Obj*)(((ObjSentinel*)object)->name));
            break;
        }""")
rep("src/core/memory.c",
"""        case OBJ_SENTINEL:
            FREE(ObjSentinel, object);
            break;""",
"""        case OBJ_TYPE_ALIAS:
            FREE(ObjTypeAlias, object);
            break;
        case OBJ_SENTINEL:
            FREE(ObjSentinel, object);
            break;""")
rep("src/core/memory.c","next->type > (int)OBJ_SENTINEL","next->type > (int)OBJ_TYPE_ALIAS")
rep("src/core/memory.c","o->type > (int)OBJ_SENTINEL","o->type > (int)OBJ_TYPE_ALIAS")
rep("src/stdlib/builtin_core.c",
'                case OBJ_SENTINEL:     typeName = "sentinel"; break;',
'                case OBJ_SENTINEL:     typeName = "sentinel"; break;\n                case OBJ_TYPE_ALIAS:   typeName = "TypeAliasType"; break;')
rep("src/stdlib/builtin_core.c","static Value builtinSentinel(int argCount, Value* args) {",
"""static Value builtinMakeTypeAlias(int argCount, Value* args) {
    if (argCount != 2 || !IS_STRING(args[0]) ||
        (!IS_CLOSURE(args[1]) && !IS_FUNCTION(args[1]))) {
        runtimeError("TypeError: internal type alias factory requires name and resolver.");
        return NONE_VAL;
    }
    return OBJ_VAL(newTypeAlias(AS_STRING(args[0]), args[1]));
}

static Value builtinSentinel(int argCount, Value* args) {""")
rep("src/stdlib/builtin_core.c",
'    defineNativeInTable(&vm.globals, "sentinel", builtinSentinel, 1);',
'    defineNativeInTable(&vm.globals, "sentinel", builtinSentinel, 1);\n    defineNativeInTable(&vm.globals, "__rudy_make_type_alias__", builtinMakeTypeAlias, 2);')
p=Path("src/core/object_print.c");s=p.read_text(encoding="utf-8-sig")
a="        case OBJ_SENTINEL:"
assert s.count(a)==2
i=s.index(a)
s=s[:i]+'''        case OBJ_TYPE_ALIAS:
            fputs(objStringChars(AS_TYPE_ALIAS(value)->name), stdout);
            break;
'''+s[i:]
i=s.rindex(a)
s=s[:i]+'''        case OBJ_TYPE_ALIAS: {
            ObjString* name = AS_TYPE_ALIAS(value)->name;
            char* result = (char*)malloc((size_t)name->length + 1);
            if (result) memcpy(result, objStringChars(name), (size_t)name->length + 1);
            return result;
        }
'''+s[i:]
p.write_text(s,encoding="utf-8")
print("patched",p)
