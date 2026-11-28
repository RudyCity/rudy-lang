from pathlib import Path
def swap(path,a,b):
 p=Path(path);t=p.read_text(encoding="utf-8-sig")
 if t.count(a)!=1:raise RuntimeError(f"{path}:{t.count(a)} matches {a[:70]}")
 p.write_text(t.replace(a,b,1),encoding="utf-8")
 print("patched",path)

p=Path("src/frontend/compiler_stmt_import.c");t=p.read_text(encoding="utf-8-sig")
a="void importStatement(void) {\n    consume(TOKEN_IMPORT, \"Expected 'import'.\");"
assert t.count(a)==1
t=t.replace(a,
"""static void importStatementImpl(bool lazy) {
    consume(TOKEN_IMPORT, "Expected 'import'.");""",1)
t=t.replace("emitBytes(OP_IMPORT, (uint8_t)nameConst);","emitBytes(lazy ? OP_LAZY_IMPORT : OP_IMPORT, (uint8_t)nameConst);",1)
t=t.replace("emitByte(OP_IMPORT_16);","emitByte(lazy ? OP_LAZY_IMPORT_16 : OP_IMPORT_16);",1)
a="\nvoid fromStatement(void) {"
assert t.count(a)==1
t=t.replace(a,
"""
void importStatement(void) {
    importStatementImpl(false);
}

void lazyImportStatement(void) {
    importStatementImpl(true);
}

void fromStatement(void) {""",1)
p.write_text(t,encoding="utf-8")
print(p)

swap("include/rudy/frontend/compiler_internal.h","void importStatement(void);","void importStatement(void);\nvoid lazyImportStatement(void);")
p=Path("src/frontend/compiler_stmt.c");t=p.read_text(encoding="utf-8")
anchor="static bool typeAliasAhead(void) {"
assert t.count(anchor)==1
helper="""static bool lazyImportAhead(void) {
    if (!current->strictPython || !check(TOKEN_IDENTIFIER) ||
        parser.current.length != 4 ||
        memcmp(parser.current.start, "lazy", 4) != 0) return false;
    Lexer saved = lexer;
    Token next = scanToken();
    lexer = saved;
    return next.type == TOKEN_IMPORT;
}

"""
t=t.replace(anchor,helper+anchor,1)
a="    } else if (typeAliasAhead()) {\n        typeAliasStatement();"
assert t.count(a)==1
t=t.replace(a,
"""    } else if (lazyImportAhead()) {
        advance(); /* contextual soft keyword lazy */
        lazyImportStatement();
    } else if (typeAliasAhead()) {
        typeAliasStatement();""",1)
p.write_text(t,encoding="utf-8")
print(p)

swap("include/rudy/runtime/vm_internal.h",
"bool vmExecuteImport(ObjString* name, ObjString* alias);",
"bool vmExecuteImport(ObjString* name, ObjString* alias);\nbool vmExecuteLazyImport(ObjString* name, ObjString* alias);")
p=Path("src/runtime/vm_ops_import.c");t=p.read_text(encoding="utf-8-sig")
anchor="bool vmExecuteImport(ObjString* name, ObjString* alias) {"
assert t.count(anchor)==1
helper="""bool vmExecuteLazyImport(ObjString* name, ObjString* alias) {
    /* Import is intentionally deferred: bind a proxy without loading.
       Loaded on first attribute read, while the proxy stays GC-rooted
       through its binding and VM stack. */
    Table* globals = (vm.frameCount > 0 && vm.frames[vm.frameCount - 1].globals != NULL)
                   ? vm.frames[vm.frameCount - 1].globals : &vm.globals;
    ObjLazyModule* deferred = newLazyModule(name);
    push(OBJ_VAL(deferred));
    ObjString* binding = alias != NULL ? alias : name;
    tableSet(globals, binding, OBJ_VAL(deferred));
    vm.globalsVersion++;
    pop();
    return true;
}

"""
t=t.replace(anchor,helper+anchor,1)
p.write_text(t,encoding="utf-8")
print(p)
p=Path("src/runtime/vm.c");t=p.read_text(encoding="utf-8-sig")
a="""            case OP_IMPORT:
            case OP_IMPORT_16: {
                ObjString* name = (instruction == OP_IMPORT_16) ? READ_SHORT_STRING() : READ_STRING();
                ObjString* alias = (instruction == OP_IMPORT_16) ? READ_SHORT_STRING() : READ_STRING();
                if (!vmExecuteImport(name, alias)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }"""
b="""            case OP_IMPORT:
            case OP_IMPORT_16:
            case OP_LAZY_IMPORT:
            case OP_LAZY_IMPORT_16: {
                bool large = instruction == OP_IMPORT_16 || instruction == OP_LAZY_IMPORT_16;
                bool lazy = instruction == OP_LAZY_IMPORT || instruction == OP_LAZY_IMPORT_16;
                ObjString* name = large ? READ_SHORT_STRING() : READ_STRING();
                ObjString* alias = large ? READ_SHORT_STRING() : READ_STRING();
                bool ok = lazy ? vmExecuteLazyImport(name, alias) : vmExecuteImport(name, alias);
                if (!ok) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }"""
assert t.count(a)==1
t=t.replace(a,b,1)
p.write_text(t,encoding="utf-8")
print(p)

p=Path("src/core/chunk.c");t=p.read_text(encoding="utf-8-sig")
a='        case OP_IMPORT_16: return constant16Instruction("OP_IMPORT_16", chunk, offset);'
assert t.count(a)==1
t=t.replace(a,a+'''
        case OP_LAZY_IMPORT_16: {
            int idx = (chunk->code[offset + 1] << 8) | chunk->code[offset + 2];
            int alias = (chunk->code[offset + 3] << 8) | chunk->code[offset + 4];
            printf("%-16s %4d %4d\\n", "OP_LAZY_IMPORT_16", idx, alias);
            return offset + 5;
        }''',1)
a='        case OP_IMPORT: {'
assert t.count(a)==1
t=t.replace(a,
"""        case OP_LAZY_IMPORT: {
            uint8_t nameConst = chunk->code[offset + 1];
            uint8_t aliasConst = chunk->code[offset + 2];
            printf("%-16s %4d %4d\\n", "OP_LAZY_IMPORT", nameConst, aliasConst);
            return offset + 3;
        }
"""+a,1)
p.write_text(t,encoding="utf-8")
print(p)
