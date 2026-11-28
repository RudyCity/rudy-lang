from pathlib import Path
def rep(path,a,b):
 p=Path(path);s=p.read_text(encoding="utf-8-sig")
 if s.count(a)!=1:raise RuntimeError((path,s.count(a),a[:85]))
 p.write_text(s.replace(a,b,1),encoding="utf-8")
 print("patched",path)
rep("src/runtime/vm_ops_oop.c",
"""    Value receiver = peek(0);

    if (IS_INSTANCE(receiver)) {""",
"""    Value receiver = peek(0);

    if (IS_TYPE_ALIAS(receiver)) {
        ObjTypeAlias* alias = AS_TYPE_ALIAS(receiver);
        const char* property = objStringChars(name);
        if (strcmp(property, "__name__") == 0) {
            vm.stackTop[-1] = OBJ_VAL(alias->name);
            return true;
        }
        if (strcmp(property, "__type_params__") == 0) {
            ObjTuple* empty = newTuple(0);
            vm.stackTop[-1] = OBJ_VAL(empty);
            return true;
        }
        if (strcmp(property, "__value__") == 0) {
            if (!alias->evaluated) {
                if (alias->evaluating) {
                    runtimeError("RecursionError: recursive type alias evaluation.");
                    return false;
                }
                alias->evaluating = true;
                Value result = vmInvokeCallable(alias->resolver, 0, NULL);
                if (vm.exceptionRaised) return false;
                alias->cached = result;
                gcWriteBarrier((Obj*)alias, result);
                alias->evaluated = true;
                alias->evaluating = false;
            }
            vm.stackTop[-1] = alias->cached;
            return true;
        }
        runtimeError("AttributeError: TypeAliasType object has no attribute '%s'.", property);
        return false;
    }

    if (IS_INSTANCE(receiver)) {""")
p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8-sig")
anchor="void statement(void) {"
assert s.count(anchor)==1
helper='''/* Python 3.12+ PEP 695 soft keyword: type is only special for
 * a type Identifier = expression declaration. */
static bool typeAliasAhead(void) {
    if (!current->strictPython || !check(TOKEN_IDENTIFIER) ||
        parser.current.length != 4 ||
        memcmp(parser.current.start, "type", 4) != 0) return false;
    Lexer saved = lexer;
    Token ident = scanToken();
    Token equal = scanToken();
    lexer = saved;
    return ident.type == TOKEN_IDENTIFIER && equal.type == TOKEN_EQUAL;
}

static void typeAliasStatement(void) {
    advance(); /* contextual soft keyword type */
    consume(TOKEN_IDENTIFIER, "Expected alias name after 'type'.");
    Token aliasName = parser.previous;
    int index = 0;
    bool isLocal = false;
    parseVariable(&aliasName, &index, &isLocal);
    if (isLocal) markInitialized();
    consume(TOKEN_EQUAL, "Expected '=' after type alias name.");

    /* Build an unevaluated, zero-parameter function which retains the
     * alias expression in bytecode. TypeAliasType.__value__ invokes and
     * caches it only upon first access (including forward references). */
    Token factory = {.start = "__rudy_make_type_alias__", .length = 24,
                     .line = aliasName.line, .column = aliasName.column};
    namedVariable(factory, false);
    emitConstant(OBJ_VAL(compilerInternIdentifier(&aliasName)));

    Compiler thunk;
    initCompiler(&thunk, TYPE_FUNCTION);
    beginScope();
    expression();
    emitByte(OP_RETURN);
    ObjFunction* fn = endCompiler();
    push(OBJ_VAL(fn));
    int constant = makeConstant(OBJ_VAL(fn));
    emitConstOp(OP_CLOSURE, OP_CLOSURE_16, constant);
    for (int i = 0; i < fn->upvalueCount; ++i) {
        emitByte(thunk.upvalues[i].isLocal ? 1 : 0);
        emitByte(thunk.upvalues[i].index);
    }
    pop();
    emitBytes(OP_CALL, 2);

    if (!isLocal) emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, index);
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (!match(TOKEN_SEMICOLON)) match(TOKEN_NEWLINE);
    }
}

'''
s=s.replace(anchor,helper+anchor,1)
a='''    } else if (isMultiAssignment()) {
        multiAssignment();'''
assert s.count(a)==1
s=s.replace(a,'''    } else if (typeAliasAhead()) {
        typeAliasStatement();
    } else if (isMultiAssignment()) {
        multiAssignment();''',1)
p.write_text(s,encoding="utf-8")
print("patched",p)
