from pathlib import Path
p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8")
a="""    int index = 0;
    bool isLocal = false;
    parseVariable(&aliasName, &index, &isLocal);
    if (isLocal) markInitialized();
    consume(TOKEN_EQUAL, "Expected '=' after type alias name.");"""
b="""    int index = 0;
    bool isLocal = false;
    bool predeclared = false;
    /* Strict Python pre-scans function locals, so the alias name may
       already have an OP_UNBOUND slot. Reuse that exact slot instead of
       accidentally keeping the result above it on the VM operand stack. */
    int existing = current->scopeDepth > 0 ? resolveLocal(current, &aliasName) : -1;
    if (existing >= 0) {
        index = existing;
        isLocal = true;
        predeclared = true;
    } else {
        parseVariable(&aliasName, &index, &isLocal);
        if (isLocal) markInitialized();
    }
    consume(TOKEN_EQUAL, "Expected '=' after type alias name.");"""
assert s.count(a)==1
s=s.replace(a,b,1)
a="""    if (!isLocal) emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, index);
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {"""
b="""    if (predeclared) {
        emitBytes(OP_SET_LOCAL, (uint8_t)index);
        emitByte(OP_POP);
    } else if (!isLocal) {
        emitConstOp(OP_DEFINE_GLOBAL, OP_DEFINE_GLOBAL_16, index);
    }
    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {"""
assert s.count(a)==1
s=s.replace(a,b,1)
p.write_text(s,encoding="utf-8")
print("Fixed reuse of predeclared Python local alias slot")
