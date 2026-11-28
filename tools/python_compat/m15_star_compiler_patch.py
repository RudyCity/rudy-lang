from pathlib import Path
p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8-sig")
old="""    bool hasExcept = false;

    while (match(TOKEN_EXCEPT)) {
        bool isStar = match(TOKEN_STAR); (void)isStar;
        hasExcept = true;"""
new="""    bool hasExcept = false;
    bool hasExceptStar = false;
    bool hasOrdinaryExcept = false;

    while (match(TOKEN_EXCEPT)) {
        bool isStar = match(TOKEN_STAR);
        if (isStar && hasOrdinaryExcept) {
            error("Cannot mix 'except' and 'except*' in one try statement.");
        }
        if (!isStar && hasExceptStar) {
            error("Cannot mix 'except' and 'except*' in one try statement.");
        }
        if (isStar) hasExceptStar = true;
        else hasOrdinaryExcept = true;
        hasExcept = true;"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""        int nextExceptJump = -1;
        if (hasType && typeBuf[0] != '\\0') {
            ObjString* typeStr = copyString(typeBuf, (int)strlen(typeBuf));
            uint8_t typeIdx = (uint8_t)addConstant(currentChunk(), OBJ_VAL(typeStr));
            emitBytes(OP_MATCH_EXCEPTION, typeIdx);
            nextExceptJump = emitJump(OP_POP_JUMP_IF_FALSE);
        }"""
new="""        if (isStar && !hasType) {
            error("except* requires at least one exception type.");
        }
        int nextExceptJump = -1;
        if (hasType && typeBuf[0] != '\\0') {
            ObjString* typeStr = copyString(typeBuf, (int)strlen(typeBuf));
            uint8_t typeIdx = (uint8_t)addConstant(currentChunk(), OBJ_VAL(typeStr));
            emitBytes(isStar ? OP_MATCH_EXCEPTION_STAR : OP_MATCH_EXCEPTION, typeIdx);
            nextExceptJump = emitJump(OP_POP_JUMP_IF_FALSE);
        }"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""        if (endJumpCount < 64) {
            endJumps[endJumpCount++] = emitJump(OP_JUMP);
        }

        if (nextExceptJump != -1) {
            patchJump(nextExceptJump);
        }
    }

    bool hasFinally = check(TOKEN_FINALLY);"""
new="""        if (isStar) {
            /* For except*, the remainder stays on the VM stack and must
               pass through every later except* handler. On a false
               match, discard only the matched-None marker. */
            int skipFalseCleanup = emitJump(OP_JUMP);
            if (nextExceptJump != -1) {
                patchJump(nextExceptJump);
                emitByte(OP_POP);
            }
            patchJump(skipFalseCleanup);
        } else {
            if (endJumpCount < 64) {
                endJumps[endJumpCount++] = emitJump(OP_JUMP);
            }
            if (nextExceptJump != -1) {
                patchJump(nextExceptJump);
            }
        }
    }

    bool hasFinally = check(TOKEN_FINALLY);"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""    if (hasExcept) {
        if (hasFinally) {
            emitByte(OP_TRUE);
            unhandledJump = emitJump(OP_JUMP);
        } else {
            emitByte(OP_RAISE);
        }
    } else if (hasFinally) {"""
new="""    if (hasExcept) {
        if (hasExceptStar) {
            if (hasFinally) {
                error("except* combined with finally is not yet supported by the native runtime.");
            }
            emitByte(OP_RAISE_STAR_REMAINDER);
        } else if (hasFinally) {
            emitByte(OP_TRUE);
            unhandledJump = emitJump(OP_JUMP);
        } else {
            emitByte(OP_RAISE);
        }
    } else if (hasFinally) {"""
assert s.count(old)==1
s=s.replace(old,new,1)
p.write_text(s,encoding="utf-8")
print("Compiled except* with subgroup partition, matching branches, and eventual unmatched rethrow")
