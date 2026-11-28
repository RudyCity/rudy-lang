from pathlib import Path
p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8")
needle="""        if (isStar) hasExceptStar = true;
        else hasOrdinaryExcept = true;"""
new="""        if (isStar) {
            if (!hasExceptStar) emitByte(OP_STAR_INIT);
            hasExceptStar = true;
        } else hasOrdinaryExcept = true;"""
assert s.count(needle)==1
s=s.replace(needle,new,1)
needle="""            if (isStar) emitByte(OP_SWAP);
            emitByte(OP_POP);
        }

        consume(TOKEN_COLON, "Expected ':' after 'except'.");
        block();
        emitByte(OP_END_EXCEPT);
        /* When 'as e' exists, the first slot contains the matched group;
           swap it above the remainder so endScope pops only the subgroup. */
        if (isStar && hasVar) emitByte(OP_SWAP);
        endScope();"""
replacement="""            if (isStar) emitByte(OP_STAR_DROP_MATCH);
            else emitByte(OP_POP);
        }

        consume(TOKEN_COLON, "Expected ':' after 'except'.");
        int starBodyTryJump = -1;
        if (isStar) {
            /* A failing except-star handler must not skip later clauses.
               Trap each handler error and append it to its per-try stack
               accumulator, then continue processing the remainder. */
            emitByte(OP_TRY);
            emitByte(0xff);
            emitByte(0xff);
            emitByte(0xff);
            starBodyTryJump = currentChunk()->count - 3;
        }
        block();
        if (isStar) {
            emitByte(OP_POP_TRY);
            int starBodyDone = emitJump(OP_JUMP);
            int handlerOffset = currentChunk()->count - starBodyTryJump - 3;
            if (handlerOffset > UINT16_MAX) error("except-star handler too large.");
            currentChunk()->code[starBodyTryJump] = (handlerOffset >> 8) & 0xff;
            currentChunk()->code[starBodyTryJump + 1] = handlerOffset & 0xff;
            currentChunk()->code[starBodyTryJump + 2] = 0xff;
            emitByte(OP_STAR_APPEND_RAISE);
            patchJump(starBodyDone);
        }
        emitByte(OP_END_EXCEPT);
        if (isStar && hasVar) emitByte(OP_STAR_ROTATE_MATCH);
        endScope();"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""                patchJump(nextExceptJump);
                emitByte(OP_SWAP);
                emitByte(OP_POP);"""
replacement="""                patchJump(nextExceptJump);
                emitByte(OP_STAR_DROP_MATCH);"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
needle="""        if (hasExceptStar) {
            if (hasFinally) {
                /* Preserve the remaining subgroup for the existing finally
                   hidden-error/has-error machinery. It must run finally
                   whether the group is fully handled or partially unhandled. */
                emitByte(OP_DUP);"""
replacement="""        if (hasExceptStar) {
            if (hasFinally) {
                /* Merge handler-raised errors and remaining subgroups first;
                   the existing finally machinery consumes the result. */
                emitByte(OP_STAR_COMBINE);
                emitByte(OP_DUP);"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
p.write_text(s,encoding="utf-8")
print("M17 compiler wraps every except-star clause in exception capture and continues clauses")
