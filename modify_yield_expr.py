with open('src/frontend/compiler_expr.c', 'r') as f:
    expr = f.read()

yield_code = """void yieldExpression(bool canAssign) {
    current->function->isGenerator = true;

    if (match(TOKEN_FROM)) {
        beginScope();

        // 1. Evaluate sequence expression -> stored in hidden slot (seq)
        parsePrecedence(PREC_ASSIGNMENT);
        emitByte(OP_ITER);
        Token hiddenSeq = {.start = "", .length = 0};
        addLocal(hiddenSeq);
        markInitialized();
        int seqSlot = current->localCount - 1;

        // 2. Hidden index = 0
        emitConstant(INT_VAL(0));
        Token hiddenIdx = {.start = "", .length = 0};
        addLocal(hiddenIdx);
        markInitialized();
        int idxSlot = current->localCount - 1;

        // 3. Cache len(seq)
        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        Token lenTok = {.start = "len", .length = 3};
        int lenConst = identifierConstant(&lenTok);
        emitConstOp(OP_CALL_METHOD, OP_CALL_METHOD_16, lenConst);
        emitByte(0);
        Token hiddenLen = {.start = "", .length = 0};
        addLocal(hiddenLen);
        markInitialized();
        int lenSlot = current->localCount - 1;

        int loopStart = currentChunk()->count;

        // Condition: idx < len(seq)
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)lenSlot);
        emitByte(OP_LESS);

        int exitJump = emitJump(OP_JUMP_IF_FALSE);
        emitByte(OP_POP); // pop condition (true path)

        // Yield item: seq[idx]
        emitBytes(OP_GET_LOCAL, (uint8_t)seqSlot);
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitByte(OP_GET_INDEX);
        emitByte(OP_YIELD);
        emitByte(OP_POP); // pop the 'None' pushed after resume

        // idx += 1
        emitBytes(OP_GET_LOCAL, (uint8_t)idxSlot);
        emitConstant(INT_VAL(1));
        emitByte(OP_ADD);
        emitBytes(OP_SET_LOCAL, (uint8_t)idxSlot);
        emitByte(OP_POP);

        emitLoop(loopStart);

        patchJump(exitJump);
        emitByte(OP_POP); // pop condition (false path)

        endScope();

        // The yield from expression evaluates to None in this design
        emitByte(OP_NONE);
    } else {
        if (!check(TOKEN_RPAREN) && !check(TOKEN_NEWLINE) && !check(TOKEN_EOF) && !check(TOKEN_COMMA) && !check(TOKEN_RBRACKET) && !check(TOKEN_RBRACE)) {
            expression();
        } else {
            emitByte(OP_NONE);
        }
        emitByte(OP_YIELD);
        emitByte(OP_NONE); // Push None for the expression's value upon resume
    }
}

"""

# Insert yieldExpression before expression()
start = expr.find('void expression(void) {')
expr = expr[:start] + yield_code + expr[start:]

with open('src/frontend/compiler_expr.c', 'w') as f:
    f.write(expr)
print("yieldExpression added.")
