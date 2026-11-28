from pathlib import Path
p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8")
old="""        if (hasExceptStar) {
            if (hasFinally) {
                error("except* combined with finally is not yet supported by the native runtime.");
            }
            emitByte(OP_RAISE_STAR_REMAINDER);
        } else if (hasFinally) {"""
new="""        if (hasExceptStar) {
            if (hasFinally) {
                /* Preserve the remaining subgroup for the existing finally
                   hidden-error/has-error machinery. It must run finally
                   whether the group is fully handled or partially unhandled. */
                emitByte(OP_DUP);
                emitByte(OP_NONE);
                emitByte(OP_IS_NOT);
                unhandledJump = emitJump(OP_JUMP);
            } else {
                emitByte(OP_RAISE_STAR_REMAINDER);
            }
        } else if (hasFinally) {"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")
print("Enabled except-star finally by propagating residual exception through existing finally machinery")
