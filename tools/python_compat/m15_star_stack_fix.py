from pathlib import Path
p=Path("include/rudy/core/opcode.h")
s=p.read_text(encoding="utf-8-sig")
old="""    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT,"""
new="""    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT_STAR,
    OP_BEGIN_EXCEPT,"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("src/core/chunk.c")
s=p.read_text(encoding="utf-8-sig")
old="""        case OP_RAISE_STAR_REMAINDER: return simpleInstruction("OP_RAISE_STAR_REMAINDER", offset);
        case OP_BEGIN_EXCEPT:"""
new="""        case OP_RAISE_STAR_REMAINDER: return simpleInstruction("OP_RAISE_STAR_REMAINDER", offset);
        case OP_BEGIN_EXCEPT_STAR: return simpleInstruction("OP_BEGIN_EXCEPT_STAR", offset);
        case OP_BEGIN_EXCEPT:"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("src/runtime/vm.c")
s=p.read_text(encoding="utf-8-sig")
old="""                vm.stackTop[-1] = remainder;
                push(matched);
                push(BOOL_VAL(!IS_NONE(matched)));"""
new="""                /* Compiler local variables bind the original catch slot.
                   Place matched first, remainder second so 'as e' refers
                   to the subgroup and not to the unmatched remainder. */
                vm.stackTop[-1] = matched;
                push(remainder);
                push(BOOL_VAL(!IS_NONE(matched)));"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""            case OP_BEGIN_EXCEPT: {
                vmPushActiveException(peek(0));"""
new="""            case OP_BEGIN_EXCEPT_STAR: {
                vmPushActiveException(peek(1));
                break;
            }
            case OP_BEGIN_EXCEPT: {
                vmPushActiveException(peek(0));"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("src/frontend/compiler_stmt.c")
s=p.read_text(encoding="utf-8-sig")
old="""        emitByte(OP_BEGIN_EXCEPT);

        if (hasVar) {
            addLocal(exVar);
            markInitialized();
        } else {
            // Pop the exception value from stack
            emitByte(OP_POP);
        }"""
new="""        emitByte(isStar ? OP_BEGIN_EXCEPT_STAR : OP_BEGIN_EXCEPT);

        if (hasVar) {
            addLocal(exVar);
            markInitialized();
        } else {
            /* An except-star handler keeps the unmatched remainder on the
               stack. Discard its matched group, not the remainder. */
            if (isStar) emitByte(OP_SWAP);
            emitByte(OP_POP);
        }"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""        block();
        emitByte(OP_END_EXCEPT);
        endScope();

        if (isStar) {"""
new="""        block();
        emitByte(OP_END_EXCEPT);
        /* When 'as e' exists, the first slot contains the matched group;
           swap it above the remainder so endScope pops only the subgroup. */
        if (isStar && hasVar) emitByte(OP_SWAP);
        endScope();

        if (isStar) {"""
assert s.count(old)==1
s=s.replace(old,new,1)
old="""                patchJump(nextExceptJump);
                emitByte(OP_POP);
            }
            patchJump(skipFalseCleanup);"""
new="""                patchJump(nextExceptJump);
                emitByte(OP_SWAP);
                emitByte(OP_POP);
            }
            patchJump(skipFalseCleanup);"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")
print("Corrected except-star group/remainder stack ordering and compiler local binding")
