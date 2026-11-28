from pathlib import Path
p=Path("include/rudy/core/opcode.h")
s=p.read_text(encoding="utf-8-sig")
needle="""    OP_MATCH_EXCEPTION,
    OP_BEGIN_EXCEPT,"""
replacement="""    OP_MATCH_EXCEPTION,
    OP_MATCH_EXCEPTION_STAR,
    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT,"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
p.write_text(s,encoding="utf-8")

p=Path("src/core/chunk.c")
s=p.read_text(encoding="utf-8-sig")
needle="""        case OP_MATCH_EXCEPTION: return byteInstruction("OP_MATCH_EXCEPTION", chunk, offset);
        case OP_BEGIN_EXCEPT:"""
replacement="""        case OP_MATCH_EXCEPTION: return byteInstruction("OP_MATCH_EXCEPTION", chunk, offset);
        case OP_MATCH_EXCEPTION_STAR: return byteInstruction("OP_MATCH_EXCEPTION_STAR", chunk, offset);
        case OP_RAISE_STAR_REMAINDER: return simpleInstruction("OP_RAISE_STAR_REMAINDER", offset);
        case OP_BEGIN_EXCEPT:"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
p.write_text(s,encoding="utf-8")

p=Path("src/runtime/vm.c")
s=p.read_text(encoding="utf-8-sig")
needle="""            case OP_BEGIN_EXCEPT: {
                vmPushActiveException(peek(0));"""
replacement="""            case OP_MATCH_EXCEPTION_STAR: {
                uint8_t typeConst = READ_BYTE();
                Value typeVal = frame->closure->function->chunk.constants.values[typeConst];
                const char* pattern = IS_STRING(typeVal) ? AS_CSTRING(typeVal) : "";
                Value matched = NONE_VAL, remainder = NONE_VAL;
                if (!vmSplitExceptionStar(peek(0), pattern, &matched, &remainder)) {
                    if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                /* Stack: remaining group, matched group, match flag. A false
                   branch drops the matched-None; a true handler pops its
                   matched subgroup while preserving the remainder. */
                vm.stackTop[-1] = remainder;
                push(matched);
                push(BOOL_VAL(!IS_NONE(matched)));
                break;
            }
            case OP_RAISE_STAR_REMAINDER: {
                Value remaining = pop();
                if (!IS_NONE(remaining)) {
                    raiseException(remaining);
                    if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                }
                break;
            }
            case OP_BEGIN_EXCEPT: {
                vmPushActiveException(peek(0));"""
assert s.count(needle)==1
s=s.replace(needle,replacement,1)
p.write_text(s,encoding="utf-8")
print("Installed typed except-star partition and remainder propagation opcodes")
