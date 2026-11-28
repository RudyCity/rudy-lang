from pathlib import Path
p=Path("src/runtime/vm.c")
s=p.read_text(encoding="utf-8-sig")
start=s.index('            case OP_MATCH_EXCEPTION_STAR: {')
end=s.index('            case OP_BEGIN_EXCEPT: {',start)
old=s[start:end]
new="""            case OP_STAR_INIT: {
                /* Catch-stack initially has only exception. The pending
                   handler-raise list is a second GC-traced stack root. */
                ObjList* pending = newList();
                push(OBJ_VAL(pending));
                break;
            }
            case OP_MATCH_EXCEPTION_STAR: {
                uint8_t typeConst = READ_BYTE();
                Value typeVal = frame->closure->function->chunk.constants.values[typeConst];
                const char* pattern = IS_STRING(typeVal) ? AS_CSTRING(typeVal) : "";
                Value matched = NONE_VAL, remainder = NONE_VAL;
                /* Stack: exception, pending-list. */
                if (!vmSplitExceptionStar(peek(1), pattern, &matched, &remainder)) {
                    if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                Value pending = peek(0);
                vm.stackTop[-2] = matched;
                vm.stackTop[-1] = remainder;
                push(pending);
                push(BOOL_VAL(!IS_NONE(matched)));
                break;
            }
            case OP_STAR_DROP_MATCH: {
                /* matched,remainder,pending -> remainder,pending */
                Value remainder = vm.stackTop[-2], pending = vm.stackTop[-1];
                vm.stackTop[-3] = remainder;
                vm.stackTop[-2] = pending;
                --vm.stackTop;
                break;
            }
            case OP_STAR_ROTATE_MATCH: {
                /* matched,remainder,pending -> remainder,pending,matched.
                   Regular endScope() pops the now-top matched local. */
                Value match = vm.stackTop[-3];
                Value remainder = vm.stackTop[-2];
                Value pending = vm.stackTop[-1];
                vm.stackTop[-3] = remainder;
                vm.stackTop[-2] = pending;
                vm.stackTop[-1] = match;
                break;
            }
            case OP_STAR_APPEND_RAISE: {
                /* A clause threw: the inner OP_TRY restored the preserved
                   match/remainder/pending stack and pushed the new error. */
                Value raised = pop();
                gcProtectTemp(raised);
                Value pending = peek(0);
                if (!IS_LIST(pending)) {
                    gcPopTemps(1);
                    RUNTIME_ERROR("Invalid pending exception group state.");
                }
                listAppend(AS_LIST(pending), raised);
                gcPopTemps(1);
                break;
            }
            case OP_STAR_COMBINE: {
                /* remainder,pending -> aggregate-error-or-None.
                   Used before the legacy finally machinery. */
                Value aggregate = vmAggregateExceptionStar(peek(1), peek(0));
                CHECK_EXCEPTION_RAISED();
                vm.stackTop[-2] = aggregate;
                --vm.stackTop;
                break;
            }
            case OP_RAISE_STAR_REMAINDER: {
                Value aggregate = vmAggregateExceptionStar(peek(1), peek(0));
                CHECK_EXCEPTION_RAISED();
                gcProtectTemp(aggregate);
                vm.stackTop -= 2;
                if (!IS_NONE(aggregate)) {
                    raiseException(aggregate);
                    gcPopTemps(1);
                    if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                } else {
                    gcPopTemps(1);
                }
                break;
            }
            case OP_BEGIN_EXCEPT_STAR: {
                vmPushActiveException(peek(2));
                break;
            }
"""
assert old.count('OP_MATCH_EXCEPTION_STAR')==1
s=s[:start]+new+s[end:]
p.write_text(s,encoding="utf-8")
print("M17 VM stack protocols for pending except-star exceptions added")
