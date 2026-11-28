from pathlib import Path

p=Path("include/rudy/core/opcode.h")
s=p.read_text(encoding="utf-8-sig")
old="""    OP_MATCH_EXCEPTION_STAR,
    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT_STAR,"""
new="""    OP_MATCH_EXCEPTION_STAR,
    OP_STAR_INIT,
    OP_STAR_DROP_MATCH,
    OP_STAR_ROTATE_MATCH,
    OP_STAR_APPEND_RAISE,
    OP_STAR_COMBINE,
    OP_RAISE_STAR_REMAINDER,
    OP_BEGIN_EXCEPT_STAR,"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("src/core/chunk.c")
s=p.read_text(encoding="utf-8-sig")
old="""        case OP_MATCH_EXCEPTION_STAR: return byteInstruction("OP_MATCH_EXCEPTION_STAR", chunk, offset);
        case OP_RAISE_STAR_REMAINDER:"""
new="""        case OP_MATCH_EXCEPTION_STAR: return byteInstruction("OP_MATCH_EXCEPTION_STAR", chunk, offset);
        case OP_STAR_INIT: return simpleInstruction("OP_STAR_INIT", offset);
        case OP_STAR_DROP_MATCH: return simpleInstruction("OP_STAR_DROP_MATCH", offset);
        case OP_STAR_ROTATE_MATCH: return simpleInstruction("OP_STAR_ROTATE_MATCH", offset);
        case OP_STAR_APPEND_RAISE: return simpleInstruction("OP_STAR_APPEND_RAISE", offset);
        case OP_STAR_COMBINE: return simpleInstruction("OP_STAR_COMBINE", offset);
        case OP_RAISE_STAR_REMAINDER:"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("include/rudy/core/exceptions.h")
s=p.read_text(encoding="utf-8-sig")
old="""bool vmSplitExceptionStar(Value exception, const char* typePattern,
                          Value* matched, Value* remainder);"""
new=old+"""
Value vmAggregateExceptionStar(Value remainder, Value pending);"""
assert s.count(old)==1
p.write_text(s.replace(old,new,1),encoding="utf-8")

p=Path("src/core/exceptions.c")
s=p.read_text(encoding="utf-8")
needle="void vmPushActiveException(Value exVal) {"
assert s.count(needle)==1
helper="""/* Combine unhandled subgroups with exceptions raised by except-star
 * handlers. Returning a single newly raised exception preserves its class.
 * Multi-error aggregation preserves both sources without discarding either. */
Value vmAggregateExceptionStar(Value remainder, Value pending) {
    if (!IS_LIST(pending)) {
        runtimeError("RuntimeError: invalid except-star pending state");
        return NONE_VAL;
    }
    ObjList* raised = AS_LIST(pending);
    if (raised->items.count == 0) return remainder;
    if (raised->items.count == 1 && IS_NONE(remainder)) {
        return raised->items.values[0];
    }
    ObjList* combined = newList();
    push(OBJ_VAL(combined));
    if (!IS_NONE(remainder)) listAppend(combined, remainder);
    for (int i = 0; i < raised->items.count; ++i) {
        listAppend(combined, raised->items.values[i]);
    }
    Value message = OBJ_VAL(copyString("", 0));
    push(message);
    Value group = exceptionSubgroupFromList(message, combined);
    pop();
    pop();
    return vm.exceptionRaised ? NONE_VAL : group;
}

"""
p.write_text(s.replace(needle,helper+needle,1),encoding="utf-8")
print("M17 VM opcodes and exception aggregation primitive prepared")
