#include "rudy/runtime/vm_internal.h"
#include "rudy/core/bigint.h"
#include "rudy/core/exceptions.h"
#include "rudy/runtime/jit.h"

InterpretResult run(void) {
    int targetFrameCount = vm.frameCount - 1;
    CallFrame* frame = &vm.frames[vm.frameCount - 1];

#define READ_BYTE() (*frame->ip++)
#define READ_SHORT() vmReadShort(frame)
#define READ_CONSTANT() (frame->closure->function->chunk.constants.values[READ_BYTE()])
#define READ_STRING() AS_STRING(READ_CONSTANT())
#define READ_SHORT_CONSTANT() (frame->closure->function->chunk.constants.values[READ_SHORT()])
#define READ_SHORT_STRING() AS_STRING(READ_SHORT_CONSTANT())

#define RUNTIME_ERROR(...) do { \
    runtimeError(__VA_ARGS__); \
    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; \
    frame = &vm.frames[vm.frameCount - 1]; \
    goto loop_start; \
} while (0)

#define CHECK_EXCEPTION_RAISED() do { \
    if (UNLIKELY(vm.exceptionRaised)) { \
        if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR; \
        frame = &vm.frames[vm.frameCount - 1]; \
        goto loop_start; \
    } \
} while (0)

    for (;;) {
    loop_start: ;
        if (UNLIKELY(vm.instructionLimit != 0)) {
            if (vm.instructionLimitHit) return INTERPRET_RUNTIME_ERROR;
            if (vm.instructionsExecuted >= vm.instructionLimit) {
                vm.instructionLimitHit = true;
                runtimeError("instruction limit exceeded (%llu instructions).",
                             (unsigned long long)vm.instructionLimit);
                return INTERPRET_RUNTIME_ERROR;
            }
            vm.instructionsExecuted++;
        }
        if (UNLIKELY(vm.exceptionRaised)) {
            /* A nested native->VM call can throw into a handler belonging
             * to its caller. Stop the *inner* run before executing the
             * outer handler, otherwise vmInvokeCallable pops an already
             * unwound stack and crashes. The caller's run will resume
             * precisely at the catch IP with exceptionRaised still set. */
            if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
            vm.exceptionRaised = false;
        }
        if (UNLIKELY(vm.stackTop >= vm.stack + STACK_MAX - 4)) {
            RUNTIME_ERROR("Stack overflow: Maximum stack depth exceeded (%d).", STACK_MAX);
        }
        if (UNLIKELY(g_jitRecorderState != 0)) jitRecordHook(frame);
        if (UNLIKELY(vm.isDebugging)) vmDebugHook(frame); /* P3-3 (Task 36): DAP hook */
        uint8_t instruction = READ_BYTE();
        switch (instruction) {
            case OP_CONSTANT: *vm.stackTop++ = READ_CONSTANT(); break;
            case OP_CONSTANT_16: {
                uint16_t constIdx = (uint16_t)(READ_BYTE() << 8);
                constIdx |= READ_BYTE();
                *vm.stackTop++ = frame->closure->function->chunk.constants.values[constIdx];
                break;
            }
            case OP_NONE:  *vm.stackTop++ = NONE_VAL; break;
            case OP_UNBOUND: *vm.stackTop++ = UNBOUND_VAL; break;
            case OP_TRUE:  *vm.stackTop++ = BOOL_VAL(true); break;
            case OP_FALSE: *vm.stackTop++ = BOOL_VAL(false); break;
            case OP_POP:   --vm.stackTop; break;
            case OP_DUP:   *vm.stackTop = *(vm.stackTop - 1); vm.stackTop++; break;
            case OP_SWAP: { Value a = vm.stackTop[-1]; vm.stackTop[-1] = vm.stackTop[-2]; vm.stackTop[-2] = a; break; }
            case OP_DUP_UNDER: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                vm.stackTop[-2] = b; vm.stackTop[-1] = a; *vm.stackTop++ = b;
                break;
            }
            case OP_DUP2: vm.stackTop[0] = vm.stackTop[-2]; vm.stackTop[1] = vm.stackTop[-1]; vm.stackTop += 2; break;

            case OP_GET_LOCAL: {
                uint8_t slot = READ_BYTE();
                Value value = frame->slots[slot];
                if (UNLIKELY(IS_UNBOUND(value))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment");
                *vm.stackTop++ = value;
                break;
            }
            case OP_GET_LOCAL_0: if (UNLIKELY(IS_UNBOUND(frame->slots[0]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[0]; break; case OP_GET_LOCAL_1: if (UNLIKELY(IS_UNBOUND(frame->slots[1]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[1]; break; case OP_GET_LOCAL_2: if (UNLIKELY(IS_UNBOUND(frame->slots[2]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[2]; break; case OP_GET_LOCAL_3: if (UNLIKELY(IS_UNBOUND(frame->slots[3]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[3]; break;
            case OP_GET_LOCAL_4: if (UNLIKELY(IS_UNBOUND(frame->slots[4]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[4]; break; case OP_GET_LOCAL_5: if (UNLIKELY(IS_UNBOUND(frame->slots[5]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[5]; break; case OP_GET_LOCAL_6: if (UNLIKELY(IS_UNBOUND(frame->slots[6]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[6]; break; case OP_GET_LOCAL_7: if (UNLIKELY(IS_UNBOUND(frame->slots[7]))) RUNTIME_ERROR("UnboundLocalError: local variable referenced before assignment"); *vm.stackTop++ = frame->slots[7]; break;
            case OP_SET_LOCAL: { uint8_t slot = READ_BYTE(); frame->slots[slot] = *(vm.stackTop - 1); break; }
            case OP_SET_LOCAL_0: frame->slots[0] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_1: frame->slots[1] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_2: frame->slots[2] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_3: frame->slots[3] = *(vm.stackTop - 1); break;
            case OP_SET_LOCAL_4: frame->slots[4] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_5: frame->slots[5] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_6: frame->slots[6] = *(vm.stackTop - 1); break; case OP_SET_LOCAL_7: frame->slots[7] = *(vm.stackTop - 1); break;
            case OP_SET_LOCAL_POP_0: frame->slots[0] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_1: frame->slots[1] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_2: frame->slots[2] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_3: frame->slots[3] = *(--vm.stackTop); break;
            case OP_SET_LOCAL_POP_4: frame->slots[4] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_5: frame->slots[5] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_6: frame->slots[6] = *(--vm.stackTop); break; case OP_SET_LOCAL_POP_7: frame->slots[7] = *(--vm.stackTop); break;
            case OP_SET_LOCAL_POP: { uint8_t slot = READ_BYTE(); frame->slots[slot] = *(--vm.stackTop); break; }
            case OP_INCR_LOCAL: {
                uint8_t slot = READ_BYTE();
                if (IS_INT(frame->slots[slot])) frame->slots[slot].as.integer++;
                else if (IS_FLOAT(frame->slots[slot])) frame->slots[slot].as.number += 1.0;
                else if (IS_STRING(frame->slots[slot])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" += 1 -> "a1". */
                    ObjString* s = AS_STRING(frame->slots[slot]);
                    /* KI-3 (P1-7 full): appending to a cons accumulator stays O(1). */
                    if (s->isCons) {
                        ObjString* res = newConsString(s, copyCString("1"));
                        if (res == NULL) RUNTIME_ERROR("String result too long.");
                        frame->slots[slot] = OBJ_VAL(res);
                        break;
                    }
                    int len = s->length + 1;
                    if (len <= RUDY_SSO_MAX) {
                        char ssoBuf[16];
                        if (s->length > 0) memcpy(ssoBuf, objStringChars(s), s->length);
                        ssoBuf[s->length] = '1';
                        ssoBuf[len] = '\0';
                        frame->slots[slot] = OBJ_VAL(copyDynamicString(ssoBuf, len));
                    } else {
                        char* chars = ALLOCATE(char, len + 1);
                        memcpy(chars, objStringChars(s), s->length);
                        chars[s->length] = '1';
                        chars[len] = '\0';
                        frame->slots[slot] = OBJ_VAL(takeDynamicString(chars, len));
                    }
                }
                else RUNTIME_ERROR("Unsupported operand type(s) for += 1.");
                break;
            }
            case OP_DECR_LOCAL: {
                uint8_t slot = READ_BYTE();
                if (IS_INT(frame->slots[slot])) frame->slots[slot].as.integer--;
                else if (IS_FLOAT(frame->slots[slot])) frame->slots[slot].as.number -= 1.0;
                else RUNTIME_ERROR("Unsupported operand type(s) for -= 1.");
                break;
            }
            case OP_CONCAT_LOCAL: {
                uint8_t slot = READ_BYTE();
                uint8_t cnt = READ_BYTE();
                if (!vmExecuteConcatLocal(frame->slots[slot], cnt)) {
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_GET_GLOBAL_SLOT: { uint8_t slot = READ_BYTE(); push(vm.globalSlots[slot]); break; }
            case OP_SET_GLOBAL_SLOT: { uint8_t slot = READ_BYTE(); vm.globalSlots[slot] = peek(0); break; }
            case OP_GET_GLOBAL:
            case OP_GET_GLOBAL_16: {
                ObjString* name = (instruction == OP_GET_GLOBAL_16) ? READ_SHORT_STRING() : READ_STRING();
                Table* g = (frame->globals != NULL) ? frame->globals : &vm.globals;
                if (LIKELY(g == &vm.globals && name->cachedGlobalVersion == vm.globalsVersion && name->cachedGlobalEntry != NULL)) {
                    Entry* entry = (Entry*)name->cachedGlobalEntry;
                    if (LIKELY(entry->key == name)) { *vm.stackTop++ = entry->value; break; }
                }
                Entry* entry = tableFindEntry(g, name);
                if (entry == NULL || entry->key == NULL) {
                    if (g != &vm.globals) entry = tableFindEntry(&vm.globals, name);
                    if (entry == NULL || entry->key == NULL) {
                        RUNTIME_ERROR("Undefined variable '%s'.", objStringChars(name));
                    }
                }
                if (g == &vm.globals) { name->cachedGlobalEntry = entry; name->cachedGlobalVersion = vm.globalsVersion; }
                *vm.stackTop++ = entry->value;
                break;
            }
            case OP_DEFINE_GLOBAL:
            case OP_DEFINE_GLOBAL_16: {
                ObjString* name = (instruction == OP_DEFINE_GLOBAL_16) ? READ_SHORT_STRING() : READ_STRING();
                Table* g = (frame->globals != NULL) ? frame->globals : &vm.globals;
                tableSet(g, name, peek(0));
                vm.globalsVersion++;
                if (g == &vm.globals) { name->cachedGlobalEntry = tableFindEntry(&vm.globals, name); name->cachedGlobalVersion = vm.globalsVersion; }
                pop();
                break;
            }
            case OP_SET_GLOBAL:
            case OP_SET_GLOBAL_16: {
                ObjString* name = (instruction == OP_SET_GLOBAL_16) ? READ_SHORT_STRING() : READ_STRING();
                Table* g = (frame->globals != NULL) ? frame->globals : &vm.globals;
                if (g == &vm.globals && name->cachedGlobalVersion == vm.globalsVersion && name->cachedGlobalEntry != NULL) {
                    Entry* entry = (Entry*)name->cachedGlobalEntry;
                    if (entry->key == name) { entry->value = *(vm.stackTop - 1); break; }
                }
                tableSet(g, name, *(vm.stackTop - 1));
                vm.globalsVersion++;
                if (g == &vm.globals) { name->cachedGlobalEntry = tableFindEntry(&vm.globals, name); name->cachedGlobalVersion = vm.globalsVersion; }
                break;
            }
            case OP_GET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                Value value = *frame->closure->upvalues[slot]->location;
                if (UNLIKELY(IS_UNBOUND(value))) RUNTIME_ERROR("NameError: free variable referenced before assignment");
                push(value);
                break;
            }
            case OP_SET_UPVALUE: {
                uint8_t slot = READ_BYTE();
                *frame->closure->upvalues[slot]->location = peek(0);
                /* C-1: barrier — upvalue is a slot in a closure, may be young. */
                gcWriteBarrier((Obj*)frame->closure, peek(0));
                break;
            }

            case OP_IS:
            case OP_IS_NOT: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                bool same = false;
                if (a.type == b.type) {
                    switch (a.type) {
                        case VAL_NONE: same = true; break;
                        case VAL_UNBOUND: same = true; break;
                        case VAL_BOOL: same = AS_BOOL(a) == AS_BOOL(b); break;
                        case VAL_FLOAT: same = AS_FLOAT(a) == AS_FLOAT(b); break;
                        case VAL_OBJ: same = AS_OBJ(a) == AS_OBJ(b); break;
                        /* Rudy's unboxed ints do not retain CPython PyObject
                           allocation identity. This is an approximation for
                           immutable int values until boxed numeric identity. */
                        case VAL_INT: same = AS_INT(a) == AS_INT(b); break;
                        default: break;
                    }
                }
                vm.stackTop[-2] = BOOL_VAL(instruction == OP_IS ? same : !same);
                vm.stackTop--;
                break;
            }
            case OP_EQUAL: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INSTANCE(a) || IS_INSTANCE(b)) {
                    if (!vmExecuteEqual()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    break;
                }
                if (a.type == b.type) {
                    if (a.type == VAL_INT) { vm.stackTop[-2] = BOOL_VAL(a.as.integer == b.as.integer); vm.stackTop--; break; }
                    if (a.type == VAL_BOOL) { vm.stackTop[-2] = BOOL_VAL(a.as.boolean == b.as.boolean); vm.stackTop--; break; }
                    if (a.type == VAL_NONE) { vm.stackTop[-2] = BOOL_VAL(true); vm.stackTop--; break; }
                    if (a.type == VAL_OBJ && a.as.obj == b.as.obj) { vm.stackTop[-2] = BOOL_VAL(true); vm.stackTop--; break; }
                }
                vm.stackTop[-2] = BOOL_VAL(valuesEqual(a, b));
                vm.stackTop--;
                break;
            }
            case OP_NOT_EQUAL: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INSTANCE(a) || IS_INSTANCE(b)) {
                    if (!vmExecuteNotEqual()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                    break;
                }
                if (a.type == b.type) {
                    if (a.type == VAL_INT) { vm.stackTop[-2] = BOOL_VAL(a.as.integer != b.as.integer); vm.stackTop--; break; }
                    if (a.type == VAL_BOOL) { vm.stackTop[-2] = BOOL_VAL(a.as.boolean != b.as.boolean); vm.stackTop--; break; }
                    if (a.type == VAL_NONE) { vm.stackTop[-2] = BOOL_VAL(false); vm.stackTop--; break; }
                }
                vm.stackTop[-2] = BOOL_VAL(!valuesEqual(a, b));
                vm.stackTop--;
                break;
            }
            case OP_GREATER: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.integer > b.as.integer); vm.stackTop--; break; }
                if (IS_FLOAT(a) && IS_FLOAT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.number > b.as.number); vm.stackTop--; break; }
                if (!vmExecuteGreater()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_GREATER_EQUAL: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.integer >= b.as.integer); vm.stackTop--; break; }
                if (IS_FLOAT(a) && IS_FLOAT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.number >= b.as.number); vm.stackTop--; break; }
                if (!vmExecuteGreaterEqual()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_LESS: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.integer < b.as.integer); vm.stackTop--; break; }
                if (IS_FLOAT(a) && IS_FLOAT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.number < b.as.number); vm.stackTop--; break; }
                if (!vmExecuteLess()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_LESS_EQUAL: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.integer <= b.as.integer); vm.stackTop--; break; }
                if (IS_FLOAT(a) && IS_FLOAT(b)) { vm.stackTop[-2] = BOOL_VAL(a.as.number <= b.as.number); vm.stackTop--; break; }
                if (!vmExecuteLessEqual()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_ADD: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) {
                    int64_t sum;
                    if (!addInt64Overflow(a.as.integer, b.as.integer, &sum)) {
                        vm.stackTop[-2].as.integer = sum;
                        vm.stackTop--;
                        break;
                    }
                }
                if (a.type == VAL_FLOAT && b.type == VAL_FLOAT) { vm.stackTop[-2] = FLOAT_VAL(a.as.number + b.as.number); vm.stackTop--; break; }
                if (IS_NUMBER(a) && IS_NUMBER(b)) { vm.stackTop[-2] = FLOAT_VAL(AS_NUMBER(a) + AS_NUMBER(b)); vm.stackTop--; break; }
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    int64_t sum;
                    if (!addInt64Overflow(va, vb, &sum)) {
                        vm.stackTop[-2] = INT_VAL(sum);
                        vm.stackTop--;
                        break;
                    }
                }
                if (!vmExecuteAdd()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SUBTRACT: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) {
                    int64_t diff;
                    if (!subInt64Overflow(a.as.integer, b.as.integer, &diff)) {
                        vm.stackTop[-2].as.integer = diff;
                        vm.stackTop--;
                        break;
                    }
                }
                if (a.type == VAL_FLOAT && b.type == VAL_FLOAT) { vm.stackTop[-2] = FLOAT_VAL(a.as.number - b.as.number); vm.stackTop--; break; }
                if (IS_NUMBER(a) && IS_NUMBER(b)) { vm.stackTop[-2] = FLOAT_VAL(AS_NUMBER(a) - AS_NUMBER(b)); vm.stackTop--; break; }
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    int64_t diff;
                    if (!subInt64Overflow(va, vb, &diff)) {
                        vm.stackTop[-2] = INT_VAL(diff);
                        vm.stackTop--;
                        break;
                    }
                }
                if (!vmExecuteSubtract()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_MULTIPLY: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (LIKELY(a.type == VAL_INT && b.type == VAL_INT)) {
                    int64_t prod;
                    if (!mulInt64Overflow(a.as.integer, b.as.integer, &prod)) {
                        vm.stackTop[-2] = INT_VAL(prod);
                        vm.stackTop--;
                        break;
                    }
                }
                if (a.type == VAL_FLOAT && b.type == VAL_FLOAT) { vm.stackTop[-2] = FLOAT_VAL(a.as.number * b.as.number); vm.stackTop--; break; }
                if (IS_NUMBER(a) && IS_NUMBER(b)) { vm.stackTop[-2] = FLOAT_VAL(AS_NUMBER(a) * AS_NUMBER(b)); vm.stackTop--; break; }
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    int64_t prod;
                    if (!mulInt64Overflow(va, vb, &prod)) {
                        vm.stackTop[-2] = INT_VAL(prod);
                        vm.stackTop--;
                        break;
                    }
                }
                if (!vmExecuteMultiply()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_DIVIDE: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if (IS_INT(a) && IS_INT(b) && b.as.integer != 0) { vm.stackTop[-2] = FLOAT_VAL((double)a.as.integer / (double)b.as.integer); vm.stackTop--; break; }
                if (IS_FLOAT(a) && IS_FLOAT(b) && b.as.number != 0.0) { vm.stackTop[-2] = FLOAT_VAL(a.as.number / b.as.number); vm.stackTop--; break; }
                if (!vmExecuteDivide()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_MODULO: {
                Value b = vm.stackTop[-1];
                Value a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t av = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t bv = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    if (bv == 0) {
                        runtimeError("ZeroDivisionError: integer modulo by zero");
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    /* KI-9: Python %% takes the divisor's sign; C %% truncates
                     * toward zero. INT64_MIN %% -1 is mathematically 0 (C UB),
                     * so special-case it. */
                    int64_t m = (av == INT64_MIN && bv == -1) ? 0 : av % bv;
                    if (m != 0 && ((m < 0) != (bv < 0))) m += bv;
                    vm.stackTop[-2] = INT_VAL(m);
                    vm.stackTop--;
                    break;
                }
                if (!vmExecuteModulo()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_POWER: {
                if (!vmExecutePower()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_MATMUL: {
                if (!vmExecuteMatmul()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_FLOOR_DIVIDE: {
                Value b = vm.stackTop[-1]; Value a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t av = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t bv = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    if (bv == 0) {
                        runtimeError("ZeroDivisionError: integer division by zero");
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    if (av == INT64_MIN && bv == -1) {
                        /* 2^63 overflows int64; delegate to BigInt */
                    } else {
                        int64_t res = av / bv; int64_t rem = av % bv;
                        if ((av ^ bv) < 0 && rem != 0) res--;
                        vm.stackTop[-2] = INT_VAL(res); vm.stackTop--; break;
                    }
                }
                if (!vmExecuteFloorDivide()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_BIT_AND: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    vm.stackTop[-2] = INT_VAL(va & vb); vm.stackTop--; break;
                }
                if (!vmExecuteBitAnd()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_BIT_OR: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    vm.stackTop[-2] = INT_VAL(va | vb); vm.stackTop--; break;
                }
                if (!vmExecuteBitOr()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_BIT_XOR: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    vm.stackTop[-2] = INT_VAL(va ^ vb); vm.stackTop--; break;
                }
                if (!vmExecuteBitXor()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_BIT_NOT: {
                Value a = vm.stackTop[-1];
                if (IS_INT(a)) { vm.stackTop[-1] = INT_VAL(~a.as.integer); break; }
                if (IS_BOOL(a)) { vm.stackTop[-1] = INT_VAL(~(int64_t)(a.as.boolean ? 1 : 0)); break; }
                if (!vmExecuteBitNot()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SHIFT_LEFT: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    if (vb == 0) {
                        vm.stackTop[-2] = INT_VAL(va); vm.stackTop--; break;
                    }
                    if (va == 0) {
                        if (vb >= 0) { vm.stackTop[-2] = INT_VAL(0); vm.stackTop--; break; }
                    } else if (vb > 0 && vb < 63) {
                        if (va > 0 && va <= (INT64_MAX >> vb)) {
                            vm.stackTop[-2] = INT_VAL((int64_t)((uint64_t)va << vb)); vm.stackTop--; break;
                        } else if (va < 0 && va >= (INT64_MIN >> vb)) {
                            vm.stackTop[-2] = INT_VAL((int64_t)((uint64_t)va << vb)); vm.stackTop--; break;
                        }
                    }
                }
                if (!vmExecuteShiftLeft()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SHIFT_RIGHT: {
                Value b = vm.stackTop[-1], a = vm.stackTop[-2];
                if ((a.type == VAL_INT || a.type == VAL_BOOL) && (b.type == VAL_INT || b.type == VAL_BOOL)) {
                    int64_t va = (a.type == VAL_INT) ? a.as.integer : (int64_t)(a.as.boolean ? 1 : 0);
                    int64_t vb = (b.type == VAL_INT) ? b.as.integer : (int64_t)(b.as.boolean ? 1 : 0);
                    if (vb >= 0 && vb < 64) {
                        vm.stackTop[-2] = INT_VAL(va >> vb); vm.stackTop--; break;
                    }
                }
                if (!vmExecuteShiftRight()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_NOT:
                vm.stackTop[-1] = BOOL_VAL(!isTruthy(vm.stackTop[-1]));
                break;

            case OP_NEGATE: {
                Value* top = &vm.stackTop[-1];
                if (IS_BIGINT(*top)) {
                    *top = bigIntToCanonicalValue(bigIntNegate(AS_BIGINT(*top)));
                } else if (IS_INT(*top)) {
                    int64_t v = top->as.integer;
                    if (v == INT64_MIN) {
                        *top = bigIntToCanonicalValue(bigIntNegate(bigIntFromInt64(INT64_MIN)));
                    } else {
                        top->as.integer = -v;
                    }
                } else if (IS_FLOAT(*top)) {
                    top->as.number = -top->as.number;
                } else if (IS_BOOL(*top)) {
                    *top = INT_VAL(top->as.boolean ? -1 : 0);
                } else if (IS_TENSOR(*top)) {
                    *top = OBJ_VAL(autogradNeg(AS_TENSOR(*top)));
                } else {
                    RUNTIME_ERROR("Operand must be a number or tensor.");
                }
                break;
            }

            case OP_JUMP: {
                uint16_t offset = READ_SHORT();
                frame->ip += offset;
                break;
            }
            case OP_JUMP_IF_FALSE: {
                uint16_t offset = READ_SHORT();
                Value top = vm.stackTop[-1];
                if (LIKELY(top.type == VAL_BOOL) ? !top.as.boolean : (top.type == VAL_INT ? top.as.integer == 0 : !isTruthy(top))) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_POP_JUMP_IF_FALSE: {
                uint16_t offset = READ_SHORT();
                Value top = *(--vm.stackTop);
                if (LIKELY(top.type == VAL_BOOL) ? !top.as.boolean : (top.type == VAL_INT ? top.as.integer == 0 : !isTruthy(top))) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_JUMP_IF_NOT_LESS_INT_2: {
                uint16_t offset = READ_SHORT();
                Value a = *(--vm.stackTop);
                if (LIKELY(a.type == VAL_INT)) {
                    if (a.as.integer >= 2) frame->ip += offset;
                } else if (IS_NUMBER(a)) {
                    if (AS_NUMBER(a) >= 2.0) frame->ip += offset;
                }
                break;
            }
#define FUSED_JUMP_OP(op, cond, numCond, strCond) \
            case op: { \
                uint16_t offset = READ_SHORT(); \
                Value b = *(--vm.stackTop); \
                Value a = *(--vm.stackTop); \
                if (a.type == VAL_INT && b.type == VAL_INT) { \
                    if (cond) frame->ip += offset; \
                } else if (IS_NUMBER(a) && IS_NUMBER(b)) { \
                    if (numCond) frame->ip += offset; \
                } else if (IS_STRING(a) && IS_STRING(b)) { \
                    /* KI-13: lexicographic compare in the fused path too */ \
                    const char* sa = AS_CSTRING(a); \
                    const char* sb = AS_CSTRING(b); \
                    if (strCond) frame->ip += offset; \
                } else if (!valuesEqual(a, b)) { \
                    frame->ip += offset; \
                } \
                break; \
            }
            /* KI-13: strCond is the negation of the relational test on strcmp */
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER, a.as.integer <= b.as.integer, AS_NUMBER(a) <= AS_NUMBER(b), strcmp(sa, sb) <= 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS, a.as.integer >= b.as.integer, AS_NUMBER(a) >= AS_NUMBER(b), strcmp(sa, sb) >= 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_GREATER_EQUAL, a.as.integer < b.as.integer, AS_NUMBER(a) < AS_NUMBER(b), strcmp(sa, sb) < 0)
            FUSED_JUMP_OP(OP_JUMP_IF_NOT_LESS_EQUAL, a.as.integer > b.as.integer, AS_NUMBER(a) > AS_NUMBER(b), strcmp(sa, sb) > 0)
#undef FUSED_JUMP_OP
            case OP_JUMP_IF_NOT_EQUAL: {
                uint16_t offset = READ_SHORT();
                Value b = *(--vm.stackTop);
                Value a = *(--vm.stackTop);
                if (a.type == VAL_INT && b.type == VAL_INT) {
                    if (a.as.integer != b.as.integer) frame->ip += offset;
                } else if (a.type == VAL_BOOL && b.type == VAL_BOOL) {
                    if (a.as.boolean != b.as.boolean) frame->ip += offset;
                } else if (!(a.type == VAL_OBJ && b.type == VAL_OBJ && a.as.obj == b.as.obj) && !valuesEqual(a, b)) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_JUMP_IF_TRUE: {
                uint16_t offset = READ_SHORT();
                Value top = vm.stackTop[-1];
                if (top.type == VAL_BOOL ? top.as.boolean : isTruthy(top)) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_LOOP: {
                uint16_t offset = READ_SHORT();
                /* P3-1: hot-loop counter / trace execution. */
                if (UNLIKELY(g_jitEnabled) && jitBackEdgeHook(frame, frame->ip - offset)) break;
                frame->ip -= offset;
                break;
            }
            case OP_FOR_RANGE_NEXT: {
                uint8_t varSlot = READ_BYTE();
                uint8_t stopSlot = READ_BYTE();
                uint16_t offset = READ_SHORT();
                if (frame->slots[varSlot].as.integer >= frame->slots[stopSlot].as.integer) {
                    frame->ip += offset;
                }
                break;
            }
            case OP_INCR_LOOP: {
                uint8_t varSlot = READ_BYTE();
                uint8_t stopSlot = READ_BYTE();
                uint16_t offset = READ_SHORT();
                /* P3-1: hot-loop counter / trace execution. */
                if (UNLIKELY(g_jitEnabled) && jitBackEdgeHook(frame, frame->ip - offset)) break;
                if (++frame->slots[varSlot].as.integer < frame->slots[stopSlot].as.integer) {
                    frame->ip -= offset;
                }
                break;
            }

            case OP_CALL: {
                int argCount = READ_BYTE();
                Value callee = vm.stackTop[-argCount - 1];
                if (IS_OBJ(callee) && OBJ_TYPE(callee) == OBJ_CLOSURE) {
                    ObjClosure* cl = AS_CLOSURE(callee);
                    if (argCount == cl->function->arity && cl->function->kwOnlyStart < 0 &&
                        !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                        frame = &vm.frames[vm.frameCount++];
                        frame->closure = cl; frame->ip = cl->function->chunk.code; frame->slots = vm.stackTop - argCount - 1; frame->globals = (cl->module != NULL) ? &cl->module->globals : &vm.globals;
                        break;
                    }
                }
                if (!callValue(callee, argCount)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_0: {
                Value callee = vm.stackTop[-1];
                if (LIKELY(callee.type == VAL_OBJ)) {
                    Obj* calleeObj = callee.as.obj;
                    if (LIKELY(calleeObj->type == OBJ_CLOSURE)) {
                        ObjClosure* cl = (ObjClosure*)calleeObj;
                        if (LIKELY(cl->function->arity == 0 && cl->function->kwOnlyStart < 0 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX)) {
                            vm.frameCount++; frame++;
                            frame->closure = cl; frame->ip = cl->function->chunk.code; frame->slots = vm.stackTop - 1; frame->globals = (cl->module != NULL) ? &cl->module->globals : &vm.globals;
                            break;
                        }
                    } else if (calleeObj->type == OBJ_NATIVE) {
                        ObjNative* nat = (ObjNative*)calleeObj;
                        if (nat->arity == 0 || nat->arity == -1) {
                            Value res = nat->function(0, vm.stackTop);
                            if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                            CHECK_EXCEPTION_RAISED();
                            vm.stackTop[-1] = res;
                            break;
                        }
                    }
                }
                if (!callValue(callee, 0)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_1: {
                Value callee = vm.stackTop[-2];
                if (LIKELY(callee.type == VAL_OBJ)) {
                    Obj* calleeObj = callee.as.obj;
                    if (LIKELY(calleeObj->type == OBJ_CLOSURE)) {
                        ObjClosure* cl = (ObjClosure*)calleeObj;
                        if (LIKELY(cl->function->arity == 1 && cl->function->kwOnlyStart < 0 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX)) {
                            vm.frameCount++; frame++;
                            frame->closure = cl; frame->ip = cl->function->chunk.code; frame->slots = vm.stackTop - 2; frame->globals = (cl->module != NULL) ? &cl->module->globals : &vm.globals;
                            break;
                        }
                    } else if (calleeObj->type == OBJ_NATIVE) {
                        ObjNative* nat = (ObjNative*)calleeObj;
                        if (nat->arity == 1 || nat->arity == -1) {
                            Value res = nat->function(1, vm.stackTop - 1);
                            if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                            CHECK_EXCEPTION_RAISED();
                            vm.stackTop[-2] = res;
                            vm.stackTop--;
                            break;
                        }
                    }
                }
                if (!callValue(callee, 1)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_2: {
                Value callee = vm.stackTop[-3];
                if (IS_OBJ(callee)) {
                    ObjType type = OBJ_TYPE(callee);
                    if (type == OBJ_CLOSURE) {
                        ObjClosure* cl = AS_CLOSURE(callee);
                        if (cl->function->arity == 2 && cl->function->kwOnlyStart < 0 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                            vm.frameCount++; frame++;
                            frame->closure = cl; frame->ip = cl->function->chunk.code; frame->slots = vm.stackTop - 3; frame->globals = (cl->module != NULL) ? &cl->module->globals : &vm.globals;
                            break;
                        }
                    } else if (type == OBJ_NATIVE) {
                        ObjNative* nat = AS_NATIVE(callee);
                        if (nat->arity == 2 || nat->arity == -1) {
                            Value res = nat->function(2, vm.stackTop - 2);
                            if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                            CHECK_EXCEPTION_RAISED();
                            vm.stackTop[-3] = res;
                            vm.stackTop -= 2;
                            break;
                        }
                    }
                }
                if (!callValue(callee, 2)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_3: {
                Value callee = vm.stackTop[-4];
                if (IS_OBJ(callee)) {
                    ObjType type = OBJ_TYPE(callee);
                    if (type == OBJ_CLOSURE) {
                        ObjClosure* cl = AS_CLOSURE(callee);
                        if (cl->function->arity == 3 && cl->function->kwOnlyStart < 0 && !cl->function->isGenerator && vm.frameCount < FRAMES_MAX) {
                            vm.frameCount++; frame++;
                            frame->closure = cl; frame->ip = cl->function->chunk.code; frame->slots = vm.stackTop - 4; frame->globals = (cl->module != NULL) ? &cl->module->globals : &vm.globals;
                            break;
                        }
                    } else if (type == OBJ_NATIVE) {
                        ObjNative* nat = AS_NATIVE(callee);
                        if (nat->arity == 3 || nat->arity == -1) {
                            Value res = nat->function(3, vm.stackTop - 3);
                            if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                            CHECK_EXCEPTION_RAISED();
                            vm.stackTop[-4] = res;
                            vm.stackTop -= 3;
                            break;
                        }
                    }
                }
                if (!callValue(callee, 3)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_CALL_VARARGS:
                if (!vmExecuteCallVarargs(READ_BYTE())) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            case OP_CALL_KW:
                if (!vmExecuteCallKw(READ_BYTE())) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            case OP_CLOSURE:
            case OP_CLOSURE_16: {
                ObjFunction* function = AS_FUNCTION((instruction == OP_CLOSURE_16) ? READ_SHORT_CONSTANT() : READ_CONSTANT());
                ObjClosure* closure = newClosure(function);
                closure->module = frame->closure ? frame->closure->module : NULL;
                push(OBJ_VAL(closure));

                for (int i = 0; i < closure->upvalueCount; i++) {
                    uint8_t isLocal = READ_BYTE();
                    uint8_t index = READ_BYTE();
                    if (isLocal) {
                        closure->upvalues[i] = captureUpvalue(frame->slots + index);
                    } else {
                        closure->upvalues[i] = frame->closure->upvalues[index];
                    }
                }
                break;
            }
            case OP_CLOSE_UPVALUE:
                closeUpvalues(vm.stackTop - 1);
                pop();
                break;
            case OP_RETURN: {
                Value result = vm.stackTop[-1];
                if (UNLIKELY(vm.openUpvalues != NULL)) closeUpvalues(frame->slots);
                bool isGen = UNLIKELY(frame->closure->function->isGenerator);
                if (isGen) {
                    if (frame->generator != NULL) frame->generator->isCompleted = true;
                    else if (IS_GENERATOR(frame->slots[0])) AS_GENERATOR(frame->slots[0])->isCompleted = true;
                }
                vm.frameCount--;
                while (vm.tryHandlerCount > 0 && vm.tryHandlers[vm.tryHandlerCount - 1].frameIndex > vm.frameCount) {
                    vm.tryHandlerCount--;
                }
                frame->slots[0] = result;
                vm.stackTop = frame->slots + 1;
                if (isGen || UNLIKELY(vm.frameCount <= targetFrameCount)) return INTERPRET_OK;
                frame--;
                break;
            }
            case OP_YIELD: {
                Value yieldVal = pop();
                ObjGenerator* gen = frame->generator;
                if (gen == NULL && IS_GENERATOR(frame->slots[0])) gen = AS_GENERATOR(frame->slots[0]);
                if (gen != NULL) {
                    gen->ipOffset = (int)(frame->ip - frame->closure->function->chunk.code);
                    int currentSlots = (int)(vm.stackTop - frame->slots);
                    if (currentSlots > gen->slotCount) {
                        gen->frameSlots = GROW_ARRAY(Value, gen->frameSlots, gen->slotCount, currentSlots);
                        gen->slotCount = currentSlots;
                    }
                    for (int i = 0; i < currentSlots; i++) {
                        gen->frameSlots[i] = frame->slots[i];
                    }
                }

                closeUpvalues(frame->slots);
                vm.frameCount--;
                vm.stackTop = frame->slots;
                push(yieldVal);
                return INTERPRET_OK;
            }
            case OP_AWAIT: {
                Value target = peek(0);
                if (IS_CLOSURE(target)) {
                    ObjClosure* cl = AS_CLOSURE(target);
                    if (cl->function->arity == 0) {
                        if (!vmCall(cl, 0)) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                    }
                } else if (IS_TASK(target)) {
                    pop();
                    ObjTask* t = AS_TASK(target);
                    push(t->result);
                }
                break;
            }
            case OP_SUB_INT_1:
                if (IS_BIGINT(vm.stackTop[-1])) {
                    push(INT_VAL(1));
                    if (!vmExecuteSubtract()) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    break;
                }
                if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer - (uint64_t)1); /* KI-12: wrap */
                else if (vm.stackTop[-1].type == VAL_BOOL) vm.stackTop[-1] = INT_VAL(vm.stackTop[-1].as.boolean ? 0 : -1);
                else if (IS_STRING(vm.stackTop[-1])) RUNTIME_ERROR("Unsupported operand type(s) for -: 'str' and 'int'.");
                else vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) - 1.0);
                break;
            case OP_SUB_INT_2:
                if (IS_BIGINT(vm.stackTop[-1])) {
                    push(INT_VAL(2));
                    if (!vmExecuteSubtract()) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    break;
                }
                if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer - (uint64_t)2); /* KI-12: wrap */
                else if (vm.stackTop[-1].type == VAL_BOOL) vm.stackTop[-1] = INT_VAL(vm.stackTop[-1].as.boolean ? -1 : -2);
                else vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) - 2.0);
                break;
            case OP_ADD_INT_1:
                if (IS_BIGINT(vm.stackTop[-1])) {
                    push(INT_VAL(1));
                    if (!vmExecuteAdd()) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    break;
                }
                if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1].as.integer = (int64_t)((uint64_t)vm.stackTop[-1].as.integer + (uint64_t)1); /* KI-12: wrap */
                else if (vm.stackTop[-1].type == VAL_BOOL) vm.stackTop[-1] = INT_VAL(vm.stackTop[-1].as.boolean ? 2 : 1);
                else if (IS_STRING(vm.stackTop[-1])) {
                    /* Align with vmExecuteAdd STRING+INT: "a" + 1 -> "a1". */
                    ObjString* s = AS_STRING(vm.stackTop[-1]);
                    /* KI-3 (P1-7 full): appending to a cons accumulator stays O(1). */
                    if (s->isCons) {
                        ObjString* res = newConsString(s, copyCString("1"));
                        if (res == NULL) RUNTIME_ERROR("String result too long.");
                        vm.stackTop[-1] = OBJ_VAL(res);
                        break;
                    }
                    int len = s->length + 1;
                    if (len <= RUDY_SSO_MAX) {
                        char ssoBuf[16];
                        if (s->length > 0) memcpy(ssoBuf, objStringChars(s), s->length);
                        ssoBuf[s->length] = '1';
                        ssoBuf[len] = '\0';
                        vm.stackTop[-1] = OBJ_VAL(copyDynamicString(ssoBuf, len));
                    } else {
                        char* chars = ALLOCATE(char, len + 1);
                        memcpy(chars, objStringChars(s), s->length);
                        chars[s->length] = '1';
                        chars[len] = '\0';
                        vm.stackTop[-1] = OBJ_VAL(takeDynamicString(chars, len));
                    }
                }
                else vm.stackTop[-1] = FLOAT_VAL(AS_NUMBER(vm.stackTop[-1]) + 1.0);
                break;
            case OP_LESS_INT_2:
                if (IS_BIGINT(vm.stackTop[-1])) {
                    push(INT_VAL(2));
                    if (!vmExecuteLess()) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    break;
                }
                if (LIKELY(vm.stackTop[-1].type == VAL_INT)) vm.stackTop[-1] = BOOL_VAL(vm.stackTop[-1].as.integer < 2);
                else vm.stackTop[-1] = BOOL_VAL(AS_NUMBER(vm.stackTop[-1]) < 2.0);
                break;

            case OP_CLASS:
            case OP_CLASS_16:
                push(OBJ_VAL(newClass((instruction == OP_CLASS_16) ? READ_SHORT_STRING() : READ_STRING())));
                break;
            case OP_INHERIT: {
                uint8_t baseCount = READ_BYTE();
                if (!vmExecuteInherit(baseCount)) {
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_METHOD:
            case OP_METHOD_16:
                defineMethod((instruction == OP_METHOD_16) ? READ_SHORT_STRING() : READ_STRING());
                break;

            case OP_GET_PROPERTY:
            case OP_GET_PROPERTY_16: {
                ObjString* name = (instruction == OP_GET_PROPERTY_16) ? READ_SHORT_STRING() : READ_STRING();
                Value receiver = vm.stackTop[-1];
                if (IS_INSTANCE(receiver)) {
                    ObjInstance* inst = AS_INSTANCE(receiver);
                    for (int fi = 0; fi < inst->fieldCount; fi++) {
                        if (inst->fieldKeys[fi] == name) { vm.stackTop[-1] = inst->fieldVals[fi]; goto get_prop_done; }
                    }
                }
                if (!vmExecuteGetProperty(name)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                frame = &vm.frames[vm.frameCount - 1];
            get_prop_done:
                break;
            }
            case OP_SET_PROPERTY:
            case OP_SET_PROPERTY_16: {
                ObjString* name = (instruction == OP_SET_PROPERTY_16) ? READ_SHORT_STRING() : READ_STRING();
                Value receiver = vm.stackTop[-2];
                if (IS_INSTANCE(receiver)) {
                    ObjInstance* inst = AS_INSTANCE(receiver);
                    for (int fi = 0; fi < inst->fieldCount; fi++) {
                        if (inst->fieldKeys[fi] == name) {
                            Value v = vm.stackTop[-1];
                            inst->fieldVals[fi] = v;
                            gcWriteBarrier((Obj*)inst, v);
                            vm.stackTop[-2] = v; vm.stackTop--;
                            goto set_prop_done;
                        }
                    }
                }
                if (!vmExecuteSetProperty(name)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                frame = &vm.frames[vm.frameCount - 1];
            set_prop_done:
                break;
            }
            case OP_DELETE_PROPERTY:
            case OP_DELETE_PROPERTY_16: {
                ObjString* name = (instruction == OP_DELETE_PROPERTY_16) ? READ_SHORT_STRING() : READ_STRING();
                if (!vmExecuteDeleteProperty(name)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_GET_SUPER: {
                ObjString* name = READ_STRING();
                ObjClass* superclass = AS_CLASS(pop());
                if (!bindMethod(superclass, name)) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                break;
            }
            case OP_INVOKE:
            case OP_INVOKE_16: {
                ObjString* method = (instruction == OP_INVOKE_16) ? READ_SHORT_STRING() : READ_STRING();
                int argCount = READ_BYTE();
                Value receiver = vm.stackTop[-argCount - 1];
                if (IS_LIST(receiver)) {
                    if (argCount == 1 && method->length == 6 && objStringChars(method)[0] == 'a' && memcmp(objStringChars(method), "append", 6) == 0) {
                        ObjList* list = AS_LIST(receiver);
                        Value val = vm.stackTop[-1];
                        if (list->items.count < list->items.capacity) {
                            list->items.values[list->items.count++] = val;
                            gcWriteBarrier((Obj*)list, val);
                        } else {
                            listAppend(list, val);
                        }
                        vm.stackTop[-2] = NONE_VAL;
                        vm.stackTop--;
                        break;
                    }
                    if (argCount == 0 && method->length == 3 && objStringChars(method)[0] == 'p' && memcmp(objStringChars(method), "pop", 3) == 0) {
                        ObjList* list = AS_LIST(receiver);
                        if (list->items.count > 0) {
                            vm.stackTop[-1] = list->items.values[--list->items.count];
                            break;
                        }
                    }
                }
                int fastR = 0;
                if (IS_INSTANCE(receiver)) {
                    fastR = vmInvokeMethodFast(method, argCount);
                }
                if (fastR == 0) {
                    if (!invoke(method, argCount)) return INTERPRET_RUNTIME_ERROR;
                } else if (fastR < 0) {
                    return INTERPRET_RUNTIME_ERROR;
                }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_INVOKE_KW:
            case OP_INVOKE_KW_16: {
                ObjString* method = (instruction == OP_INVOKE_KW_16) ? READ_SHORT_STRING() : READ_STRING();
                if (!vmExecuteInvokeKw(method, READ_BYTE())) {
                    /* GFI-08: a raise inside the invoked method has already
                     * unwound the operand stack into the enclosing try
                     * handler (exceptionRaised set, the frame ip restored to
                     * the catch clause). Aborting the run here would exit
                     * silently without ever running the handler. Resume the
                     * loop so the loop-top check hands control to the
                     * handler, mirroring the OP_CALL_KW discipline. */
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_INVOKE_VARARGS:
            case OP_INVOKE_VARARGS_16: {
                ObjString* method = (instruction == OP_INVOKE_VARARGS_16) ? READ_SHORT_STRING() : READ_STRING();
                if (!vmExecuteInvokeVarargs(method, READ_BYTE())) {
                    /* GFI-08: same native-boundary raise contract as
                     * OP_INVOKE_KW - resume at the handler instead of
                     * aborting the run silently. */
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_SUPER_INVOKE: {
                ObjString* method = READ_STRING();
                int argCount = READ_BYTE();
                if (!invokeFromClass(AS_CLASS(pop()), method, argCount, false)) return INTERPRET_RUNTIME_ERROR;
                CHECK_EXCEPTION_RAISED();
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_TRY: {
                uint16_t offset = READ_SHORT();
                uint8_t typeIdx = READ_BYTE(); // M5: type constant index (0xFF = catch-all)
                if (vm.tryHandlerCount == TRY_HANDLERS_MAX) {
                    runtimeError("Too many nested try blocks.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                TryHandler* handler = &vm.tryHandlers[vm.tryHandlerCount++];
                handler->frameIndex = vm.frameCount;
                handler->catchIp = frame->ip + offset;
                handler->stackTop = vm.stackTop;
                handler->activeExceptionCount = vm.activeExceptionCount;
                // M5: resolve type name from constant pool, or NULL for catch-all
                if (typeIdx != 0xFF) {
                    Value typeVal = frame->closure->function->chunk.constants.values[typeIdx];
                    handler->exType = IS_STRING(typeVal) ? AS_STRING(typeVal) : NULL;
                } else {
                    handler->exType = NULL;
                }
                break;
            }
            case OP_POP_TRY: {
                if (vm.tryHandlerCount > 0) vm.tryHandlerCount--;
                break;
            }
            case OP_RAISE: {
                Value exVal = pop();
                raiseException(exVal);
                if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_RAISE_FROM: {
                Value cause = pop();
                Value exVal = pop();
                if (IS_INSTANCE(exVal)) {
                    push(exVal); /* T32: root instance+cause across key copy + growth */
                    push(cause); /* T32 */
                    ObjString* t32causeKey = copyString("__cause__", 9); /* T32 */
                    push(OBJ_VAL(t32causeKey)); /* T32 */
                    tableSet(&AS_INSTANCE(exVal)->fields, t32causeKey, cause);
                    pop(); pop(); pop(); /* T32 */
                }
                raiseException(exVal);
                if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_MATCH_EXCEPTION: {
                uint8_t typeConst = READ_BYTE();
                Value typeVal = (typeConst != 0xFF) ? frame->closure->function->chunk.constants.values[typeConst] : NONE_VAL;
                Value exVal = peek(0);
                bool matched = vmExceptionMatchesTypeVal(exVal, typeVal);
                push(BOOL_VAL(matched));
                break;
            }
            case OP_STAR_INIT: {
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
            case OP_BEGIN_EXCEPT: {
                vmPushActiveException(peek(0));
                break;
            }
            case OP_RERAISE: {
                Value exVal = vmGetActiveException();
                if (IS_NONE(exVal)) {
                    runtimeError("No active exception to reraise.");
                    return INTERPRET_RUNTIME_ERROR;
                }
                raiseException(exVal);
                if (vm.frameCount <= targetFrameCount) return INTERPRET_RUNTIME_ERROR;
                frame = &vm.frames[vm.frameCount - 1];
                break;
            }
            case OP_END_EXCEPT: {
                vmPopActiveException();
                break;
            }

            case OP_BUILD_LIST: {
                uint8_t count = READ_BYTE();
                vmExecuteBuildList(count);
                break;
            }
            case OP_BUILD_TUPLE: {
                uint8_t count = READ_BYTE();
                vmExecuteBuildTuple(count);
                break;
            }
            case OP_BUILD_DICT: {
                uint8_t count = READ_BYTE();
                vmExecuteBuildDict(count);
                if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                if (vm.exceptionRaised) {
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_BUILD_SET: {
                uint8_t count = READ_BYTE();
                vmExecuteBuildSet(count);
                if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                if (vm.exceptionRaised) {
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_GET_INDEX: {
                Value indexVal = vm.stackTop[-1];
                Value receiver = vm.stackTop[-2];
                if (IS_LIST(receiver) && IS_INT(indexVal)) {
                    ObjList* list = AS_LIST(receiver);
                    uint64_t idx = (uint64_t)AS_INT(indexVal);
                    if (idx < (uint64_t)list->items.count) {
                        vm.stackTop[-2] = list->items.values[idx];
                        vm.stackTop--;
                        break;
                    }
                } else if (IS_DICT(receiver)) {
                    Value outVal;
                    if (dictGet(AS_DICT(receiver), indexVal, &outVal)) {
                        vm.stackTop[-2] = outVal;
                        vm.stackTop--;
                        break;
                    }
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                } else if (IS_RECORD(receiver) && IS_INT(indexVal)) {
                    ObjRecord* rec = AS_RECORD(receiver);
                    uint64_t idx = (uint64_t)AS_INT(indexVal);
                    if (idx < (uint64_t)rec->def->fieldCount) {
                        vm.stackTop[-2] = rec->fields[idx];
                        vm.stackTop--;
                        break;
                    }
                }
                if (!vmExecuteGetIndex()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SET_INDEX: {
                Value value = vm.stackTop[-1];
                Value indexVal = vm.stackTop[-2];
                Value receiver = vm.stackTop[-3];
                if (IS_LIST(receiver) && IS_INT(indexVal)) {
                    ObjList* list = AS_LIST(receiver);
                    uint64_t idx = (uint64_t)AS_INT(indexVal);
                    if (idx < (uint64_t)list->items.count) {
                        list->items.values[idx] = value;
                        vm.stackTop[-3] = value;
                        vm.stackTop -= 2;
                        break;
                    }
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    /* The optimized path bypassed vmExecuteSetIndex and
                       ignored a raised exception; continue from the
                       restored catch frame, never rewrite the unwound stack. */
                    if (UNLIKELY(dict->isFrozen))
                        RUNTIME_ERROR("TypeError: frozendict does not support item assignment.");
                    dictSet(dict, indexVal, value);
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    vm.stackTop[-3] = value;
                    vm.stackTop -= 2;
                    break;
                }
                if (!vmExecuteSetIndex()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SET_INDEX_POP: {
                Value value = vm.stackTop[-1];
                Value indexVal = vm.stackTop[-2];
                Value receiver = vm.stackTop[-3];
                if (IS_LIST(receiver) && IS_INT(indexVal)) {
                    ObjList* list = AS_LIST(receiver);
                    uint64_t idx = (uint64_t)AS_INT(indexVal);
                    if (idx < (uint64_t)list->items.count) {
                        list->items.values[idx] = value;
                        vm.stackTop -= 3;
                        break;
                    }
                } else if (IS_DICT(receiver)) {
                    ObjDict* dict = AS_DICT(receiver);
                    if (UNLIKELY(dict->isFrozen))
                        RUNTIME_ERROR("TypeError: frozendict does not support item assignment.");
                    dictSet(dict, indexVal, value);
                    if (vm.exceptionRaised || vm.frameCount == 0) {
                        if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                        frame = &vm.frames[vm.frameCount - 1];
                        goto loop_start;
                    }
                    vm.stackTop -= 3;
                    break;
                }
                if (!vmExecuteSetIndex()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                vm.stackTop--;
                break;
            }
            case OP_DELETE_INDEX: {
                if (!vmExecuteDeleteIndex()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_SLICE: {
                if (!vmExecuteSlice()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_UNPACK: {
                uint8_t count = READ_BYTE();
                if (!vmExecuteUnpack(count)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_UNPACK_EX: {
                uint8_t before = READ_BYTE();
                uint8_t after = READ_BYTE();
                if (!vmExecuteUnpackEx(before, after)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_CALL_METHOD:
            case OP_CALL_METHOD_16: {
                ObjString* name = (instruction == OP_CALL_METHOD_16) ? READ_SHORT_STRING() : READ_STRING();
                int argCount = READ_BYTE();
                if (!vmExecuteCallMethod(name, argCount)) {
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                CHECK_EXCEPTION_RAISED();
                break;
            }
            case OP_GET_ATTR: {
                if (!vmExecuteGetAttr()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_IN:
                if (!vmExecuteIn()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            case OP_ITER:
                if (!vmExecuteIter()) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            case OP_NOP:
                break;
            case OP_PRINT: {
                uint8_t count = READ_BYTE();
                vmExecutePrint(count);
                if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                if (vm.exceptionRaised) {
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_IMPORT:
            case OP_IMPORT_16:
            case OP_LAZY_IMPORT:
            case OP_LAZY_IMPORT_16: {
                bool large = instruction == OP_IMPORT_16 || instruction == OP_LAZY_IMPORT_16;
                bool lazy = instruction == OP_LAZY_IMPORT || instruction == OP_LAZY_IMPORT_16;
                ObjString* name = large ? READ_SHORT_STRING() : READ_STRING();
                ObjString* alias = large ? READ_SHORT_STRING() : READ_STRING();
                bool ok = lazy ? vmExecuteLazyImport(name, alias) : vmExecuteImport(name, alias);
                if (!ok) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_IMPORT_FROM: {
                ObjString* moduleName = READ_STRING();
                ObjString* symName = READ_STRING();
                ObjString* aliasName = READ_STRING();
                if (!vmExecuteImportFrom(moduleName, symName, aliasName)) {
                    if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR;
                    frame = &vm.frames[vm.frameCount - 1];
                    goto loop_start;
                }
                break;
            }
            case OP_RECORD_DEF: {
                ObjString* name = READ_STRING();
                int fieldCount = READ_BYTE();
                ObjString* fieldNames[64];
                for (int i = 0; i < fieldCount; i++) {
                    fieldNames[i] = READ_STRING();
                }
                ObjRecordDef* def = newRecordDef(name, fieldCount, fieldNames);
                push(OBJ_VAL(def));
                break;
            }
            case OP_SAFE_GET_PROPERTY: {
                ObjString* name = READ_STRING();
                if (!vmExecuteSafeGetProperty(name)) { if (vm.frameCount == 0) return INTERPRET_RUNTIME_ERROR; frame = &vm.frames[vm.frameCount - 1]; goto loop_start; }
                break;
            }
            case OP_ENUM_DEF: {
                ObjString* name = READ_STRING();
                int memberCount = READ_BYTE();
                ObjEnum* ed = newEnum(name);
                push(OBJ_VAL(ed));
                for (int i = 0; i < memberCount; i++) {
                    ObjString* memberName = READ_STRING();
                    tableSet(&ed->values, memberName, INT_VAL(i));
                }
                break;
            }
        }
    }

#undef READ_BYTE
#undef READ_SHORT
#undef READ_CONSTANT
#undef READ_STRING
}
