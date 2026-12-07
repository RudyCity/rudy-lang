#include "rudy/runtime/vm_internal.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/ai/ai_quant_stream.h"
#include "rudy/core/utf8.h"
#include "rudy/core/bigint.h"
#include <stdlib.h>

/* P1-7: memoized deque-view check. The old code probed dict["_type"] on
   EVERY dict subscript / membership op; the verdict is now cached in
   ObjDict.dequeState and invalidated by dictSet / dictSetByCString /
   dictDelete whenever "_type" is written. Behavior identical, one probe
   saved per dict operation. */
static bool dictIsDequeView(ObjDict* dict) {
    if (dict->dequeState == 1) return false;
    if (dict->dequeState == 2) return true;
    Value typeVal;
    bool isDeque = dictGetByCString(dict, "_type", &typeVal) && IS_STRING(typeVal) &&
                   strcmp(AS_CSTRING(typeVal), "deque") == 0;
    dict->dequeState = isDeque ? 2 : 1;
    return isDeque;
}

void vmExecuteBuildList(int count) {
    ObjList* list = newList();
    push(OBJ_VAL(list));
    if (count > 0) {
        list->items.values = ALLOCATE(Value, count);
        list->items.capacity = count;
        list->items.count = count;
        memcpy(list->items.values, vm.stackTop - 1 - count, (size_t)count * sizeof(Value));
    }
    pop();
    vm.stackTop -= count;
    *vm.stackTop++ = OBJ_VAL(list);
}

void vmExecuteBuildTuple(int count) {
    ObjTuple* tuple = newTuple(0);
    push(OBJ_VAL(tuple));
    if (count > 0) {
        tuple->items.values = ALLOCATE(Value, count);
        tuple->items.capacity = count;
        tuple->items.count = count;
        memcpy(tuple->items.values, vm.stackTop - 1 - count, (size_t)count * sizeof(Value));
    }
    pop();
    vm.stackTop -= count;
    *vm.stackTop++ = OBJ_VAL(tuple);
}

void vmExecuteBuildDict(int count) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    if (count > 0) {
        int needed = (count * 4) / 3 + 1;
        int cap = 8;
        while (cap < needed) cap *= 2;
        dict->entries = ALLOCATE(DictEntry, cap);
        memset(dict->entries, 0, sizeof(DictEntry) * (size_t)cap);
        dict->indices = ALLOCATE(int32_t, cap); /* KI-11 (P2-8): compact dict */
        memset(dict->indices, 0, sizeof(int32_t) * (size_t)cap);
        dict->capacity = cap;
    }
    for (int i = count; i > 0; i--) {
        Value val = vm.stackTop[-1 - (i * 2 - 1)];
        Value key = vm.stackTop[-1 - (i * 2)];
        dictSet(dict, key, val);
    }
    pop();
    vm.stackTop -= count * 2;
    *vm.stackTop++ = OBJ_VAL(dict);
}

static void appendFormattedType(char* buf, size_t bufSize, size_t* pos, Value val) {
    if (*pos >= bufSize - 1) return;
    if (IS_NATIVE(val)) {
        ObjNative* nat = AS_NATIVE(val);
        const char* name = (nat->name && objStringChars(nat->name)) ? objStringChars(nat->name) : "Any";
        size_t len = strlen(name);
        if (*pos + len < bufSize - 1) {
            memcpy(buf + *pos, name, len);
            *pos += len;
            buf[*pos] = '\0';
        }
    } else if (IS_STRING(val)) {
        ObjString* str = AS_STRING(val);
        if (*pos + str->length < bufSize - 1) {
            memcpy(buf + *pos, objStringChars(str), str->length);
            *pos += str->length;
            buf[*pos] = '\0';
        }
    } else if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        if (*pos < bufSize - 1) buf[(*pos)++] = '[';
        for (int i = 0; i < list->items.count; i++) {
            if (i > 0) {
                if (*pos + 2 < bufSize - 1) {
                    buf[(*pos)++] = ',';
                    buf[(*pos)++] = ' ';
                }
            }
            appendFormattedType(buf, bufSize, pos, list->items.values[i]);
        }
        if (*pos < bufSize - 1) {
            buf[(*pos)++] = ']';
            buf[*pos] = '\0';
        }
    } else {
        char* s = valueToStringAlloc(val);
        if (s) {
            size_t len = strlen(s);
            if (*pos + len < bufSize - 1) {
                memcpy(buf + *pos, s, len);
                *pos += len;
                buf[*pos] = '\0';
            }
            free(s);
        }
    }
}

/* Python int objects are inline or BigInt-backed for allocation identity. */
static bool pythonSequenceIndex(Value val, int64_t* out) {
    if (IS_INT(val)) { *out = AS_INT(val); return true; }
    if (IS_BIGINT(val)) return bigIntToInt64(AS_BIGINT(val), out);
    return false;
}

bool vmExecuteGetIndex(void) {
    Value indexVal = peek(0);
    Value receiver = peek(1);

    if (IS_INSTANCE(receiver)) {
        Value res;
        if (vmInvokeDunder1(receiver, "__getitem__", indexVal, &res)) {
            vm.stackTop -= 2;
            push(res);
            return true;
        }
    }

    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);
        int64_t index = 0;
        if (pythonSequenceIndex(indexVal, &index)) {
            if ((uint64_t)index < (uint64_t)list->items.count) {
                vm.stackTop -= 2;
                push(list->items.values[index]);
                return true;
            }
            if (index < 0) index += list->items.count;
            if ((uint64_t)index >= (uint64_t)list->items.count) {
                runtimeError("List index out of range (index %lld, len %d).", (long long)index, list->items.count);
                return false;
            }
            vm.stackTop -= 2;
            push(list->items.values[index]);
            return true;
        } else if (IS_FLOAT(indexVal) && floor(AS_FLOAT(indexVal)) == AS_FLOAT(indexVal)) {
            int64_t floatIndex = (int64_t)AS_FLOAT(indexVal);
            if ((uint64_t)floatIndex < (uint64_t)list->items.count) {
                vm.stackTop -= 2;
                push(list->items.values[floatIndex]);
                return true;
            }
            if (floatIndex < 0) floatIndex += list->items.count;
            if ((uint64_t)floatIndex >= (uint64_t)list->items.count) {
                runtimeError("List index out of range (index %lld, len %d).", (long long)floatIndex, list->items.count);
                return false;
            }
            vm.stackTop -= 2;
            push(list->items.values[floatIndex]);
            return true;
        } else {
            char* s = valueToStringAlloc(indexVal);
            runtimeError("List index must be an integer, got %s (type %d).", s ? s : "null", indexVal.type);
            if (s) free(s);
            return false;
        }
    } else if (IS_TUPLE(receiver)) {
        ObjTuple* tuple = AS_TUPLE(receiver);
        int64_t index = 0;
        if (pythonSequenceIndex(indexVal, &index)) {
            if ((uint64_t)index < (uint64_t)tuple->items.count) {
                vm.stackTop -= 2;
                push(tuple->items.values[index]);
                return true;
            }
            if (index < 0) index += tuple->items.count;
            if ((uint64_t)index >= (uint64_t)tuple->items.count) {
                runtimeError("Tuple index out of range (index %lld, len %d).", (long long)index, tuple->items.count);
                return false;
            }
            vm.stackTop -= 2;
            push(tuple->items.values[index]);
            return true;
        } else {
            runtimeError("Tuple index must be an integer.");
            return false;
        }
    } else if (IS_SET(receiver)) {
        ObjSet* set = AS_SET(receiver);
        if (IS_INT(indexVal)) {
            int64_t targetIdx = AS_INT(indexVal);
            int currentIdx = 0;
            for (int i = 0; i < set->capacity; i++) {
                if (set->entries[i].isOccupied && !set->entries[i].isTombstone) {
                    if (currentIdx == targetIdx) {
                        vm.stackTop -= 2;
                        push(set->entries[i].key);
                        return true;
                    }
                    currentIdx++;
                }
            }
        }
        runtimeError("Set iteration index out of range or not an integer.");
        return false;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        if (dict->isPyHandle) {
            Value itemVal = pythonGetItemNative(receiver, indexVal);
            if (!IS_NONE(itemVal)) {
                vm.stackTop -= 2;
                push(itemVal);
                return true;
            }
        }
        if (dictIsDequeView(dict)) {
            Value rbVal;
            if (dictGetByCString(dict, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) {
                ObjRingBuffer* rb = AS_RING_BUFFER(rbVal);
                if (IS_INT(indexVal)) {
                    int64_t idx = AS_INT(indexVal);
                    if (idx < 0) idx += rb->count;
                    if (idx >= 0 && idx < rb->count) {
                        vm.stackTop -= 2;
                        push(rb->buffer[(rb->head + idx) % rb->capacity]);
                        return true;
                    }
                    runtimeError("deque index out of range");
                    return false;
                }
            }
        }
        Value result;
        if (dictGet(dict, indexVal, &result)) {
            vm.stackTop -= 2;
            push(result);
            return true;
        }
        /* collections.defaultdict: missing keys are created through the
           stored factory (if any). */
        if (!IS_NONE(dict->defaultFactory)) {
            Value made = callRudyFunction(dict->defaultFactory, 0, NULL);
            if (vm.exceptionRaised) return false;
            push(made); /* root across dictSet allocation */
            dictSet(dict, indexVal, made);
            pop();
            vm.stackTop -= 2;
            push(made);
            return true;
        }
        if (IS_INT(indexVal)) {
            int64_t targetIdx = AS_INT(indexVal);
            int currentIdx = 0;
            for (int i = 0; i < dict->capacity; i++) {
                if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
                    if (currentIdx == targetIdx) {
                        vm.stackTop -= 2;
                        push(dict->entries[i].key);
                        return true;
                    }
                    currentIdx++;
                }
            }
        }
        char* kStr = valueToStringAlloc(indexVal);
        runtimeError("KeyError: %s", kStr ? kStr : "unknown");
        if (kStr) free(kStr);
        return false;
    } else if (IS_RECORD(receiver)) {
        ObjRecord* rec = AS_RECORD(receiver);
        if (IS_INT(indexVal)) {
            int64_t index = AS_INT(indexVal);
            if ((uint64_t)index < (uint64_t)rec->def->fieldCount) {
                vm.stackTop -= 2;
                push(rec->fields[index]);
                return true;
            }
            if (index < 0) index += rec->def->fieldCount;
            if ((uint64_t)index >= (uint64_t)rec->def->fieldCount) {
                runtimeError("Record index out of range (index %lld, len %d).", (long long)index, rec->def->fieldCount);
                return false;
            }
            vm.stackTop -= 2;
            push(rec->fields[index]);
            return true;
        } else {
            runtimeError("Record index must be an integer.");
            return false;
        }
    } else if (IS_MEMORYVIEW(receiver)) {
        if (!IS_INT(indexVal)) {
            runtimeError("memoryview index must be an integer.");
            return false;
        }
        Value element = NONE_VAL;
        if (!memoryViewElementRead(receiver, AS_INT(indexVal), &element)) return false;
        vm.stackTop -= 2;
        push(element);
        return true;
    } else if (IS_BYTES(receiver) || IS_BYTEARRAY(receiver)) {
        int64_t length = IS_BYTES(receiver) ? (int64_t)AS_BYTES(receiver)->length
                                            : (int64_t)AS_BYTEARRAY(receiver)->count;
        if (!IS_INT(indexVal)) {
            runtimeError("Byte sequence index must be an integer.");
            return false;
        }
        int64_t index = AS_INT(indexVal);
        if (index < 0) index += length;
        if (index < 0 || index >= length) {
            runtimeError("Byte sequence index out of range.");
            return false;
        }
        uint8_t byteValue = IS_BYTES(receiver) ? AS_BYTES(receiver)->bytes[index]
                                              : AS_BYTEARRAY(receiver)->bytes[index];
        vm.stackTop -= 2;
        push(INT_VAL((int64_t)byteValue));
        return true;
    } else if (IS_STRING(receiver)) {
        ObjString* str = AS_STRING(receiver);
        if (!IS_INT(indexVal)) {
            runtimeError("String index must be an integer.");
            return false;
        }
        const char* chars = objStringChars(str);
        int64_t length = rudyUtf8Count(chars, str->length);
        int64_t index = AS_INT(indexVal);
        if (index < 0) index += length;
        if (index < 0 || index >= length) {
            runtimeError("String index out of range.");
            return false;
        }
        int bytePos = rudyUtf8ByteOffset(chars, str->length, index);
        if (bytePos < 0 || bytePos >= str->length) {
            runtimeError("String index out of range.");
            return false;
        }
        int span = rudyUtf8Span(chars + bytePos, str->length - bytePos);
        /* Keep receiver rooted until copyString completes, as it may allocate. */
        ObjString* character = span == 1
            ? vm.asciiChars[(unsigned char)chars[bytePos]]
            : copyString(chars + bytePos, span);
        vm.stackTop -= 2;
        push(OBJ_VAL(character));
        return true;
    } else if (IS_TENSOR(receiver)) {
        ObjTensor* t = AS_TENSOR(receiver);
        if (!IS_INT(indexVal)) {
            runtimeError("Tensor index must be an integer.");
            return false;
        }
        int64_t index = AS_INT(indexVal);
        if (index < 0) index = t->shape[0] + index;
        if (index < 0 || index >= t->shape[0]) {
            runtimeError("Tensor index out of range.");
            return false;
        }
        const double* tData = tensorGetDataOrDequant(t);
        if (!tData) {
            runtimeError("Failed to access tensor data.");
            return false;
        }
        if (t->ndim == 1) {
            vm.stackTop -= 2;
            push(FLOAT_VAL(tData[index]));
            return true;
        } else if (t->ndim == 2) {
            int64_t cols = t->shape[1];
            int64_t subShape[1] = { cols };
            ObjTensor* sub = newTensor(1, subShape);
            for (int64_t c = 0; c < cols; c++) {
                sub->data[c] = tData[index * cols + c];
            }
            vm.stackTop -= 2;
            push(OBJ_VAL(sub));
            return true;
        }
        runtimeError("Unsupported tensor indexing dimension.");
        return false;
    }

    if (IS_NATIVE(receiver) || IS_CLASS(receiver) || (IS_STRING(receiver) && !IS_INT(indexVal))) {
        char buf[512];
        size_t pos = 0;
        const char* baseName = "type";
        if (IS_NATIVE(receiver)) {
            ObjNative* nat = AS_NATIVE(receiver);
            if (nat->name && objStringChars(nat->name)) baseName = objStringChars(nat->name);
        } else if (IS_CLASS(receiver)) {
            ObjClass* klass = AS_CLASS(receiver);
            if (klass->name && objStringChars(klass->name)) baseName = objStringChars(klass->name);
        } else if (IS_STRING(receiver)) {
            baseName = AS_CSTRING(receiver);
        }
        size_t bLen = strlen(baseName);
        if (bLen < sizeof(buf) - 2) {
            memcpy(buf, baseName, bLen);
            pos = bLen;
            buf[pos++] = '[';
            buf[pos] = '\0';
        }
        if (IS_LIST(indexVal)) {
            ObjList* list = AS_LIST(indexVal);
            for (int i = 0; i < list->items.count; i++) {
                if (i > 0) {
                    if (pos + 2 < sizeof(buf) - 1) {
                        buf[pos++] = ',';
                        buf[pos++] = ' ';
                    }
                }
                appendFormattedType(buf, sizeof(buf), &pos, list->items.values[i]);
            }
        } else {
            appendFormattedType(buf, sizeof(buf), &pos, indexVal);
        }
        if (pos < sizeof(buf) - 1) {
            buf[pos++] = ']';
            buf[pos] = '\0';
        }
        vm.stackTop -= 2;
        push(OBJ_VAL(copyString(buf, (int)pos)));
        return true;
    }

    runtimeError("Subscript get not supported for this type.");
    return false;
}

bool vmExecuteSetIndex(void) {
    Value value = peek(0);
    Value indexVal = peek(1);
    Value receiver = peek(2);

    if (IS_INSTANCE(receiver)) {
        Value res;
        if (vmInvokeDunder2(receiver, "__setitem__", indexVal, value, &res)) {
            vm.stackTop -= 3;
            push(value);
            return true;
        }
    }

    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);
        if (!IS_INT(indexVal)) {
            runtimeError("List index must be an integer.");
            return false;
        }
        int64_t index = AS_INT(indexVal);
        if ((uint64_t)index < (uint64_t)list->items.count) {
            list->items.values[index] = value;
            gcWriteBarrier((Obj*)list, value);
            vm.stackTop -= 3;
            push(value);
            return true;
        }
        if (index < 0) index += list->items.count;
        if ((uint64_t)index >= (uint64_t)list->items.count) {
            runtimeError("List assignment index out of range.");
            return false;
        }
        list->items.values[index] = value;
        gcWriteBarrier((Obj*)list, value);
        vm.stackTop -= 3;
        push(value);
        return true;
    } else if (IS_BYTEARRAY(receiver)) {
        ObjByteArray* ba = AS_BYTEARRAY(receiver);
        if (!IS_INT(indexVal)) {
            runtimeError("bytearray index must be an integer.");
            return false;
        }
        int64_t index = AS_INT(indexVal);
        if (index < 0) index += ba->count;
        if (index < 0 || index >= ba->count) {
            runtimeError("bytearray assignment index out of range.");
            return false;
        }
        if (!IS_NUMBER(value)) {
            runtimeError("bytearray items must be integers.");
            return false;
        }
        int64_t n = IS_INT(value) ? AS_INT(value) : (int64_t)AS_NUMBER(value);
        if (n < 0 || n > 255) {
            runtimeError("bytearray item must be in range(0, 256).");
            return false;
        }
        ba->bytes[index] = (uint8_t)n;
        vm.stackTop -= 3;
        push(value);
        return true;
    } else if (IS_MEMORYVIEW(receiver)) {
        if (!IS_INT(indexVal)) {
            runtimeError("memoryview index must be an integer.");
            return false;
        }
        if (!memoryViewElementWrite(receiver, AS_INT(indexVal), value)) return false;
        vm.stackTop -= 3;
        push(value);
        return true;
    } else if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        if (dict->isFrozen) {
            runtimeError("TypeError: frozendict does not support item assignment.");
            return false;
        }
        if (dict->isPyHandle) {
            pythonSetItemNative(receiver, indexVal, value);
        }
        if (dictIsDequeView(dict)) {
            Value rbVal;
            if (dictGetByCString(dict, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) {
                ObjRingBuffer* rb = AS_RING_BUFFER(rbVal);
                if (IS_INT(indexVal)) {
                    int64_t idx = AS_INT(indexVal);
                    if (idx < 0) idx += rb->count;
                    if (idx >= 0 && idx < rb->count) {
                        int phys = (rb->head + idx) % rb->capacity;
                        rb->buffer[phys] = value;
                        gcWriteBarrier((Obj*)rb, value);
                        vm.stackTop -= 3;
                        push(value);
                        return true;
                    }
                    runtimeError("deque index out of range");
                    return false;
                }
            }
        }
        dictSet(dict, indexVal, value);
        vm.stackTop -= 3;
        push(value);
        return true;
    }
    runtimeError("Subscript assignment not supported for this type.");
    return false;
}

bool vmExecuteSlice(void) {
    Value stepVal = pop();
    Value stopVal = pop();
    Value startVal = pop();
    Value receiver = pop();
    int64_t indexStep = 1, indexStart = 0, indexStop = 0;
    bool hasStart = pythonSequenceIndex(startVal, &indexStart);
    bool hasStop = pythonSequenceIndex(stopVal, &indexStop);

    if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);
        int64_t len = list->items.count;
        int64_t step = pythonSequenceIndex(stepVal, &indexStep) ? indexStep : 1;
        if (step == 0) { runtimeError("slice step cannot be zero"); return false; }
        int64_t start = hasStart ? indexStart : (step > 0 ? 0 : len - 1);
        int64_t stop = hasStop ? indexStop : (step > 0 ? len : -1 - len);

        if (start < 0) start += len;
        if (stop < 0 && !IS_NONE(stopVal)) stop += len;
        if (step > 0) {
            if (start < 0) start = 0;
            if (stop > len) stop = len;
        }

        ObjList* res = newList();
        push(OBJ_VAL(res));
        if (step > 0) {
            for (int64_t i = start; i < stop; i += step) {
                if (i >= 0 && i < len) listAppend(res, list->items.values[i]);
            }
        } else {
            for (int64_t i = start; i > stop; i += step) {
                if (i >= 0 && i < len) listAppend(res, list->items.values[i]);
            }
        }
        pop();
        push(OBJ_VAL(res));
        return true;
    } else if (IS_TUPLE(receiver)) {
        ObjTuple* source = AS_TUPLE(receiver);
        int64_t len = source->items.count;
        int64_t step = pythonSequenceIndex(stepVal, &indexStep) ? indexStep : 1;
        if (step == 0) {
            runtimeError("ValueError: slice step cannot be zero");
            return false;
        }
        int64_t start = hasStart ? indexStart : (step > 0 ? 0 : len - 1);
        int64_t stop = hasStop ? indexStop : (step > 0 ? len : -1);
        if (start < 0 && hasStart) {
            start = start < -len ? 0 : start + len;
        }
        if (stop < 0 && hasStop) {
            stop = stop < -len ? -1 : stop + len;
        }
        if (step > 0) {
            if (start < 0) start = 0;
            if (start > len) start = len;
            if (stop < 0) stop = 0;
            if (stop > len) stop = len;
        } else {
            if (start < -1) start = -1;
            if (start >= len) start = len - 1;
            if (stop < -1) stop = -1;
            if (stop >= len) stop = len - 1;
        }
        int count = 0;
        for (int64_t idx = start; step > 0 ? idx < stop : idx > stop;) {
            if (idx >= 0 && idx < len) ++count;
            if (step > 0 && idx > INT64_MAX - step) break;
            if (step < 0 && idx < INT64_MIN - step) break;
            idx += step;
        }
        gcProtectTemp(receiver);
        ObjTuple* result = newTuple(count);
        push(OBJ_VAL(result));
        int n = 0;
        for (int64_t idx = start; step > 0 ? idx < stop : idx > stop;) {
            if (idx >= 0 && idx < len) result->items.values[n++] = source->items.values[idx];
            if (step > 0 && idx > INT64_MAX - step) break;
            if (step < 0 && idx < INT64_MIN - step) break;
            idx += step;
        }
        pop();
        gcPopTemps(1);
        push(OBJ_VAL(result));
        return true;
    } else if (IS_STRING(receiver)) {
        ObjString* str = AS_STRING(receiver);
        const char* bytes = objStringChars(str);
        int byteLen = str->length;
        int64_t len = rudyUtf8Count(bytes, byteLen);
        int64_t step = pythonSequenceIndex(stepVal, &indexStep) ? indexStep : 1;
        if (step == 0) { runtimeError("slice step cannot be zero"); return false; }

        /* Python slice.indices() clamps endpoints in codepoint space. A missing
           stop with negative step is the sentinel -1, not len-1. */
        int64_t start = hasStart ? indexStart : (step > 0 ? 0 : len - 1);
        int64_t stop = hasStop ? indexStop : (step > 0 ? len : -1);
        if (start < 0 && hasStart) start += len;
        if (stop < 0 && hasStop) stop += len;
        if (step > 0) {
            if (start < 0) start = 0;
            if (start > len) start = len;
            if (stop < 0) stop = 0;
            if (stop > len) stop = len;
        } else {
            if (start < -1) start = -1;
            if (start >= len) start = len - 1;
            if (stop < -1) stop = -1;
            if (stop >= len) stop = len - 1;
        }

        /* Build an O(n) byte-offset index; output cannot exceed input bytes. */
        size_t offsetSize = ((size_t)len + 1) * sizeof(int);
        int* offsets = (int*)malloc(offsetSize);
        char* output = (char*)malloc((size_t)byteLen + 1);
        if (!offsets || !output) {
            free(offsets); free(output);
            runtimeError("Out of memory while slicing Unicode string.");
            return false;
        }
        int offset = 0;
        for (int64_t i = 0; i < len; ++i) {
            offsets[i] = offset;
            offset += rudyUtf8Span(bytes + offset, byteLen - offset);
        }
        offsets[len] = byteLen;
        int used = 0;
        for (int64_t i = start; (step > 0 ? i < stop : i > stop);) {
            if (i >= 0 && i < len) {
                int begin = offsets[i], size = offsets[i + 1] - begin;
                memcpy(output + used, bytes + begin, (size_t)size);
                used += size;
            }
            if (step > 0 && i > INT64_MAX - step) break;
            if (step < 0 && i < INT64_MIN - step) break;
            i += step;
        }
        output[used] = '\0';
        ObjString* result = copyString(output, used);
        free(offsets); free(output);
        push(OBJ_VAL(result));
        return true;
    } else if (IS_MEMORYVIEW(receiver)) {
        /* A memoryview slice is another view over the same source; the
           element stride carries step slices (mv[::2]) without copying. */
        ObjMemoryView* mv = AS_MEMORYVIEW(receiver);
        if (mv->released) {
            runtimeError("ValueError: operation forbidden on released memoryview object.");
            return false;
        }
        int64_t count = mv->nbytes / mv->itemsize;
        int64_t step = pythonSequenceIndex(stepVal, &indexStep) ? indexStep : 1;
        if (step == 0) {
            runtimeError("ValueError: slice step cannot be zero");
            return false;
        }
        int64_t start = hasStart ? indexStart : (step > 0 ? 0 : count - 1);
        int64_t stop = hasStop ? indexStop : (step > 0 ? count : -1);
        if (start < 0 && hasStart) start += count;
        if (stop < 0 && hasStop) stop += count;
        if (step > 0) {
            if (start < 0) start = 0;
            if (start > count) start = count;
            if (stop < 0) stop = 0;
            if (stop > count) stop = count;
        } else {
            if (start < -1) start = -1;
            if (start >= count) start = count - 1;
            if (stop < -1) stop = -1;
            if (stop >= count) stop = count - 1;
        }
        int64_t elems = 0;
        for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
            if (i >= 0 && i < count) elems++;
            if (step > 0 && i > INT64_MAX - step) break;
            if (step < 0 && i < INT64_MIN - step) break;
            i += step;
        }
        gcProtectTemp(receiver);
        ObjMemoryView* result;
        if (elems <= 0) {
            result = allocateMemoryView(mv->source, mv->start, 0, mv->format);
            result->stride = mv->stride;
        } else {
            result = allocateMemoryView(mv->source, mv->start + start * mv->stride,
                                        elems * mv->itemsize, mv->format);
            result->stride = mv->stride * step;
        }
        result->readonly = mv->readonly;
        gcPopTemps(1);
        push(OBJ_VAL(result));
        return true;
    } else if (IS_BYTES(receiver) || IS_BYTEARRAY(receiver)) {
        const uint8_t* src = IS_BYTES(receiver) ? AS_BYTES(receiver)->bytes
                                               : AS_BYTEARRAY(receiver)->bytes;
        int64_t len = IS_BYTES(receiver) ? (int64_t)AS_BYTES(receiver)->length
                                         : (int64_t)AS_BYTEARRAY(receiver)->count;
        int64_t step = pythonSequenceIndex(stepVal, &indexStep) ? indexStep : 1;
        if (step == 0) { runtimeError("ValueError: slice step cannot be zero"); return false; }
        int64_t start = hasStart ? indexStart : (step > 0 ? 0 : len - 1);
        int64_t stop = hasStop ? indexStop : (step > 0 ? len : -1);
        if (start < 0 && hasStart) start += len;
        if (stop < 0 && hasStop) stop += len;
        if (step > 0) {
            if (start < 0) start = 0;
            if (start > len) start = len;
            if (stop < 0) stop = 0;
            if (stop > len) stop = len;
        } else {
            if (start < -1) start = -1;
            if (start >= len) start = len - 1;
            if (stop < -1) stop = -1;
            if (stop >= len) stop = len - 1;
        }
        int64_t count = 0;
        for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
            if (i >= 0 && i < len) ++count;
            if (step > 0 && i > INT64_MAX - step) break;
            if (step < 0 && i < INT64_MIN - step) break;
            i += step;
        }
        uint8_t* buffer = (uint8_t*)malloc((size_t)(count > 0 ? count : 1));
        if (buffer == NULL) {
            runtimeError("Out of memory while slicing bytes.");
            return false;
        }
        int64_t n = 0;
        for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
            if (i >= 0 && i < len) buffer[n++] = src[i];
            if (step > 0 && i > INT64_MAX - step) break;
            if (step < 0 && i < INT64_MIN - step) break;
            i += step;
        }
        ObjBytes* result;
        if (IS_BYTEARRAY(receiver)) {
            ObjByteArray* ba = allocateByteArray((int)n);
            ba->count = (int)n;
            if (n > 0) memcpy(ba->bytes, buffer, (size_t)n);
            free(buffer);
            push(OBJ_VAL(ba));
            return true;
        }
        result = allocateBytes(buffer, (int)n);
        free(buffer);
        push(OBJ_VAL(result));
        return true;
    }
    runtimeError("Slice not supported for this type.");
    return false;
}

bool vmExecuteUnpack(uint8_t count) {
    Value val = pop();
    if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        if (list->items.count < count) {
            runtimeError("not enough values to unpack (expected %d, got %d)", count, list->items.count);
            return false;
        }
        if (list->items.count > count) {
            runtimeError("too many values to unpack (expected %d, got %d)", count, list->items.count);
            return false;
        }
        for (int i = count - 1; i >= 0; i--) {
            push(list->items.values[i]);
        }
        return true;
    } else if (IS_TUPLE(val)) {
        ObjTuple* tuple = AS_TUPLE(val);
        if (tuple->items.count < count) {
            runtimeError("not enough values to unpack (expected %d, got %d)", count, tuple->items.count);
            return false;
        }
        if (tuple->items.count > count) {
            runtimeError("too many values to unpack (expected %d, got %d)", count, tuple->items.count);
            return false;
        }
        for (int i = count - 1; i >= 0; i--) {
            push(tuple->items.values[i]);
        }
        return true;
    } else if (IS_STRING(val)) {
        ObjString* str = AS_STRING(val);
        if (str->length < count) {
            runtimeError("not enough values to unpack (expected %d, got %d)", count, str->length);
            return false;
        }
        if (str->length > count) {
            runtimeError("too many values to unpack (expected %d, got %d)", count, str->length);
            return false;
        }
        for (int i = count - 1; i >= 0; i--) {
            char buf[2] = { objStringChars(str)[i], '\0' };
            push(OBJ_VAL(copyString(buf, 1)));
        }
        return true;
    }
    runtimeError("cannot unpack non-iterable object");
    return false;
}

bool vmExecuteUnpackEx(uint8_t before, uint8_t after) {
    Value val = pop();
    gcProtectTemp(val); /* KI-27 (T33): the unpacked value must survive the
                         * newList()/listAppend()/copyString windows below */
    int minNeeded = (int)before + (int)after;

    if (IS_LIST(val)) {
        ObjList* list = AS_LIST(val);
        int total = list->items.count;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* KI-27 (T33) */
            return false;
        }

        int starCount = total - minNeeded;

        // 1. Push trailing fixed items in reverse order
        for (int i = total - 1; i >= total - (int)after; i--) {
            push(list->items.values[i]);
        }

        // 2. Build and push star list
        ObjList* starList = newList();
        push(OBJ_VAL(starList));
        for (int i = (int)before; i < (int)before + starCount; i++) {
            listAppend(starList, list->items.values[i]);
        }

        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            push(list->items.values[i]);
        }
        gcPopTemps(1); /* KI-27 (T33) */
        return true;
    } else if (IS_TUPLE(val)) {
        ObjTuple* tuple = AS_TUPLE(val);
        int total = tuple->items.count;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* KI-27 (T33) */
            return false;
        }

        int starCount = total - minNeeded;

        // 1. Push trailing fixed items in reverse order
        for (int i = total - 1; i >= total - (int)after; i--) {
            push(tuple->items.values[i]);
        }

        // 2. Build and push star list
        ObjList* starList = newList();
        push(OBJ_VAL(starList));
        for (int i = (int)before; i < (int)before + starCount; i++) {
            listAppend(starList, tuple->items.values[i]);
        }

        // 3. Push leading fixed items in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            push(tuple->items.values[i]);
        }
        gcPopTemps(1); /* KI-27 (T33) */
        return true;
    } else if (IS_STRING(val)) {
        ObjString* str = AS_STRING(val);
        int total = str->length;
        if (total < minNeeded) {
            runtimeError("not enough values to unpack (expected at least %d, got %d)", minNeeded, total);
            gcPopTemps(1); /* KI-27 (T33) */
            return false;
        }

        int starCount = total - minNeeded;

        // 1. Push trailing fixed characters in reverse order
        for (int i = total - 1; i >= total - (int)after; i--) {
            char buf[2] = { objStringChars(str)[i], '\0' };
            push(OBJ_VAL(copyString(buf, 1)));
        }

        // 2. Build and push star list of character strings
        ObjList* starList = newList();
        push(OBJ_VAL(starList));
        for (int i = (int)before; i < (int)before + starCount; i++) {
            char buf[2] = { objStringChars(str)[i], '\0' };
            listAppend(starList, OBJ_VAL(copyString(buf, 1)));
        }

        // 3. Push leading fixed characters in reverse order
        for (int i = (int)before - 1; i >= 0; i--) {
            char buf[2] = { objStringChars(str)[i], '\0' };
            push(OBJ_VAL(copyString(buf, 1)));
        }

        gcPopTemps(1); /* KI-27 (T33) */
        return true;
    }

    runtimeError("cannot unpack non-iterable object");
    gcPopTemps(1); /* KI-27 (T33) */
    return false;
}

bool vmExecuteIn(void) {
    Value container = pop();
    Value elem = pop();

    if (IS_LIST(container)) {
        ObjList* list = AS_LIST(container);
        bool found = false;
        for (int i = 0; i < list->items.count; i++) {
            if (valuesEqual(list->items.values[i], elem)) {
                found = true;
                break;
            }
        }
        push(BOOL_VAL(found));
        return true;
    } else if (IS_DICT(container)) {
        ObjDict* dict = AS_DICT(container);
        if (dictIsDequeView(dict)) {
            Value rbVal;
            if (dictGetByCString(dict, "_rb", &rbVal) && IS_RING_BUFFER(rbVal)) {
                ObjRingBuffer* rb = AS_RING_BUFFER(rbVal);
                bool found = false;
                for (int i = 0; i < rb->count; i++) {
                    if (valuesEqual(rb->buffer[(rb->head + i) % rb->capacity], elem)) {
                        found = true;
                        break;
                    }
                }
                push(BOOL_VAL(found));
                return true;
            }
        }
        Value val;
        push(BOOL_VAL(dictGet(dict, elem, &val)));
        return true;
    } else if (IS_SET(container)) {
        ObjSet* set = AS_SET(container);
        push(BOOL_VAL(setGet(set, elem)));
        return true;
    } else if (IS_TUPLE(container)) {
        ObjTuple* tuple = AS_TUPLE(container);
        bool found = false;
        for (int i = 0; i < tuple->items.count; i++) {
            if (valuesEqual(tuple->items.values[i], elem)) {
                found = true;
                break;
            }
        }
        push(BOOL_VAL(found));
        return true;
    } else if (IS_STRING(container) && IS_STRING(elem)) {
        ObjString* haystack = AS_STRING(container);
        ObjString* needle = AS_STRING(elem);
        push(BOOL_VAL(strstr(objStringChars(haystack), objStringChars(needle)) != NULL));
        return true;
    } else if (IS_BYTES(container) || IS_BYTEARRAY(container)) {
        /* Byte containment: `b"ab" in b"abc"`. The needle must be bytes-like
           (an int would be a TypeError in CPython as well). */
        const uint8_t* hay = IS_BYTES(container) ? AS_BYTES(container)->bytes
                                                : AS_BYTEARRAY(container)->bytes;
        int hayLen = IS_BYTES(container) ? AS_BYTES(container)->length
                                         : AS_BYTEARRAY(container)->count;
        const uint8_t* needle = NULL;
        int needleLen = 0;
        if (IS_BYTES(elem)) {
            needle = AS_BYTES(elem)->bytes;
            needleLen = AS_BYTES(elem)->length;
        } else if (IS_BYTEARRAY(elem)) {
            needle = AS_BYTEARRAY(elem)->bytes;
            needleLen = AS_BYTEARRAY(elem)->count;
        }
        if (needle == NULL && needleLen == 0) needle = (const uint8_t*)"";
        if (needle == NULL) {
            runtimeError("TypeError: a bytes-like object is required, not '%s'.",
                         IS_STRING(elem) ? "str" : (IS_INT(elem) ? "int" : "object"));
            return false;
        }
        bool found = false;
        if (needleLen == 0) found = true;
        else if (needleLen <= hayLen) {
            for (int i = 0; i + needleLen <= hayLen; i++) {
                if (memcmp(hay + i, needle, (size_t)needleLen) == 0) { found = true; break; }
            }
        }
        push(BOOL_VAL(found));
        return true;
    } else if (IS_INSTANCE(container)) {
        ObjInstance* inst = AS_INSTANCE(container);
        ObjString* containsName = copyString("__contains__", 12);
        push(OBJ_VAL(containsName));
        Value method = NONE_VAL;
        bool hasContains = false;
        for (int _i = 0; _i < inst->klass->mroCount; _i++) {
            ObjClass* klass = inst->klass->mro[_i];
            if (tableGet(&klass->methods, containsName, &method)) {
                hasContains = true;
                break;
            }
        }
        pop();
        if (hasContains) {
            push(container);
            push(elem);
            if (callValue(method, 1) && run() == INTERPRET_OK) {
                Value res = pop();
                push(BOOL_VAL(isTruthy(res)));
                return true;
            }
            return false;
        }
        // Fallback: iterate over container if iterable
        push(container);
        if (vmExecuteIter()) {
            Value seq = pop();
            if (IS_LIST(seq)) {
                ObjList* l = AS_LIST(seq);
                bool found = false;
                for (int i = 0; i < l->items.count; i++) {
                    if (valuesEqual(l->items.values[i], elem)) { found = true; break; }
                }
                push(BOOL_VAL(found));
                return true;
            }
        } else {
            pop();
        }
    }
    runtimeError("Type is not iterable for 'in' operator.");
    return false;
}

bool vmExecuteIter(void) {
    Value v = peek(0);
    if (IS_ITERATOR(v)) {
        /* Existing for/yield-from compiler lowers iteration to indexed
         * len/getitem access. Preserve finite for-loop compatibility while
         * retaining true lazy semantics for iter()/next()/list(iter).
         * Full streaming for-loop bytecode is tracked separately as M5-B. */
        Value materialized = builtinList(1, &v);
        if (vm.exceptionRaised) return false;
        pop();
        push(materialized);
        return true;
    }
    if (IS_INSTANCE(v)) {
        Value it = NONE_VAL;
        if (vmInvokeDunder0(v, "__iter__", &it)) {
            pop(); // pop v
            push(it);
            v = it;
        }
    }
    if (IS_GENERATOR(v)) {
        ObjGenerator* gen = AS_GENERATOR(v);
        ObjList* list = newList();
        push(OBJ_VAL(list));
        while (!gen->isCompleted) {
            /* Normal exhaustion is not an exception. A generator may yield
             * None, so check isCompleted rather than sentinel equality. */
            Value nextArgs[2] = {v, NONE_VAL};
            Value item = builtinNext(2, nextArgs);
            if (!gen->isCompleted) listAppend(list, item);
        }
        pop(); // list
        pop(); // generator
        push(OBJ_VAL(list));
    } else if (IS_INSTANCE(v)) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (;;) {
            Value* beforeStack = vm.stackTop;
            int savedHandlers = vm.tryHandlerCount;
            if (vm.tryHandlerCount < TRY_HANDLERS_MAX) {
                TryHandler* h = &vm.tryHandlers[vm.tryHandlerCount++];
                h->frameIndex = vm.frameCount;
                h->catchIp = NULL;
                h->stackTop = beforeStack;
                h->activeExceptionCount = vm.activeExceptionCount;
                h->exType = copyString("StopIteration", 13);
            }
            Value item = NONE_VAL;
            bool ok = vmInvokeDunder0(v, "__next__", &item);
            if (vm.tryHandlerCount > savedHandlers) vm.tryHandlerCount = savedHandlers;
            if (ok) listAppend(list, item);
            else {
                while (vm.stackTop > beforeStack) pop();
                break;
            }
        }
        pop(); // list
        pop(); // iterator instance
        push(OBJ_VAL(list));
    }
    return true;
}

void vmExecuteBuildSet(int count) {
    ObjSet* set = newSet();
    push(OBJ_VAL(set));
    for (int i = count; i > 0; i--) {
        Value key = vm.stackTop[-1 - i];
        setSet(set, key);
    }
    pop();
    vm.stackTop -= count;
    *vm.stackTop++ = OBJ_VAL(set);
}

bool vmExecuteDeleteIndex(void) {
    Value indexVal = pop();
    Value receiver = pop();
    if (IS_DICT(receiver)) {
        ObjDict* dict = AS_DICT(receiver);
        if (!dictDelete(dict, indexVal)) {
            char* kStr = valueToStringAlloc(indexVal);
            runtimeError("KeyError: %s", kStr ? kStr : "unknown");
            if (kStr) free(kStr);
            return false;
        }
        return true;
    } else if (IS_LIST(receiver)) {
        ObjList* list = AS_LIST(receiver);
        if (!IS_INT(indexVal)) {
            runtimeError("List index must be an integer.");
            return false;
        }
        int64_t index = AS_INT(indexVal);
        if (index < 0) index += list->items.count;
        if (index < 0 || index >= list->items.count) {
            runtimeError("IndexError: list index out of range.");
            return false;
        }
        for (int i = (int)index; i < list->items.count - 1; i++) {
            list->items.values[i] = list->items.values[i + 1];
        }
        list->items.count--;
        return true;
    }
    runtimeError("del[] not supported for this type.");
    return false;
}
