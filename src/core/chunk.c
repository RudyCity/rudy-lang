#include "rudy/core/chunk.h"
#include "rudy/core/bigint.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/opcode.h"
#include "rudy/runtime/vm.h"

#define RDYC_MAGIC 0x52445943
#define RDYC_VERSION 0x00030000

void initChunk(Chunk* chunk) {
    chunk->count = 0;
    chunk->capacity = 0;
    chunk->code = NULL;
    chunk->lines = NULL;
    initValueArray(&chunk->constants);
}

void freeChunk(Chunk* chunk) {
    FREE_ARRAY(uint8_t, chunk->code, chunk->capacity);
    FREE_ARRAY(int, chunk->lines, chunk->capacity);
    freeValueArray(&chunk->constants);
    initChunk(chunk);
}

void writeChunk(Chunk* chunk, uint8_t byte, int line) {
    if (chunk->capacity < chunk->count + 1) {
        int oldCapacity = chunk->capacity;
        chunk->capacity = GROW_CAPACITY(oldCapacity);
        chunk->code = GROW_ARRAY(uint8_t, chunk->code, oldCapacity, chunk->capacity);
        chunk->lines = GROW_ARRAY(int, chunk->lines, oldCapacity, chunk->capacity);
    }

    chunk->code[chunk->count] = byte;
    chunk->lines[chunk->count] = line;
    chunk->count++;
}

static bool valuesExactEqual(Value a, Value b) {
    if (a.type != b.type) return false;
    switch (a.type) {
        case VAL_NONE: return true;
        case VAL_UNBOUND: return true;   /* same type: no payload to compare */
        case VAL_BOOL: return AS_BOOL(a) == AS_BOOL(b);
        case VAL_INT: return AS_INT(a) == AS_INT(b);
        case VAL_FLOAT: return AS_FLOAT(a) == AS_FLOAT(b);
        case VAL_OBJ: return valuesEqual(a, b);
    }
    return false;
}

int addConstant(Chunk* chunk, Value value) {
    for (int i = 0; i < chunk->constants.count; i++) {
        if (valuesExactEqual(chunk->constants.values[i], value)) {
            return i;
        }
    }
    push(value);
    writeValueArray(&chunk->constants, value);
    pop();
    return chunk->constants.count - 1;
}

/* fwrite wrapper that treats a short write as failure. Zero-length writes are
 * not failures: an empty chunk has count 0 and code/lines may be NULL. */
static bool writeExact(FILE* f, const void* data, size_t size, size_t count) {
    if (size == 0 || count == 0) return true;
    return fwrite(data, size, count, f) == count;
}

static bool serializeValue(FILE* f, Value val) {
    uint8_t type = (uint8_t)val.type;
    if (!writeExact(f, &type, sizeof(uint8_t), 1)) return false;

    switch (val.type) {
        case VAL_NONE: return true;
        case VAL_UNBOUND: return true;   /* type byte only, no payload */
        case VAL_BOOL: {
            uint8_t b = AS_BOOL(val) ? 1 : 0;
            return writeExact(f, &b, sizeof(uint8_t), 1);
        }
        case VAL_INT: {
            int64_t v = AS_INT(val);
            return writeExact(f, &v, sizeof(int64_t), 1);
        }
        case VAL_FLOAT: {
            double v = AS_FLOAT(val);
            return writeExact(f, &v, sizeof(double), 1);
        }
        case VAL_OBJ: {
            Obj* obj = AS_OBJ(val);
            uint8_t objType = (uint8_t)obj->type;
            if (!writeExact(f, &objType, sizeof(uint8_t), 1)) return false;

            if (objType == OBJ_STRING) {
                ObjString* s = (ObjString*)obj;
                uint32_t len = (uint32_t)s->length;
                return writeExact(f, &len, sizeof(uint32_t), 1) &&
                       writeExact(f, objStringChars(s), sizeof(char), len);
            } else if (objType == OBJ_BIGINT) {
                ObjBigInt* bi = (ObjBigInt*)obj;
                int32_t size = bi->size;
                if (!writeExact(f, &size, sizeof(int32_t), 1)) return false;
                int32_t n = size < 0 ? -size : size;
                if (n > 0) {
                    if (!writeExact(f, bi->digits, sizeof(mp_digit), n)) return false;
                }
                return true;
            } else if (objType == OBJ_FUNCTION) {
                ObjFunction* fn = (ObjFunction*)obj;
                uint32_t arity = (uint32_t)fn->arity;
                uint32_t upvalues = (uint32_t)fn->upvalueCount;
                uint8_t isGen = fn->isGenerator ? 1 : 0;
                if (!writeExact(f, &arity, sizeof(uint32_t), 1) ||
                    !writeExact(f, &upvalues, sizeof(uint32_t), 1) ||
                    !writeExact(f, &isGen, sizeof(uint8_t), 1)) {
                    return false;
                }

                if (fn->name != NULL) {
                    uint32_t nlen = (uint32_t)fn->name->length;
                    if (!writeExact(f, &nlen, sizeof(uint32_t), 1) ||
                        !writeExact(f, objStringChars(fn->name), sizeof(char), nlen)) {
                        return false;
                    }
                } else {
                    uint32_t nlen = 0;
                    if (!writeExact(f, &nlen, sizeof(uint32_t), 1)) return false;
                }

                // Recursively write function chunk
                uint32_t codeCount = (uint32_t)fn->chunk.count;
                if (!writeExact(f, &codeCount, sizeof(uint32_t), 1) ||
                    !writeExact(f, fn->chunk.code, sizeof(uint8_t), codeCount) ||
                    !writeExact(f, fn->chunk.lines, sizeof(int), codeCount)) {
                    return false;
                }

                uint32_t constCount = (uint32_t)fn->chunk.constants.count;
                if (!writeExact(f, &constCount, sizeof(uint32_t), 1)) return false;
                for (int i = 0; i < fn->chunk.constants.count; i++) {
                    if (!serializeValue(f, fn->chunk.constants.values[i])) return false;
                }
                return true;
            }
            break;
        }
    }
    return true;
}

static Value deserializeValue(FILE* f) {
    uint8_t type;
    if (fread(&type, sizeof(uint8_t), 1, f) != 1) return NONE_VAL;

    switch (type) {
        case VAL_NONE: return NONE_VAL;
        case VAL_UNBOUND: return UNBOUND_VAL;
        case VAL_BOOL: {
            uint8_t b;
            if (fread(&b, sizeof(uint8_t), 1, f) != 1) return NONE_VAL;
            return BOOL_VAL(b != 0);
        }
        case VAL_INT: {
            int64_t v;
            if (fread(&v, sizeof(int64_t), 1, f) != 1) return NONE_VAL;
            return INT_VAL(v);
        }
        case VAL_FLOAT: {
            double v;
            if (fread(&v, sizeof(double), 1, f) != 1) return NONE_VAL;
            return FLOAT_VAL(v);
        }
        case VAL_OBJ: {
            uint8_t objType;
            if (fread(&objType, sizeof(uint8_t), 1, f) != 1) return NONE_VAL;

            if (objType == OBJ_STRING) {
                uint32_t len;
                if (fread(&len, sizeof(uint32_t), 1, f) != 1) return NONE_VAL;
                char* buf = ALLOCATE(char, len + 1);
                if (fread(buf, sizeof(char), len, f) != len) {
                    FREE_ARRAY(char, buf, len + 1);
                    return NONE_VAL;
                }
                buf[len] = '\0';
                return OBJ_VAL(takeString(buf, (int)len));
            } else if (objType == OBJ_BIGINT) {
                int32_t size;
                if (fread(&size, sizeof(int32_t), 1, f) != 1) return NONE_VAL;
                int32_t n = size < 0 ? -size : size;
                if (n < 0 || n > 1000000) return NONE_VAL;
                ObjBigInt* bi = newBigInt(n > 0 ? n : MP_INLINE_CAP);
                bi->size = size;
                if (n > 0) {
                    if (fread(bi->digits, sizeof(mp_digit), n, f) != (size_t)n) return NONE_VAL;
                }
                return bigIntToCanonicalValue(bi);
            } else if (objType == OBJ_FUNCTION) {
                ObjFunction* fn = newFunction();
                uint32_t arity, upvalues;
                uint8_t isGen;
                if (fread(&arity, sizeof(uint32_t), 1, f) != 1 ||
                    fread(&upvalues, sizeof(uint32_t), 1, f) != 1 ||
                    fread(&isGen, sizeof(uint8_t), 1, f) != 1) {
                    return NONE_VAL;
                }
                fn->arity = (int)arity;
                fn->upvalueCount = (int)upvalues;
                fn->isGenerator = (isGen != 0);

                uint32_t nlen;
                if (fread(&nlen, sizeof(uint32_t), 1, f) != 1) return NONE_VAL;
                if (nlen > 0) {
                    char* nbuf = ALLOCATE(char, nlen + 1);
                    if (fread(nbuf, sizeof(char), nlen, f) != nlen) {
                        FREE_ARRAY(char, nbuf, nlen + 1);
                        return NONE_VAL;
                    }
                    nbuf[nlen] = '\0';
                    fn->name = takeString(nbuf, (int)nlen);
                }

                uint32_t codeCount;
                if (fread(&codeCount, sizeof(uint32_t), 1, f) != 1) return NONE_VAL;
                fn->chunk.count = (int)codeCount;
                fn->chunk.capacity = (int)codeCount;
                fn->chunk.code = ALLOCATE(uint8_t, codeCount);
                fn->chunk.lines = ALLOCATE(int, codeCount);
                if (fread(fn->chunk.code, sizeof(uint8_t), codeCount, f) != codeCount ||
                    fread(fn->chunk.lines, sizeof(int), codeCount, f) != codeCount) {
                    return NONE_VAL;
                }

                uint32_t constCount;
                if (fread(&constCount, sizeof(uint32_t), 1, f) != 1) return NONE_VAL;
                for (uint32_t i = 0; i < constCount; i++) {
                    Value cval = deserializeValue(f);
                    writeValueArray(&fn->chunk.constants, cval);
                }
                return OBJ_VAL(fn);
            }
            break;
        }
    }
    return NONE_VAL;
}

bool serializeChunkToFile(Chunk* chunk, FILE* f) {
    if (chunk == NULL || f == NULL) return false;

    uint32_t magic = RDYC_MAGIC;
    uint32_t version = RDYC_VERSION;
    if (!writeExact(f, &magic, sizeof(uint32_t), 1) ||
        !writeExact(f, &version, sizeof(uint32_t), 1)) {
        return false;
    }

    uint32_t count = (uint32_t)chunk->count;
    if (!writeExact(f, &count, sizeof(uint32_t), 1) ||
        !writeExact(f, chunk->code, sizeof(uint8_t), count) ||
        !writeExact(f, chunk->lines, sizeof(int), count)) {
        return false;
    }

    uint32_t constCount = (uint32_t)chunk->constants.count;
    if (!writeExact(f, &constCount, sizeof(uint32_t), 1)) return false;
    for (int i = 0; i < chunk->constants.count; i++) {
        if (!serializeValue(f, chunk->constants.values[i])) return false;
    }
    return true;
}

bool serializeChunk(Chunk* chunk, const char* filepath) {
    FILE* f = fopen(filepath, "wb");
    if (f == NULL) return false;

    /* A short write must not leave a truncated .rdyc behind for the next
     * loader, so flush/close errors are failures too. */
    bool ok = serializeChunkToFile(chunk, f) && fflush(f) == 0;
    if (fclose(f) != 0) ok = false;
    if (!ok) remove(filepath);
    return ok;
}

bool deserializeChunkFromFile(Chunk* chunk, FILE* f) {
    if (chunk == NULL || f == NULL) return false;

    uint32_t magic, version;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != RDYC_MAGIC) {
        return false;
    }
    if (fread(&version, sizeof(uint32_t), 1, f) != 1 || version != RDYC_VERSION) {
        return false;
    }

    uint32_t count;
    if (fread(&count, sizeof(uint32_t), 1, f) != 1) {
        return false;
    }

    chunk->count = (int)count;
    chunk->capacity = (int)count;
    chunk->code = ALLOCATE(uint8_t, count);
    chunk->lines = ALLOCATE(int, count);
    if (fread(chunk->code, sizeof(uint8_t), count, f) != count) {
        return false;
    }
    if (fread(chunk->lines, sizeof(int), count, f) != count) {
        return false;
    }

    uint32_t constCount;
    if (fread(&constCount, sizeof(uint32_t), 1, f) != 1) {
        return false;
    }
    for (uint32_t i = 0; i < constCount; i++) {
        Value cval = deserializeValue(f);
        writeValueArray(&chunk->constants, cval);
    }
    return true;
}

bool deserializeChunk(Chunk* chunk, const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (f == NULL) return false;

    bool ok = deserializeChunkFromFile(chunk, f);
    fclose(f);
    return ok;
}

static int simpleInstruction(const char* name, int offset) {
    printf("%s\n", name);
    return offset + 1;
}

static int byteInstruction(const char* name, Chunk* chunk, int offset) {
    uint8_t slot = chunk->code[offset + 1];
    printf("%-16s %4d\n", name, slot);
    return offset + 2;
}

static int jumpInstruction(const char* name, int sign, Chunk* chunk, int offset) {
    uint16_t jump = (uint16_t)(chunk->code[offset + 1] << 8);
    jump |= chunk->code[offset + 2];
    printf("%-16s %4d -> %d\n", name, offset, offset + 3 + sign * jump);
    return offset + 3;
}

static int constantInstruction(const char* name, Chunk* chunk, int offset) {
    uint8_t constant = chunk->code[offset + 1];
    printf("%-16s %4d '", name, constant);
    printValue(chunk->constants.values[constant]);
    printf("'\n");
    return offset + 2;
}

static int constant16Instruction(const char* name, Chunk* chunk, int offset) {
    uint16_t constant = (uint16_t)(chunk->code[offset + 1] << 8);
    constant |= chunk->code[offset + 2];
    printf("%-16s %4d '", name, constant);
    printValue(chunk->constants.values[constant]);
    printf("'\n");
    return offset + 3;
}

static int invokeInstruction(const char* name, Chunk* chunk, int offset) {
    uint8_t constant = chunk->code[offset + 1];
    uint8_t argCount = chunk->code[offset + 2];
    printf("%-16s (%d args) %4d '", name, argCount, constant);
    printValue(chunk->constants.values[constant]);
    printf("'\n");
    return offset + 3;
}

int disassembleInstruction(Chunk* chunk, int offset) {
    printf("%04d ", offset);
    if (offset > 0 && chunk->lines[offset] == chunk->lines[offset - 1]) {
        printf("   | ");
    } else {
        printf("%4d ", chunk->lines[offset]);
    }

    uint8_t instruction = chunk->code[offset];
    switch (instruction) {
        case OP_CONSTANT: return constantInstruction("OP_CONSTANT", chunk, offset);
        case OP_CONSTANT_16: return constant16Instruction("OP_CONSTANT_16", chunk, offset);
        case OP_NONE: return simpleInstruction("OP_NONE", offset);
        case OP_UNBOUND: return simpleInstruction("OP_UNBOUND", offset);
        case OP_IS: return simpleInstruction("OP_IS", offset);
        case OP_IS_NOT: return simpleInstruction("OP_IS_NOT", offset);
        case OP_TRUE: return simpleInstruction("OP_TRUE", offset);
        case OP_FALSE: return simpleInstruction("OP_FALSE", offset);
        case OP_POP: return simpleInstruction("OP_POP", offset);
        case OP_DUP: return simpleInstruction("OP_DUP", offset);
        case OP_SWAP: return simpleInstruction("OP_SWAP", offset);
        case OP_DUP_UNDER: return simpleInstruction("OP_DUP_UNDER", offset);
        case OP_DUP2: return simpleInstruction("OP_DUP2", offset);
        case OP_GET_LOCAL: return byteInstruction("OP_GET_LOCAL", chunk, offset);
        case OP_SET_LOCAL: return byteInstruction("OP_SET_LOCAL", chunk, offset);
        case OP_SET_LOCAL_POP: return byteInstruction("OP_SET_LOCAL_POP", chunk, offset);
        case OP_SET_LOCAL_POP_0:
        case OP_SET_LOCAL_POP_1:
        case OP_SET_LOCAL_POP_2:
        case OP_SET_LOCAL_POP_3:
        case OP_SET_LOCAL_POP_4:
        case OP_SET_LOCAL_POP_5:
        case OP_SET_LOCAL_POP_6:
        case OP_SET_LOCAL_POP_7:
            return simpleInstruction("OP_SET_LOCAL_POP_N", offset);
        case OP_INCR_LOCAL: return byteInstruction("OP_INCR_LOCAL", chunk, offset);
        case OP_CONCAT_LOCAL: {
            uint8_t slot = chunk->code[offset + 1];
            uint8_t cnt  = chunk->code[offset + 2];
            printf("%-16s %4d %4d\n", "OP_CONCAT_LOCAL", slot, cnt);
            return offset + 3;
        }
        case OP_DECR_LOCAL: return byteInstruction("OP_DECR_LOCAL", chunk, offset);
        case OP_GET_GLOBAL: return constantInstruction("OP_GET_GLOBAL", chunk, offset);
        case OP_SET_GLOBAL: return constantInstruction("OP_SET_GLOBAL", chunk, offset);
        case OP_DEFINE_GLOBAL: return constantInstruction("OP_DEFINE_GLOBAL", chunk, offset);
        case OP_GET_UPVALUE: return byteInstruction("OP_GET_UPVALUE", chunk, offset);
        case OP_SET_UPVALUE: return byteInstruction("OP_SET_UPVALUE", chunk, offset);
        case OP_EQUAL: return simpleInstruction("OP_EQUAL", offset);
        case OP_NOT_EQUAL: return simpleInstruction("OP_NOT_EQUAL", offset);
        case OP_GREATER: return simpleInstruction("OP_GREATER", offset);
        case OP_GREATER_EQUAL: return simpleInstruction("OP_GREATER_EQUAL", offset);
        case OP_LESS: return simpleInstruction("OP_LESS", offset);
        case OP_LESS_EQUAL: return simpleInstruction("OP_LESS_EQUAL", offset);
        case OP_ADD: return simpleInstruction("OP_ADD", offset);
        case OP_SUBTRACT: return simpleInstruction("OP_SUBTRACT", offset);
        case OP_MULTIPLY: return simpleInstruction("OP_MULTIPLY", offset);
        case OP_DIVIDE: return simpleInstruction("OP_DIVIDE", offset);
        case OP_FLOOR_DIVIDE: return simpleInstruction("OP_FLOOR_DIVIDE", offset);
        case OP_MODULO: return simpleInstruction("OP_MODULO", offset);
        case OP_POWER: return simpleInstruction("OP_POWER", offset);
        case OP_MATMUL: return simpleInstruction("OP_MATMUL", offset);
        case OP_BIT_AND: return simpleInstruction("OP_BIT_AND", offset);
        case OP_BIT_OR: return simpleInstruction("OP_BIT_OR", offset);
        case OP_BIT_XOR: return simpleInstruction("OP_BIT_XOR", offset);
        case OP_BIT_NOT: return simpleInstruction("OP_BIT_NOT", offset);
        case OP_SHIFT_LEFT: return simpleInstruction("OP_SHIFT_LEFT", offset);
        case OP_SHIFT_RIGHT: return simpleInstruction("OP_SHIFT_RIGHT", offset);
        case OP_NOT: return simpleInstruction("OP_NOT", offset);
        case OP_NEGATE: return simpleInstruction("OP_NEGATE", offset);
        case OP_JUMP: return jumpInstruction("OP_JUMP", 1, chunk, offset);
        case OP_JUMP_IF_FALSE: return jumpInstruction("OP_JUMP_IF_FALSE", 1, chunk, offset);
        case OP_POP_JUMP_IF_FALSE: return jumpInstruction("OP_POP_JUMP_IF_FALSE", 1, chunk, offset);
        case OP_JUMP_IF_NOT_GREATER: return jumpInstruction("OP_JUMP_IF_NOT_GREATER", 1, chunk, offset);
        case OP_JUMP_IF_NOT_LESS: return jumpInstruction("OP_JUMP_IF_NOT_LESS", 1, chunk, offset);
        case OP_JUMP_IF_NOT_EQUAL: return jumpInstruction("OP_JUMP_IF_NOT_EQUAL", 1, chunk, offset);
        case OP_JUMP_IF_NOT_GREATER_EQUAL: return jumpInstruction("OP_JUMP_IF_NOT_GREATER_EQUAL", 1, chunk, offset);
        case OP_JUMP_IF_NOT_LESS_EQUAL: return jumpInstruction("OP_JUMP_IF_NOT_LESS_EQUAL", 1, chunk, offset);
        case OP_JUMP_IF_NOT_LESS_INT_2: return jumpInstruction("OP_JUMP_IF_NOT_LESS_INT_2", 1, chunk, offset);
        case OP_JUMP_IF_TRUE: return jumpInstruction("OP_JUMP_IF_TRUE", 1, chunk, offset);
        case OP_SUB_INT_1: return simpleInstruction("OP_SUB_INT_1", offset);
        case OP_SUB_INT_2: return simpleInstruction("OP_SUB_INT_2", offset);
        case OP_ADD_INT_1: return simpleInstruction("OP_ADD_INT_1", offset);
        case OP_LESS_INT_2: return simpleInstruction("OP_LESS_INT_2", offset);
        case OP_LOOP: return jumpInstruction("OP_LOOP", -1, chunk, offset);
        case OP_CALL: return byteInstruction("OP_CALL", chunk, offset);
        case OP_CALL_0: return simpleInstruction("OP_CALL_0", offset);
        case OP_CALL_1: return simpleInstruction("OP_CALL_1", offset);
        case OP_CALL_2: return simpleInstruction("OP_CALL_2", offset);
        case OP_CALL_3: return simpleInstruction("OP_CALL_3", offset);
        case OP_CALL_VARARGS: return byteInstruction("OP_CALL_VARARGS", chunk, offset);
        case OP_CALL_KW: return byteInstruction("OP_CALL_KW", chunk, offset);
        case OP_CLOSURE: {
            offset++;
            uint8_t constant = chunk->code[offset++];
            printf("%-16s %4d ", "OP_CLOSURE", constant);
            printValue(chunk->constants.values[constant]);
            printf("\n");

            ObjFunction* function = AS_FUNCTION(chunk->constants.values[constant]);
            for (int j = 0; j < function->upvalueCount; j++) {
                int isLocal = chunk->code[offset++];
                int index = chunk->code[offset++];
                printf("%04d      |                     %s %d\n",
                       offset - 2, isLocal ? "local" : "upvalue", index);
            }
            return offset;
        }
        case OP_CLOSE_UPVALUE: return simpleInstruction("OP_CLOSE_UPVALUE", offset);
        case OP_RETURN: return simpleInstruction("OP_RETURN", offset);
        case OP_YIELD: return simpleInstruction("OP_YIELD", offset);
        case OP_AWAIT: return simpleInstruction("OP_AWAIT", offset);
        case OP_BUILD_LIST: return byteInstruction("OP_BUILD_LIST", chunk, offset);
        case OP_BUILD_DICT: return byteInstruction("OP_BUILD_DICT", chunk, offset);
        case OP_BUILD_SET: return byteInstruction("OP_BUILD_SET", chunk, offset);
        case OP_GET_INDEX: return simpleInstruction("OP_GET_INDEX", offset);
        case OP_SET_INDEX: return simpleInstruction("OP_SET_INDEX", offset);
        case OP_SET_INDEX_POP: return simpleInstruction("OP_SET_INDEX_POP", offset);
        case OP_DELETE_INDEX: return simpleInstruction("OP_DELETE_INDEX", offset);
        case OP_SLICE: return simpleInstruction("OP_SLICE", offset);
        case OP_UNPACK: return byteInstruction("OP_UNPACK", chunk, offset);
        case OP_UNPACK_EX: {
            uint8_t before = chunk->code[offset + 1];
            uint8_t after = chunk->code[offset + 2];
            printf("%-16s %4d %4d\n", "OP_UNPACK_EX", before, after);
            return offset + 3;
        }
        case OP_CLASS: return constantInstruction("OP_CLASS", chunk, offset);
        case OP_INHERIT: return byteInstruction("OP_INHERIT", chunk, offset);
        case OP_METHOD: return constantInstruction("OP_METHOD", chunk, offset);
        case OP_GET_PROPERTY: return constantInstruction("OP_GET_PROPERTY", chunk, offset);
        case OP_SET_PROPERTY: return constantInstruction("OP_SET_PROPERTY", chunk, offset);
        case OP_DELETE_PROPERTY: return constantInstruction("OP_DELETE_PROPERTY", chunk, offset);
        case OP_GET_SUPER: return constantInstruction("OP_GET_SUPER", chunk, offset);
        case OP_INVOKE: return invokeInstruction("OP_INVOKE", chunk, offset);
        case OP_INVOKE_KW: return invokeInstruction("OP_INVOKE_KW", chunk, offset);
        case OP_INVOKE_VARARGS: return invokeInstruction("OP_INVOKE_VARARGS", chunk, offset);
        case OP_SUPER_INVOKE: return invokeInstruction("OP_SUPER_INVOKE", chunk, offset);
        case OP_TRY: {
            uint16_t catchOff = (uint16_t)(chunk->code[offset + 1] << 8) | chunk->code[offset + 2];
            uint8_t typeConst = chunk->code[offset + 3];
            printf("%-16s catch -> %d type: %d\n", "OP_TRY", offset + 4 + catchOff, typeConst);
            return offset + 4;
        }
        case OP_POP_TRY: return simpleInstruction("OP_POP_TRY", offset);
        case OP_RAISE: return simpleInstruction("OP_RAISE", offset);
        case OP_RAISE_FROM: return simpleInstruction("OP_RAISE_FROM", offset);
        case OP_MATCH_EXCEPTION: return byteInstruction("OP_MATCH_EXCEPTION", chunk, offset);
        case OP_MATCH_EXCEPTION_STAR: return byteInstruction("OP_MATCH_EXCEPTION_STAR", chunk, offset);
        case OP_STAR_INIT: return simpleInstruction("OP_STAR_INIT", offset);
        case OP_STAR_DROP_MATCH: return simpleInstruction("OP_STAR_DROP_MATCH", offset);
        case OP_STAR_ROTATE_MATCH: return simpleInstruction("OP_STAR_ROTATE_MATCH", offset);
        case OP_STAR_APPEND_RAISE: return simpleInstruction("OP_STAR_APPEND_RAISE", offset);
        case OP_STAR_COMBINE: return simpleInstruction("OP_STAR_COMBINE", offset);
        case OP_RAISE_STAR_REMAINDER: return simpleInstruction("OP_RAISE_STAR_REMAINDER", offset);
        case OP_BEGIN_EXCEPT_STAR: return simpleInstruction("OP_BEGIN_EXCEPT_STAR", offset);
        case OP_BEGIN_EXCEPT: return simpleInstruction("OP_BEGIN_EXCEPT", offset);
        case OP_RERAISE: return simpleInstruction("OP_RERAISE", offset);
        case OP_END_EXCEPT: return simpleInstruction("OP_END_EXCEPT", offset);
        case OP_IN: return simpleInstruction("OP_IN", offset);
        case OP_PRINT: return simpleInstruction("OP_PRINT", offset);
        case OP_LAZY_IMPORT: {
            uint8_t nameConst = chunk->code[offset + 1];
            uint8_t aliasConst = chunk->code[offset + 2];
            printf("%-16s %4d %4d\n", "OP_LAZY_IMPORT", nameConst, aliasConst);
            return offset + 3;
        }
        case OP_IMPORT: {
            uint8_t nameConst = chunk->code[offset + 1];
            uint8_t aliasConst = chunk->code[offset + 2];
            printf("%-16s %4d %4d\n", "OP_IMPORT", nameConst, aliasConst);
            return offset + 3;
        }
        case OP_IMPORT_FROM: {
            uint8_t modConst = chunk->code[offset + 1];
            uint8_t symConst = chunk->code[offset + 2];
            uint8_t aliasConst = chunk->code[offset + 3];
            printf("%-16s %4d %4d %4d\n", "OP_IMPORT_FROM", modConst, symConst, aliasConst);
            return offset + 4;
        }
        case OP_RECORD_DEF: return constantInstruction("OP_RECORD_DEF", chunk, offset);
        case OP_SAFE_GET_PROPERTY: return constantInstruction("OP_SAFE_GET_PROPERTY", chunk, offset);
        case OP_ITER: return simpleInstruction("OP_ITER", offset);
        case OP_NOP: return simpleInstruction("OP_NOP", offset);
        case OP_GET_GLOBAL_16: return constant16Instruction("OP_GET_GLOBAL_16", chunk, offset);
        case OP_SET_GLOBAL_16: return constant16Instruction("OP_SET_GLOBAL_16", chunk, offset);
        case OP_DEFINE_GLOBAL_16: return constant16Instruction("OP_DEFINE_GLOBAL_16", chunk, offset);
        case OP_GET_PROPERTY_16: return constant16Instruction("OP_GET_PROPERTY_16", chunk, offset);
        case OP_SET_PROPERTY_16: return constant16Instruction("OP_SET_PROPERTY_16", chunk, offset);
        case OP_DELETE_PROPERTY_16: return constant16Instruction("OP_DELETE_PROPERTY_16", chunk, offset);
        case OP_CALL_METHOD: return constantInstruction("OP_CALL_METHOD", chunk, offset);
        case OP_CALL_METHOD_16: return constant16Instruction("OP_CALL_METHOD_16", chunk, offset);
        case OP_INVOKE_16: return constant16Instruction("OP_INVOKE_16", chunk, offset);
        case OP_INVOKE_KW_16: return constant16Instruction("OP_INVOKE_KW_16", chunk, offset);
        case OP_INVOKE_VARARGS_16: return constant16Instruction("OP_INVOKE_VARARGS_16", chunk, offset);
        case OP_IMPORT_16: return constant16Instruction("OP_IMPORT_16", chunk, offset);
        case OP_LAZY_IMPORT_16: {
            int idx = (chunk->code[offset + 1] << 8) | chunk->code[offset + 2];
            int alias = (chunk->code[offset + 3] << 8) | chunk->code[offset + 4];
            printf("%-16s %4d %4d\n", "OP_LAZY_IMPORT_16", idx, alias);
            return offset + 5;
        }
        case OP_CLOSURE_16: return constant16Instruction("OP_CLOSURE_16", chunk, offset);
        case OP_CLASS_16: return constant16Instruction("OP_CLASS_16", chunk, offset);
        case OP_METHOD_16: return constant16Instruction("OP_METHOD_16", chunk, offset);
        case OP_FOR_RANGE_NEXT: {
            uint8_t varSlot = chunk->code[offset + 1];
            uint8_t stopSlot = chunk->code[offset + 2];
            uint16_t jump = (uint16_t)(chunk->code[offset + 3] << 8) | chunk->code[offset + 4];
            printf("%-16s var:%d stop:%d -> %d\n", "OP_FOR_RANGE_NEXT", varSlot, stopSlot, offset + 5 + jump);
            return offset + 5;
        }
        case OP_INCR_LOOP: {
            uint8_t varSlot = chunk->code[offset + 1];
            uint8_t stopSlot = chunk->code[offset + 2];
            uint16_t jump = (uint16_t)(chunk->code[offset + 3] << 8) | chunk->code[offset + 4];
            printf("%-16s var:%d stop:%d -> %d\n", "OP_INCR_LOOP", varSlot, stopSlot, offset + 5 - jump);
            return offset + 5;
        }
        default:
            printf("Unknown opcode %d\n", instruction);
            return offset + 1;
    }
}

void disassembleChunk(Chunk* chunk, const char* name) {
    printf("=== %s ===\n", name);
    for (int offset = 0; offset < chunk->count;) {
        offset = disassembleInstruction(chunk, offset);
    }
}
