#include "rudy/chunk.h"
#include "rudy/memory.h"
#include "rudy/object.h"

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

int addConstant(Chunk* chunk, Value value) {
    writeValueArray(&chunk->constants, value);
    return chunk->constants.count - 1;
}

static void serializeValue(FILE* f, Value val) {
    uint8_t type = (uint8_t)val.type;
    fwrite(&type, sizeof(uint8_t), 1, f);

    switch (val.type) {
        case VAL_NONE: break;
        case VAL_BOOL: {
            uint8_t b = AS_BOOL(val) ? 1 : 0;
            fwrite(&b, sizeof(uint8_t), 1, f);
            break;
        }
        case VAL_INT: {
            int64_t v = AS_INT(val);
            fwrite(&v, sizeof(int64_t), 1, f);
            break;
        }
        case VAL_FLOAT: {
            double v = AS_FLOAT(val);
            fwrite(&v, sizeof(double), 1, f);
            break;
        }
        case VAL_OBJ: {
            Obj* obj = AS_OBJ(val);
            uint8_t objType = (uint8_t)obj->type;
            fwrite(&objType, sizeof(uint8_t), 1, f);

            if (objType == OBJ_STRING) {
                ObjString* s = (ObjString*)obj;
                uint32_t len = (uint32_t)s->length;
                fwrite(&len, sizeof(uint32_t), 1, f);
                fwrite(s->chars, sizeof(char), len, f);
            } else if (objType == OBJ_FUNCTION) {
                ObjFunction* fn = (ObjFunction*)obj;
                uint32_t arity = (uint32_t)fn->arity;
                uint32_t upvalues = (uint32_t)fn->upvalueCount;
                uint8_t isGen = fn->isGenerator ? 1 : 0;
                fwrite(&arity, sizeof(uint32_t), 1, f);
                fwrite(&upvalues, sizeof(uint32_t), 1, f);
                fwrite(&isGen, sizeof(uint8_t), 1, f);

                if (fn->name != NULL) {
                    uint32_t nlen = (uint32_t)fn->name->length;
                    fwrite(&nlen, sizeof(uint32_t), 1, f);
                    fwrite(fn->name->chars, sizeof(char), nlen, f);
                } else {
                    uint32_t nlen = 0;
                    fwrite(&nlen, sizeof(uint32_t), 1, f);
                }

                // Recursively write function chunk
                uint32_t codeCount = (uint32_t)fn->chunk.count;
                fwrite(&codeCount, sizeof(uint32_t), 1, f);
                fwrite(fn->chunk.code, sizeof(uint8_t), codeCount, f);
                fwrite(fn->chunk.lines, sizeof(int), codeCount, f);

                uint32_t constCount = (uint32_t)fn->chunk.constants.count;
                fwrite(&constCount, sizeof(uint32_t), 1, f);
                for (int i = 0; i < fn->chunk.constants.count; i++) {
                    serializeValue(f, fn->chunk.constants.values[i]);
                }
            }
            break;
        }
    }
}

static Value deserializeValue(FILE* f) {
    uint8_t type;
    if (fread(&type, sizeof(uint8_t), 1, f) != 1) return NONE_VAL;

    switch (type) {
        case VAL_NONE: return NONE_VAL;
        case VAL_BOOL: {
            uint8_t b;
            fread(&b, sizeof(uint8_t), 1, f);
            return BOOL_VAL(b != 0);
        }
        case VAL_INT: {
            int64_t v;
            fread(&v, sizeof(int64_t), 1, f);
            return INT_VAL(v);
        }
        case VAL_FLOAT: {
            double v;
            fread(&v, sizeof(double), 1, f);
            return FLOAT_VAL(v);
        }
        case VAL_OBJ: {
            uint8_t objType;
            fread(&objType, sizeof(uint8_t), 1, f);

            if (objType == OBJ_STRING) {
                uint32_t len;
                fread(&len, sizeof(uint32_t), 1, f);
                char* buf = ALLOCATE(char, len + 1);
                fread(buf, sizeof(char), len, f);
                buf[len] = '\0';
                return OBJ_VAL(takeString(buf, (int)len));
            } else if (objType == OBJ_FUNCTION) {
                ObjFunction* fn = newFunction();
                uint32_t arity, upvalues;
                uint8_t isGen;
                fread(&arity, sizeof(uint32_t), 1, f);
                fread(&upvalues, sizeof(uint32_t), 1, f);
                fread(&isGen, sizeof(uint8_t), 1, f);
                fn->arity = (int)arity;
                fn->upvalueCount = (int)upvalues;
                fn->isGenerator = (isGen != 0);

                uint32_t nlen;
                fread(&nlen, sizeof(uint32_t), 1, f);
                if (nlen > 0) {
                    char* nbuf = ALLOCATE(char, nlen + 1);
                    fread(nbuf, sizeof(char), nlen, f);
                    nbuf[nlen] = '\0';
                    fn->name = takeString(nbuf, (int)nlen);
                }

                uint32_t codeCount;
                fread(&codeCount, sizeof(uint32_t), 1, f);
                fn->chunk.count = (int)codeCount;
                fn->chunk.capacity = (int)codeCount;
                fn->chunk.code = ALLOCATE(uint8_t, codeCount);
                fn->chunk.lines = ALLOCATE(int, codeCount);
                fread(fn->chunk.code, sizeof(uint8_t), codeCount, f);
                fread(fn->chunk.lines, sizeof(int), codeCount, f);

                uint32_t constCount;
                fread(&constCount, sizeof(uint32_t), 1, f);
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

bool serializeChunk(Chunk* chunk, const char* filepath) {
    FILE* f = fopen(filepath, "wb");
    if (f == NULL) return false;

    uint32_t magic = RDYC_MAGIC;
    uint32_t version = RDYC_VERSION;
    fwrite(&magic, sizeof(uint32_t), 1, f);
    fwrite(&version, sizeof(uint32_t), 1, f);

    uint32_t count = (uint32_t)chunk->count;
    fwrite(&count, sizeof(uint32_t), 1, f);
    fwrite(chunk->code, sizeof(uint8_t), count, f);
    fwrite(chunk->lines, sizeof(int), count, f);

    uint32_t constCount = (uint32_t)chunk->constants.count;
    fwrite(&constCount, sizeof(uint32_t), 1, f);
    for (int i = 0; i < chunk->constants.count; i++) {
        serializeValue(f, chunk->constants.values[i]);
    }

    fclose(f);
    return true;
}

bool deserializeChunk(Chunk* chunk, const char* filepath) {
    FILE* f = fopen(filepath, "rb");
    if (f == NULL) return false;

    uint32_t magic, version;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != RDYC_MAGIC) {
        fclose(f);
        return false;
    }
    if (fread(&version, sizeof(uint32_t), 1, f) != 1 || version != RDYC_VERSION) {
        fclose(f);
        return false;
    }

    uint32_t count;
    if (fread(&count, sizeof(uint32_t), 1, f) != 1) {
        fclose(f);
        return false;
    }

    chunk->count = (int)count;
    chunk->capacity = (int)count;
    chunk->code = ALLOCATE(uint8_t, count);
    chunk->lines = ALLOCATE(int, count);
    if (fread(chunk->code, sizeof(uint8_t), count, f) != count) {
        fclose(f);
        return false;
    }
    if (fread(chunk->lines, sizeof(int), count, f) != count) {
        fclose(f);
        return false;
    }

    uint32_t constCount;
    if (fread(&constCount, sizeof(uint32_t), 1, f) != 1) {
        fclose(f);
        return false;
    }
    for (uint32_t i = 0; i < constCount; i++) {
        Value cval = deserializeValue(f);
        writeValueArray(&chunk->constants, cval);
    }

    fclose(f);
    return true;
}
