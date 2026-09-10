#include "rudy/web/protobuf.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// =============================================================================
// Low-Level Varint Encoding / Decoding (1-Cycle Fast Path)
// =============================================================================

static inline int encodeVarint(uint64_t value, uint8_t* buffer) {
    if (value < 0x80) {
        buffer[0] = (uint8_t)value;
        return 1;
    }
    int i = 0;
    while (value >= 0x80) {
        buffer[i++] = (uint8_t)((value & 0x7F) | 0x80);
        value >>= 7;
    }
    buffer[i++] = (uint8_t)(value & 0x7F);
    return i;
}

static inline bool decodeVarint(const uint8_t** ptr, const uint8_t* end, uint64_t* outVal) {
    if (*ptr >= end) return false;
    uint8_t byte = **ptr;
    if (!(byte & 0x80)) {
        *outVal = (uint64_t)byte;
        (*ptr)++;
        return true;
    }
    (*ptr)++;
    uint64_t result = (uint64_t)(byte & 0x7F);
    int shift = 7;
    while (*ptr < end) {
        byte = **ptr;
        (*ptr)++;
        result |= ((uint64_t)(byte & 0x7F)) << shift;
        if (!(byte & 0x80)) {
            *outVal = result;
            return true;
        }
        shift += 7;
        if (shift >= 64) return false;
    }
    return false;
}

// =============================================================================
// Protobuf Message Encoder
// =============================================================================

Value protoEncodeMessage(Value fieldsDict) {
    if (!IS_OBJ(fieldsDict) || AS_OBJ(fieldsDict)->type != OBJ_DICT) {
        return OBJ_VAL(copyString("", 0));
    }

    ObjDict* dict = AS_DICT(fieldsDict);
    uint8_t buffer[8192];
    int bufPos = 0;

    for (int i = 0; i < dict->capacity; i++) {
        DictEntry* entry = &dict->entries[i];
        if (!entry->isOccupied || entry->isTombstone) continue;

        int fieldNum = 1;
        if (IS_INT(entry->key)) {
            fieldNum = (int)AS_INT(entry->key);
        } else if (IS_STRING(entry->key)) {
            fieldNum = atoi(AS_CSTRING(entry->key));
            if (fieldNum <= 0) fieldNum = i + 1;
        }

        Value val = entry->value;
        if (IS_INT(val)) {
            // Wire type 0 (Varint)
            uint32_t tag = (uint32_t)((fieldNum << 3) | PROTO_WIRE_VARINT);
            bufPos += encodeVarint(tag, buffer + bufPos);
            bufPos += encodeVarint((uint64_t)AS_INT(val), buffer + bufPos);
        } else if (IS_BOOL(val)) {
            uint32_t tag = (uint32_t)((fieldNum << 3) | PROTO_WIRE_VARINT);
            bufPos += encodeVarint(tag, buffer + bufPos);
            buffer[bufPos++] = AS_BOOL(val) ? 1 : 0;
        } else if (IS_FLOAT(val)) {
            // Wire type 1 (Fixed64)
            uint32_t tag = (uint32_t)((fieldNum << 3) | PROTO_WIRE_FIXED64);
            bufPos += encodeVarint(tag, buffer + bufPos);
            double d = AS_FLOAT(val);
            memcpy(buffer + bufPos, &d, sizeof(double));
            bufPos += sizeof(double);
        } else if (IS_STRING(val)) {
            // Wire type 2 (Length-delimited)
            uint32_t tag = (uint32_t)((fieldNum << 3) | PROTO_WIRE_LENGTH_DELIMITED);
            bufPos += encodeVarint(tag, buffer + bufPos);
            ObjString* str = AS_STRING(val);
            bufPos += encodeVarint((uint64_t)str->length, buffer + bufPos);
            memcpy(buffer + bufPos, str->chars, str->length);
            bufPos += str->length;
        }
    }

    return OBJ_VAL(copyString((const char*)buffer, bufPos));
}

// =============================================================================
// Protobuf Message Decoder
// =============================================================================

Value protoDecodeMessage(const uint8_t* buffer, size_t length) {
    ObjDict* result = newDict();
    push(OBJ_VAL(result));

    const uint8_t* ptr = buffer;
    const uint8_t* end = buffer + length;

    while (ptr < end) {
        uint64_t tag = 0;
        if (!decodeVarint(&ptr, end, &tag)) break;

        int fieldNumber = (int)(tag >> 3);
        int wireType = (int)(tag & 0x07);

        char numKey[32];
        snprintf(numKey, sizeof(numKey), "%d", fieldNumber);
        Value keyVal = OBJ_VAL(copyString(numKey, (int)strlen(numKey)));

        switch (wireType) {
            case PROTO_WIRE_VARINT: {
                uint64_t intVal = 0;
                if (!decodeVarint(&ptr, end, &intVal)) break;
                dictSet(result, keyVal, INT_VAL((int64_t)intVal));
                break;
            }
            case PROTO_WIRE_FIXED64: {
                if (ptr + 8 > end) break;
                double d = 0;
                memcpy(&d, ptr, 8);
                ptr += 8;
                dictSet(result, keyVal, FLOAT_VAL(d));
                break;
            }
            case PROTO_WIRE_LENGTH_DELIMITED: {
                uint64_t strLen = 0;
                if (!decodeVarint(&ptr, end, &strLen)) break;
                if (ptr + strLen > end) break;
                ObjString* str = copyString((const char*)ptr, (int)strLen);
                ptr += strLen;
                dictSet(result, keyVal, OBJ_VAL(str));
                break;
            }
            default:
                // Skip unknown
                break;
        }
    }

    return pop();
}

// =============================================================================
// Protobuf Module Factory
// =============================================================================

Value createProtobufModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("protobuf", 8)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("proto3", 6)));

    return pop();
}
