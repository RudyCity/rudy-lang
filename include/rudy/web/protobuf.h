#ifndef RUDY_PROTOBUF_H
#define RUDY_PROTOBUF_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// C11 Protocol Buffers Binary Serialization & Deserialization
// =============================================================================

typedef enum {
    PROTO_WIRE_VARINT = 0,
    PROTO_WIRE_FIXED64 = 1,
    PROTO_WIRE_LENGTH_DELIMITED = 2,
    PROTO_WIRE_START_GROUP = 3,
    PROTO_WIRE_END_GROUP = 4,
    PROTO_WIRE_FIXED32 = 5
} ProtoWireType;

// Encode a Rudy dictionary of {fieldNumber: value} into Protobuf binary bytes
Value protoEncodeMessage(Value fieldsDict);

// Decode Protobuf binary bytes into a Rudy dictionary of {fieldNumber: value}
Value protoDecodeMessage(const uint8_t* buffer, size_t length);

// Factory function returning protobuf module dictionary
Value createProtobufModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_PROTOBUF_H
