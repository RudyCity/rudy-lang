#ifndef RUDY_GRPC_H
#define RUDY_GRPC_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// C11 gRPC Channel & Framing Client/Server Subsystem
// =============================================================================

typedef struct {
    uint8_t compressedFlag;
    uint32_t messageLength;
    uint8_t data[4096];
} GrpcFrame;

// Frame payload with 5-byte gRPC header
Value grpcFrameMessage(Value messageBytes);

// Unframe payload from 5-byte gRPC header
Value grpcUnframeMessage(const uint8_t* rawData, size_t length);

// Factory function creating a gRPC Channel client dictionary
Value createGrpcChannel(const char* host, int port);

// Factory function returning grpc module dictionary
Value createGrpcModule(void);

#ifdef __cplusplus
}
#endif

#endif // RUDY_GRPC_H
