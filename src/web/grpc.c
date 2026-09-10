#include "rudy/web/grpc.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// =============================================================================
// gRPC HTTP/2 Framing
// =============================================================================

Value grpcFrameMessage(Value messageBytes) {
    if (!IS_OBJ(messageBytes) || AS_OBJ(messageBytes)->type != OBJ_STRING) {
        return OBJ_VAL(copyString("", 0));
    }

    ObjString* str = AS_STRING(messageBytes);
    uint32_t len = (uint32_t)str->length;

    uint8_t header[5];
    header[0] = 0; // uncompressed
    header[1] = (uint8_t)((len >> 24) & 0xFF);
    header[2] = (uint8_t)((len >> 16) & 0xFF);
    header[3] = (uint8_t)((len >> 8) & 0xFF);
    header[4] = (uint8_t)(len & 0xFF);

    char* fullFrame = (char*)malloc(5 + len + 1);
    if (!fullFrame) return OBJ_VAL(copyString("", 0));

    memcpy(fullFrame, header, 5);
    memcpy(fullFrame + 5, str->chars, len);
    fullFrame[5 + len] = '\0';

    ObjString* res = copyString(fullFrame, 5 + len);
    free(fullFrame);
    return OBJ_VAL(res);
}

Value grpcUnframeMessage(const uint8_t* rawData, size_t length) {
    if (!rawData || length < 5) {
        return OBJ_VAL(copyString("", 0));
    }

    uint32_t msgLen = ((uint32_t)rawData[1] << 24) |
                      ((uint32_t)rawData[2] << 16) |
                      ((uint32_t)rawData[3] << 8)  |
                      ((uint32_t)rawData[4]);

    if (length < 5 + msgLen) {
        msgLen = (uint32_t)(length - 5);
    }

    return OBJ_VAL(copyString((const char*)(rawData + 5), (int)msgLen));
}

// =============================================================================
// gRPC Channel Client Factory
// =============================================================================

Value createGrpcChannel(const char* host, int port) {
    ObjDict* chan = newDict();
    push(OBJ_VAL(chan));

    dictSet(chan, OBJ_VAL(copyString("host", 4)), OBJ_VAL(copyString(host, (int)strlen(host))));
    dictSet(chan, OBJ_VAL(copyString("port", 4)), INT_VAL(port));
    dictSet(chan, OBJ_VAL(copyString("is_connected", 12)), BOOL_VAL(true));

    return pop();
}

Value createGrpcModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("grpc", 4)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString("1.62.0", 6)));

    return pop();
}
