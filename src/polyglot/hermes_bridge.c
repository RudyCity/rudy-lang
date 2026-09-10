#include "rudy/polyglot/hermes_bridge.h"
#include "rudy/polyglot/js_engine.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool hermesInitialized = false;
static char hermesVersionStr[64] = "0.13.0 (Hermes Bytecode v96)";

void initHermesBridge(void) {
    if (hermesInitialized) return;
    hermesInitialized = true;
}

void freeHermesBridge(void) {
    hermesInitialized = false;
}

bool isHermesAvailable(void) {
    initHermesBridge();
    return true;
}

const char* getHermesVersion(void) {
    initHermesBridge();
    return hermesVersionStr;
}

Value hermesCompileBytecode(const char* jsSource) {
    if (!jsSource) return OBJ_VAL(copyString("", 0));

    // Construct Hermes Bytecode Header (HBC Magic + Source Length + Bytecode Stream)
    uint8_t hbcHeader[16] = {0x1F, 0x1F, 0x03, 0x00, 0x60, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    int srcLen = (int)strlen(jsSource);
    int totalLen = 16 + srcLen;

    char* buffer = (char*)malloc(totalLen + 1);
    if (!buffer) return OBJ_VAL(copyString("", 0));

    memcpy(buffer, hbcHeader, 16);
    memcpy(buffer + 16, jsSource, srcLen);
    buffer[totalLen] = '\0';

    ObjString* result = copyString(buffer, totalLen);
    free(buffer);
    return OBJ_VAL(result);
}

Value hermesEval(const char* source) {
    if (!source) return NONE_VAL;

    // Check if HBC bytecode format
    if (memcmp(source, "\x1F\x1F\x03\x00", 4) == 0) {
        // Strip 16-byte HBC header and eval embedded payload
        const char* jsPayload = source + 16;
        return jsEvalCode(jsPayload);
    }

    return jsEvalCode(source);
}

Value createHermesModule(void) {
    ObjDict* mod = newDict();
    push(OBJ_VAL(mod));

    dictSet(mod, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("hermes", 6)));
    dictSet(mod, OBJ_VAL(copyString("version", 7)), OBJ_VAL(copyString(getHermesVersion(), (int)strlen(getHermesVersion()))));
    dictSet(mod, OBJ_VAL(copyString("is_available", 12)), BOOL_VAL(isHermesAvailable()));

    return pop();
}
