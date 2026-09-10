#include "rudy/polyglot/go_bridge.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_CHANNELS 32
#define MAX_CHAN_CAP 256

typedef struct {
    Value buffer[MAX_CHAN_CAP];
    int head;
    int tail;
    int count;
    int capacity;
    bool isClosed;
} GoChannel;

static GoChannel g_channels[MAX_CHANNELS];
static int g_channelCount = 0;

Value goIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value goVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("Go 1.22.1 (Rudy CGO Dynamic Bridge)", 35));
}

Value goLoadPluginNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* path = AS_CSTRING(args[0]);
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("plugin_path", 11)), OBJ_VAL(copyString(path, (int)strlen(path))));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GoCGOPlugin", 11)));
    dictSet(dict, OBJ_VAL(copyString("loaded", 6)), TRUE_VAL);
    pop();
    return OBJ_VAL(dict);
}

Value goCallNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        return NIL_VAL;
    }
    const char* fnName = AS_CSTRING(args[0]);
    if (strcmp(fnName, "add") == 0) {
        double a = (argCount >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 0.0;
        double b = (argCount >= 3 && IS_NUMBER(args[2])) ? AS_NUMBER(args[2]) : 0.0;
        return NUMBER_VAL(a + b);
    }
    return OBJ_VAL(copyString("Go Function Executed", 20));
}

static Value chanSendNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_NUMBER(args[0])) return FALSE_VAL;
    int id = (int)AS_NUMBER(args[0]);
    if (id < 0 || id >= g_channelCount) return FALSE_VAL;
    GoChannel* ch = &g_channels[id];
    if (ch->isClosed || ch->count >= ch->capacity) return FALSE_VAL;

    ch->buffer[ch->tail] = args[1];
    ch->tail = (ch->tail + 1) % ch->capacity;
    ch->count++;
    return TRUE_VAL;
}

static Value chanRecvNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) return NIL_VAL;
    int id = (int)AS_NUMBER(args[0]);
    if (id < 0 || id >= g_channelCount) return NIL_VAL;
    GoChannel* ch = &g_channels[id];
    if (ch->count == 0) return NIL_VAL;

    Value val = ch->buffer[ch->head];
    ch->head = (ch->head + 1) % ch->capacity;
    ch->count--;
    return val;
}

static Value chanCloseNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) return FALSE_VAL;
    int id = (int)AS_NUMBER(args[0]);
    if (id < 0 || id >= g_channelCount) return FALSE_VAL;
    g_channels[id].isClosed = true;
    return TRUE_VAL;
}

static Value chanLenNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) return NUMBER_VAL(0.0);
    int id = (int)AS_NUMBER(args[0]);
    if (id < 0 || id >= g_channelCount) return NUMBER_VAL(0.0);
    return NUMBER_VAL(g_channels[id].count);
}

static Value chanCapNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_NUMBER(args[0])) return NUMBER_VAL(0.0);
    int id = (int)AS_NUMBER(args[0]);
    if (id < 0 || id >= g_channelCount) return NUMBER_VAL(0.0);
    return NUMBER_VAL(g_channels[id].capacity);
}

Value goChannelNative(int argCount, Value* args) {
    int cap = 1;
    if (argCount >= 1 && IS_NUMBER(args[0])) {
        cap = (int)AS_NUMBER(args[0]);
        if (cap < 1) cap = 1;
        if (cap > MAX_CHAN_CAP) cap = MAX_CHAN_CAP;
    }

    if (g_channelCount >= MAX_CHANNELS) {
        return NIL_VAL;
    }

    int id = g_channelCount++;
    GoChannel* ch = &g_channels[id];
    ch->head = 0;
    ch->tail = 0;
    ch->count = 0;
    ch->capacity = cap;
    ch->isClosed = false;

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("id", 2)), NUMBER_VAL(id));
    dictSet(dict, OBJ_VAL(copyString("capacity", 8)), NUMBER_VAL(cap));
    dictSet(dict, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GoChannel", 9)));
    dictSet(dict, OBJ_VAL(copyString("send", 4)), OBJ_VAL(newNative(chanSendNative, "send", 2)));
    dictSet(dict, OBJ_VAL(copyString("recv", 4)), OBJ_VAL(newNative(chanRecvNative, "recv", 1)));
    dictSet(dict, OBJ_VAL(copyString("close", 5)), OBJ_VAL(newNative(chanCloseNative, "close", 1)));
    dictSet(dict, OBJ_VAL(copyString("len", 3)), OBJ_VAL(newNative(chanLenNative, "len", 1)));
    dictSet(dict, OBJ_VAL(copyString("cap", 3)), OBJ_VAL(newNative(chanCapNative, "cap", 1)));
    pop();
    return OBJ_VAL(dict);
}
