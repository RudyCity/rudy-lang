#include "rudy_llama_scheduler_bridge.h"

#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

typedef struct FakeTensor {
    const char *name;
    uint64_t bytes;
    int32_t layer;
    int32_t tier;
} FakeTensor;

typedef struct FakeModel {
    FakeTensor tensors[3];
    size_t count;
} FakeModel;

static int32_t abi_ok(void) { return RUDY_LLAMA_SCHEDULER_ABI_VERSION; }
static int32_t abi_bad(void) { return RUDY_LLAMA_SCHEDULER_ABI_VERSION + 1; }

static size_t tensor_count(const void *model) {
    return ((const FakeModel *)model)->count;
}

static int32_t tensor_info(const void *model,
                           size_t index,
                           char *name,
                           size_t name_capacity,
                           uint64_t *bytes,
                           int32_t *layer,
                           int32_t *tier) {
    const FakeModel *m = (const FakeModel *)model;
    if (index >= m->count || !name || name_capacity == 0 ||
        !bytes || !layer || !tier) return 0;

    const FakeTensor *t = &m->tensors[index];
    if (strlen(t->name) + 1 > name_capacity) return 0;
    strcpy(name, t->name);
    *bytes = t->bytes;
    *layer = t->layer;
    *tier = t->tier;
    return 1;
}

int main(void) {
    FakeModel model = {
        {
            {"token_embd.weight", 1024, -1, 1},
            {"blk.0.attn_q.weight", 2048, 0, 0},
            {"blk.1.attn_q.weight", 2048, 1, 2},
        },
        3
    };

    RudyLlamaSchedulerProvider provider = {
        abi_ok, tensor_count, tensor_info
    };

    RudyLlamaSchedulerBridge *bridge =
        rudy_llama_scheduler_bridge_create(&model, 0, &provider);
    CHECK(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_DISABLED);
    rudy_llama_scheduler_bridge_destroy(bridge);

    bridge = rudy_llama_scheduler_bridge_create(&model, 1, NULL);
    CHECK(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_ABI_UNAVAILABLE);
    rudy_llama_scheduler_bridge_destroy(bridge);

    RudyLlamaSchedulerProvider bad = {
        abi_bad, tensor_count, tensor_info
    };
    bridge = rudy_llama_scheduler_bridge_create(&model, 1, &bad);
    CHECK(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_ABI_MISMATCH);
    rudy_llama_scheduler_bridge_destroy(bridge);

    bridge = rudy_llama_scheduler_bridge_create(&model, 1, &provider);
    CHECK(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_READY);
    CHECK(bridge->tensor_count == 3);

    const RudyLlamaTensorInfo *a = rudy_llama_scheduler_tensor(bridge, 0);
    const RudyLlamaTensorInfo *b = rudy_llama_scheduler_tensor(bridge, 1);
    CHECK(a && b);
    CHECK(strcmp(a->name, "token_embd.weight") == 0);
    CHECK(b->layer == 0 && b->bytes == 2048);
    CHECK(a->tensor_id != 0 && b->tensor_id != 0 && a->tensor_id != b->tensor_id);

    uint64_t stable = b->tensor_id;
    rudy_llama_scheduler_bridge_destroy(bridge);

    bridge = rudy_llama_scheduler_bridge_create(&model, 1, &provider);
    CHECK(bridge && rudy_llama_scheduler_tensor(bridge, 1)->tensor_id == stable);
    rudy_llama_scheduler_bridge_destroy(bridge);

    model.tensors[2].name = "blk.0.attn_q.weight";
    bridge = rudy_llama_scheduler_bridge_create(&model, 1, &provider);
    CHECK(bridge && bridge->status == RUDY_LLAMA_SCHEDULER_INVENTORY_ERROR);
    rudy_llama_scheduler_bridge_destroy(bridge);

    CHECK(strcmp(rudy_llama_scheduler_status_name(RUDY_LLAMA_SCHEDULER_READY), "ready") == 0);
    puts("llama scheduler capability/inventory bridge: PASS");
    return 0;
}
