#include "rudy_gguf_tensor_inventory.h"
#include "rudy_llama_scheduler_bridge.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int write_u32(FILE *f, uint32_t v) {
    return fwrite(&v, sizeof(v), 1, f) == 1;
}

static int write_u64(FILE *f, uint64_t v) {
    return fwrite(&v, sizeof(v), 1, f) == 1;
}

static int write_text(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    return write_u64(f, n) && fwrite(s, 1, (size_t)n, f) == (size_t)n;
}

static int write_tensor(FILE *f,
                        const char *name,
                        uint64_t dim,
                        uint32_t quant,
                        uint64_t offset) {
    return write_text(f, name) &&
           write_u32(f, 1) &&
           write_u64(f, dim) &&
           write_u32(f, quant) &&
           write_u64(f, offset);
}

int main(void) {
    const char *path = "rudy_gguf_inventory_fixture.gguf";
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL);

    CHECK(write_u32(f, UINT32_C(0x46554747)));
    CHECK(write_u32(f, 3));
    CHECK(write_u64(f, 3));
    CHECK(write_u64(f, 1));

    CHECK(write_text(f, "general.alignment"));
    CHECK(write_u32(f, 4));
    CHECK(write_u32(f, 32));

    CHECK(write_tensor(f, "token_embd.weight", 8, 0, 0));
    CHECK(write_tensor(f, "blk.0.attn_q.weight", 8, 0, 32));
    CHECK(write_tensor(f, "model.layers.1.mlp.down_proj.weight", 8, 0, 64));

    long table_end = ftell(f);
    CHECK(table_end > 0);
    size_t pad = (size_t)((32 - ((unsigned long)table_end % 32)) % 32);
    for (size_t i = 0; i < pad; ++i) fputc(0, f);
    long data_start = ftell(f);
    CHECK(data_start > 0 && ((unsigned long)data_start % 32) == 0);

    unsigned char block[32];
    for (size_t i = 0; i < sizeof(block); ++i) block[i] = (unsigned char)i;
    CHECK(fwrite(block, 1, sizeof(block), f) == sizeof(block));
    CHECK(fwrite(block, 1, sizeof(block), f) == sizeof(block));
    CHECK(fwrite(block, 1, sizeof(block), f) == sizeof(block));
    fclose(f);

    RudyGgufTensorInventory inventory;
    CHECK(rudy_gguf_tensor_inventory_load(path, &inventory));
    CHECK(inventory.count == 3);
    CHECK(inventory.alignment == 32);
    CHECK(inventory.data_offset == (uint64_t)data_start);

    CHECK(strcmp(inventory.entries[0].name, "token_embd.weight") == 0);
    CHECK(inventory.entries[0].layer == -1);
    CHECK(inventory.entries[0].storage_span == 32);
    CHECK(inventory.entries[0].file_offset == (uint64_t)data_start);

    CHECK(strcmp(inventory.entries[1].name, "blk.0.attn_q.weight") == 0);
    CHECK(inventory.entries[1].layer == 0);
    CHECK(inventory.entries[1].file_offset == (uint64_t)data_start + 32);

    CHECK(strcmp(inventory.entries[2].name, "model.layers.1.mlp.down_proj.weight") == 0);
    CHECK(inventory.entries[2].layer == 1);
    CHECK(inventory.entries[2].storage_span == 32);
    CHECK(inventory.entries[2].elements == 8);
    CHECK(inventory.entries[2].quant_type == 0);

    rudy_gguf_tensor_inventory_free(&inventory);

    RudyLlamaSchedulerBridge *bridge =
        rudy_llama_scheduler_bridge_create_gguf(path, 1);
    CHECK(bridge != NULL);
    CHECK(bridge->status == RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY);
    CHECK(bridge->tensor_count == 3);

    const RudyLlamaTensorInfo *tensor =
        rudy_llama_scheduler_tensor(bridge, 1);
    CHECK(tensor != NULL);
    CHECK(tensor->tensor_id != 0);
    CHECK(tensor->layer == 0);
    CHECK(tensor->device_tier == 2);
    CHECK(tensor->file_offset == (uint64_t)data_start + 32);
    CHECK(tensor->bytes == 32);
    CHECK(tensor->exact_bytes == 0);

    rudy_llama_scheduler_bridge_destroy(bridge);

    /* Automatic bridge selection must fall back from a missing extension ABI
     * to validated GGUF inventory-only mode without claiming READY. */
    bridge = rudy_llama_scheduler_bridge_create_auto((const void *)1, NULL, path, 1);
    CHECK(bridge != NULL);
    CHECK(bridge->status == RUDY_LLAMA_SCHEDULER_INVENTORY_ONLY);
    CHECK(bridge->tensor_count == 3);
    CHECK(rudy_llama_scheduler_tensor(bridge, 2)->layer == 1);
    rudy_llama_scheduler_bridge_destroy(bridge);

    bridge = rudy_llama_scheduler_bridge_create_auto((const void *)1, NULL, NULL, 1);
    CHECK(bridge != NULL);
    CHECK(bridge->status == RUDY_LLAMA_SCHEDULER_ABI_UNAVAILABLE);
    rudy_llama_scheduler_bridge_destroy(bridge);

    bridge = rudy_llama_scheduler_bridge_create_auto((const void *)1, NULL, path, 0);
    CHECK(bridge != NULL);
    CHECK(bridge->status == RUDY_LLAMA_SCHEDULER_DISABLED);
    rudy_llama_scheduler_bridge_destroy(bridge);

    remove(path);

    puts("GGUF tensor inventory + automatic fallback bridge: PASS");
    return 0;
}
