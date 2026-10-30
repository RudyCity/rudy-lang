#include "rudy_tensor_residency.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main(void) {
    RudyTensorRecord records[4];
    RudyResidencyManager m;
    const char payload[] = "tensor-a";
    uint64_t payload_bytes = (uint64_t)strlen(payload);
    uint64_t hash = rudy_tensor_hash64(payload, (size_t)payload_bytes);
    RudyTensorRecord snap;

    CHECK(hash != 0);
    CHECK(rudy_residency_init(&m, records, 4, 128, 128, 1024));
    CHECK(rudy_residency_register(&m, 10, hash, payload_bytes, RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&m, 20, 22, 64, RUDY_TIER_VRAM));
    CHECK(rudy_residency_register(&m, 30, 33, 128, RUDY_TIER_RAM));
    CHECK(!rudy_residency_register(&m, 10, hash, 1, RUDY_TIER_RAM));

    RudyTensorRecord *a = rudy_residency_find(&m, 10);
    RudyTensorRecord *b = rudy_residency_find(&m, 20);
    CHECK(a && b && a->generation == 1 && a->content_hash == hash);
    CHECK(rudy_residency_verify_content(&m, 10, payload, strlen(payload)));
    CHECK(!rudy_residency_verify_content(&m, 10, "tensor-b", strlen("tensor-b")));

    CHECK(rudy_residency_acquire_owner(&m, 10, 1001));
    CHECK(!rudy_residency_acquire_owner(&m, 10, 1001));
    CHECK(rudy_residency_snapshot(&m, 10, &snap));
    CHECK(snap.owner_count == 1 && snap.owner_tokens[0] == 1001);
    CHECK(rudy_residency_release_owner(&m, 10, 1001));
    CHECK(!rudy_residency_release_owner(&m, 10, 1001));

    CHECK(rudy_residency_acquire(&m, 10));
    CHECK(rudy_residency_pick_evictable(&m, RUDY_TIER_VRAM) == b);
    CHECK(rudy_residency_pin(&m, 20));
    CHECK(rudy_residency_pick_evictable(&m, RUDY_TIER_VRAM) == NULL);
    CHECK(!rudy_residency_move(&m, 10, RUDY_TIER_RAM, a->generation));
    CHECK(rudy_residency_release(&m, 10));
    CHECK(rudy_residency_unpin(&m, 20));

    CHECK(rudy_residency_begin_io(&m, 20));
    CHECK(rudy_residency_pick_evictable_snapshot(&m, RUDY_TIER_VRAM, &snap));
    CHECK(snap.tensor_id == 10);
    CHECK(rudy_residency_end_io(&m, 20));

    uint64_t gen = a->generation;
    CHECK(rudy_residency_move(&m, 10, RUDY_TIER_DISK, gen));
    CHECK(a->generation == gen + 1 && a->tier == RUDY_TIER_DISK);
    CHECK(!rudy_residency_move(&m, 10, RUDY_TIER_RAM, gen));

    uint64_t before_gen = b->generation;
    RudyTier before_tier = b->tier;
    CHECK(!rudy_residency_move(&m, 20, RUDY_TIER_RAM, before_gen));
    CHECK(b->generation == before_gen && b->tier == before_tier);

    CHECK(rudy_residency_unregister(&m, 10));
    CHECK(rudy_residency_unregister(&m, 20));
    CHECK(rudy_residency_unregister(&m, 30));
    CHECK(m.budget.used[RUDY_TIER_VRAM] == 0);
    CHECK(m.budget.used[RUDY_TIER_RAM] == 0);
    CHECK(m.budget.used[RUDY_TIER_DISK] == 0);
    rudy_residency_destroy(&m);

    puts("tensor residency ownership/generation/eviction: PASS");
    return 0;
}
