#include "rudy_tier_budget.h"
#include <string.h>
static int valid(RudyTier tier) { return tier >= RUDY_TIER_VRAM && tier < RUDY_TIER_COUNT; }
void rudy_tier_budget_init(RudyTierBudget *budget, uint64_t vram, uint64_t ram, uint64_t disk) {
    if (!budget) return;
    memset(budget, 0, sizeof(*budget));
    budget->limit[0]=vram; budget->limit[1]=ram; budget->limit[2]=disk;
}
int rudy_tier_reserve(RudyTierBudget *budget, RudyTier tier, uint64_t bytes) {
    if (!budget || !valid(tier)) return 0;
    if (budget->used[tier] > budget->limit[tier] || bytes > budget->limit[tier]-budget->used[tier]) return 0;
    budget->used[tier] += bytes;
    return 1;
}
int rudy_tier_release(RudyTierBudget *budget, RudyTier tier, uint64_t bytes) {
    if (!budget || !valid(tier) || bytes > budget->used[tier]) return 0;
    budget->used[tier] -= bytes;
    return 1;
}
int rudy_tensor_register(RudyTierBudget *budget, RudyTensorResidency *entry, uint64_t id, uint64_t bytes, RudyTier tier) {
    if (!budget || !entry || entry->present || !rudy_tier_reserve(budget,tier,bytes)) return 0;
    entry->tensor_id=id; entry->bytes=bytes; entry->tier=tier; entry->present=1;
    return 1;
}
int rudy_tensor_move(RudyTierBudget *budget, RudyTensorResidency *entry, RudyTier destination) {
    if (!budget || !entry || !entry->present || !valid(destination)) return 0;
    if (destination == entry->tier) return 1;
    if (budget->used[entry->tier] < entry->bytes) return 0;
    /* Reserve destination BEFORE releasing source. Failure leaves source untouched. */
    if (!rudy_tier_reserve(budget,destination,entry->bytes)) return 0;
    rudy_tier_release(budget,entry->tier,entry->bytes);
    entry->tier=destination;
    return 1;
}
int rudy_tensor_unregister(RudyTierBudget *budget, RudyTensorResidency *entry) {
    if (!budget || !entry || !entry->present) return 0;
    if (!rudy_tier_release(budget,entry->tier,entry->bytes)) return 0;
    entry->present=0; return 1;
}
