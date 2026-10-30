#ifndef RUDY_TIER_BUDGET_H
#define RUDY_TIER_BUDGET_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Planning/accounting only. No allocation, DMA, or physical residency guarantee. */
typedef enum RudyTier { RUDY_TIER_VRAM=0, RUDY_TIER_RAM=1, RUDY_TIER_DISK=2, RUDY_TIER_COUNT=3 } RudyTier;
typedef struct RudyTierBudget {
    uint64_t limit[RUDY_TIER_COUNT];
    uint64_t used[RUDY_TIER_COUNT];
} RudyTierBudget;
typedef struct RudyTensorResidency {
    uint64_t tensor_id;
    uint64_t bytes;
    RudyTier tier;
    int present;
} RudyTensorResidency;
void rudy_tier_budget_init(RudyTierBudget *budget, uint64_t vram, uint64_t ram, uint64_t disk);
int rudy_tier_reserve(RudyTierBudget *budget, RudyTier tier, uint64_t bytes);
int rudy_tier_release(RudyTierBudget *budget, RudyTier tier, uint64_t bytes);
int rudy_tensor_register(RudyTierBudget *budget, RudyTensorResidency *entry, uint64_t id, uint64_t bytes, RudyTier tier);
int rudy_tensor_move(RudyTierBudget *budget, RudyTensorResidency *entry, RudyTier destination);
int rudy_tensor_unregister(RudyTierBudget *budget, RudyTensorResidency *entry);
#ifdef __cplusplus
}
#endif
#endif
