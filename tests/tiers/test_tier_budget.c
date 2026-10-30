#include "rudy_tier_budget.h"
#include <stdint.h>
#include <stdio.h>
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL line %d: %s\n",__LINE__,#expr); return 1; } } while(0)
int main(void) {
    RudyTierBudget b;
    RudyTensorResidency a={0}, c={0};
    rudy_tier_budget_init(&b,100,200,500);
    CHECK(rudy_tensor_register(&b,&a,1,80,RUDY_TIER_VRAM));
    CHECK(!rudy_tensor_register(&b,&c,2,30,RUDY_TIER_VRAM));
    CHECK(!c.present && b.used[0]==80);
    CHECK(rudy_tensor_register(&b,&c,2,150,RUDY_TIER_RAM));
    CHECK(!rudy_tensor_move(&b,&c,RUDY_TIER_VRAM));
    CHECK(c.tier==RUDY_TIER_RAM && b.used[1]==150);
    CHECK(rudy_tensor_move(&b,&a,RUDY_TIER_DISK));
    CHECK(b.used[0]==0 && b.used[2]==80);
    CHECK(!rudy_tensor_move(&b,&c,RUDY_TIER_VRAM));
    CHECK(rudy_tensor_unregister(&b,&a));
    CHECK(rudy_tensor_unregister(&b,&c));
    CHECK(!rudy_tensor_unregister(&b,&c));
    CHECK(b.used[0]==0 && b.used[1]==0 && b.used[2]==0);
    CHECK(!rudy_tier_reserve(&b,RUDY_TIER_RAM,UINT64_MAX));
    CHECK(!rudy_tier_release(&b,RUDY_TIER_RAM,1));
    puts("tier budget and residency accounting: PASS");
    return 0;
}
