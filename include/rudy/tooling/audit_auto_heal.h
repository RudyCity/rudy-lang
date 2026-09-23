// include/rudy/audit_auto_heal.h
// Rudy Codebase Autonomous Self-Healing & Convergence Remediation Engine
#ifndef RUDY_AUDIT_AUTO_HEAL_H
#define RUDY_AUDIT_AUTO_HEAL_H

#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Audits routes against components and generates remediation patches
// react.self_heal(routes, components) -> dict
Value reactSelfHealNative(int argCount, Value* args);

// Executes iterative convergence loops until 100% health score is achieved
// react.run_self_healing_cycle(routes, components, max_rounds) -> dict
Value reactRunSelfHealingCycleNative(int argCount, Value* args);

struct AuditContext;
int executeAuditAutoHealWithContext(const struct AuditContext* ctx, const char* targetDir, const char* outputFile);
int executeAuditAutoHeal(const char* targetDir, const char* outputFile);

// Registers self-healing functions into the react module
void registerAuditAutoHeal(ObjModule* reactMod);

#endif // RUDY_AUDIT_AUTO_HEAL_H
