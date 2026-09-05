#ifndef RUDY_AUDIT_ENGINE_H
#define RUDY_AUDIT_ENGINE_H

#include "rudy/common.h"
#include "rudy/value.h"

#ifdef __cplusplus
extern "C" {
#endif

// CLI command handler for `rudy audit [path] [options]`
int handleAuditCommand(int argc, const char* argv[]);

// Run audit on a root directory and return a Rudy Dict result
Value auditRunAnalysis(const char* projectRoot);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AUDIT_ENGINE_H
