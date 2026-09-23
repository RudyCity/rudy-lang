#ifndef RUDY_AUDIT_ENGINE_H
#define RUDY_AUDIT_ENGINE_H

#include "rudy/common.h"
#include "rudy/core/value.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_AUDIT_ROUTES 512
#define MAX_AUDIT_ACTIONS 512

typedef struct {
    char method[16];
    char path[256];
    char file[512];
    int line;
    bool called;
    bool isSensitive;
    bool hasGuard;
    bool nPlusOneQuery;
    char expectedFields[8][64];
    int expectedCount;
} AuditRoute;

typedef struct {
    char component[128];
    char action[256];
    char method[16];
    char file[512];
    int line;
    bool matched;
    bool methodMismatch;
    char expectedMethod[16];
    bool payloadMismatch;
    char missingField[64];
    char payloadFields[8][64];
    int payloadFieldCount;
} AuditAction;

typedef struct AuditContext {
    AuditRoute routes[MAX_AUDIT_ROUTES];
    int routeCount;
    AuditAction actions[MAX_AUDIT_ACTIONS];
    int actionCount;
    int filesScanned;
    int missingCount;
    int methodMismatchCount;
    int payloadMismatchCount;
    int securityGapCount;
    int nPlusOneCount;
    int ghostCount;
} AuditContext;

// CLI command handler for `rudy audit [path] [options]`
int handleAuditCommand(int argc, const char* argv[]);

// Run audit on a root directory and return a Rudy Dict result
Value auditRunAnalysis(const char* projectRoot);

// Scan directory recursively for routes and frontend actions
void auditScanDirectory(AuditContext* ctx, const char* dir);

// Triangulate backend routes against frontend actions
void auditTriangulateIntegrity(AuditContext* ctx);

// Match client action path against backend route pattern (exact or parameterized)
bool routePathMatches(const char* actPath, const char* routePath);

#ifdef __cplusplus
}
#endif

#endif // RUDY_AUDIT_ENGINE_H
