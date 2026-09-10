#ifndef RUDY_ENTERPRISE_SECURITY_H
#define RUDY_ENTERPRISE_SECURITY_H

#include "rudy/common.h"
#include "rudy/core/value.h"

// JWT Claim context
typedef struct {
    char token[512];
    bool isValid;
    char subject[64];
    char issuer[64];
    double issuedAt;
    double expiresAt;
} JwtResult;

void initEnterpriseSecurity(void);
Value jwtEncode(Value payloadDict, const char* secret, int expSeconds);
Value jwtDecode(const char* token, const char* secret);
Value rbacDefineRole(const char* role, Value permissionsList);
Value rbacCheckPermission(Value userRoles, const char* requiredPermission);
Value auditLogEvent(const char* event, const char* userId, const char* action, const char* resource, const char* metadataJson);
Value auditVerifyChain(void);
Value maskSensitiveData(const char* input);

#endif // RUDY_ENTERPRISE_SECURITY_H
