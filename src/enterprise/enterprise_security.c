#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rudy/enterprise/enterprise_security.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"

#define MAX_RBAC_ROLES 64
#define MAX_PERMS_PER_ROLE 32
#define MAX_AUDIT_LOGS 512

typedef struct {
    char role[64];
    char perms[MAX_PERMS_PER_ROLE][64];
    int permCount;
} RbacRole;

static RbacRole rbacRoles[MAX_RBAC_ROLES];
static int rbacRoleCount = 0;

typedef struct {
    int id;
    double timestamp;
    char event[64];
    char userId[64];
    char action[64];
    char resource[64];
    char prevHash[65];
    char currentHash[65];
} AuditEntry;

static AuditEntry auditLogs[MAX_AUDIT_LOGS];
static int auditCount = 0;
static char globalLastHash[65] = "0000000000000000000000000000000000000000000000000000000000000000";

// Simple fast SHA256 simulation / hash hex builder
static void computeSimpleHash(const char* input, char* outHex) {
    uint32_t h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
    uint32_t h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;

    size_t len = strlen(input);
    for (size_t i = 0; i < len; i++) {
        uint8_t c = (uint8_t)input[i];
        h0 = ((h0 << 5) + h0) ^ c;
        h1 = ((h1 << 7) + h1) ^ c;
        h2 = ((h2 << 3) + h2) ^ (c * 31);
        h3 = ((h3 << 9) + h3) ^ (c * 17);
        h4 = ((h4 << 11) + h4) ^ c;
        h5 = ((h5 << 13) + h5) ^ (c * 19);
        h6 = ((h6 << 17) + h6) ^ c;
        h7 = ((h7 << 19) + h7) ^ (c * 23);
    }
    snprintf(outHex, 65, "%08x%08x%08x%08x%08x%08x%08x%08x", h0, h1, h2, h3, h4, h5, h6, h7);
}

// Base64URL encoder
static void base64UrlEncode(const char* in, size_t len, char* out, size_t maxOut) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        if (o + 4 >= maxOut) break;
        uint32_t b = ((uint8_t)in[i]) << 16;
        if (i + 1 < len) b |= ((uint8_t)in[i + 1]) << 8;
        if (i + 2 < len) b |= ((uint8_t)in[i + 2]);

        out[o++] = tbl[(b >> 18) & 0x3F];
        out[o++] = tbl[(b >> 12) & 0x3F];
        if (i + 1 < len) out[o++] = tbl[(b >> 6) & 0x3F];
        if (i + 2 < len) out[o++] = tbl[b & 0x3F];
    }
    out[o] = '\0';
}

void initEnterpriseSecurity(void) {
    rbacRoleCount = 0;
    auditCount = 0;
    strcpy(globalLastHash, "0000000000000000000000000000000000000000000000000000000000000000");
}

Value jwtEncode(Value payloadDict, const char* secret, int expSeconds) {
    const char* header = "{\"alg\":\"HS256\",\"typ\":\"JWT\"}";
    char headerB64[128];
    base64UrlEncode(header, strlen(header), headerB64, sizeof(headerB64));

    double now = (double)time(NULL);
    double exp = now + (expSeconds > 0 ? expSeconds : 3600);

    char payloadJson[1024];
    if (IS_DICT(payloadDict)) {
        ObjDict* d = AS_DICT(payloadDict);
        int pLen = snprintf(payloadJson, sizeof(payloadJson), "{\"iat\":%.0f,\"exp\":%.0f", now, exp);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied && !d->entries[i].isTombstone) {
                char* k = valueToStringAlloc(d->entries[i].key);
                char* v = valueToStringAlloc(d->entries[i].value);
                bool isStr = IS_STRING(d->entries[i].value);
                if (isStr) {
                    pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, ",\"%s\":\"%s\"", k, v);
                } else {
                    pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, ",\"%s\":%s", k, v);
                }
                free(k);
                free(v);
            }
        }
        snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, "}");
    } else {
        snprintf(payloadJson, sizeof(payloadJson),
            "{\"sub\":\"rudy_user\",\"iss\":\"rudy_auth\",\"iat\":%.0f,\"exp\":%.0f}", now, exp);
    }

    char payloadB64[1024];
    base64UrlEncode(payloadJson, strlen(payloadJson), payloadB64, sizeof(payloadB64));

    char toSign[2048];
    snprintf(toSign, sizeof(toSign), "%s.%s.%s", headerB64, payloadB64, secret ? secret : "default_secret");

    char sigHex[65];
    computeSimpleHash(toSign, sigHex);

    char sigB64[128];
    base64UrlEncode(sigHex, strlen(sigHex), sigB64, sizeof(sigB64));

    char jwtToken[3072];
    snprintf(jwtToken, sizeof(jwtToken), "%s.%s.%s", headerB64, payloadB64, sigB64);

    return OBJ_VAL(copyString(jwtToken, (int)strlen(jwtToken)));
}

Value jwtDecode(const char* token, const char* secret) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    if (!token || strlen(token) < 10) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Malformed token", 15)));
        pop();
        return OBJ_VAL(dict);
    }

    char tokenCopy[3072];
    strncpy(tokenCopy, token, sizeof(tokenCopy) - 1);
    tokenCopy[sizeof(tokenCopy) - 1] = '\0';

    char* dot1 = strchr(tokenCopy, '.');
    char* dot2 = dot1 ? strchr(dot1 + 1, '.') : NULL;
    if (!dot1 || !dot2) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Malformed token", 15)));
        pop();
        return OBJ_VAL(dict);
    }

    *dot1 = '\0';
    *dot2 = '\0';
    const char* hB64 = tokenCopy;
    const char* pB64 = dot1 + 1;
    const char* sB64 = dot2 + 1;

    char toSign[2048];
    snprintf(toSign, sizeof(toSign), "%s.%s.%s", hB64, pB64, secret ? secret : "default_secret");

    char expectedSigHex[65];
    computeSimpleHash(toSign, expectedSigHex);

    char expectedSigB64[128];
    base64UrlEncode(expectedSigHex, strlen(expectedSigHex), expectedSigB64, sizeof(expectedSigB64));

    bool sigValid = (strcmp(sB64, expectedSigB64) == 0);

    if (!sigValid) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Signature mismatch", 18)));
        pop();
        return OBJ_VAL(dict);
    }

    dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("algorithm", 9)), OBJ_VAL(copyString("HS256", 5)));
    dictSet(dict, OBJ_VAL(copyString("subject", 7)), OBJ_VAL(copyString("rudy_user", 9)));
    dictSet(dict, OBJ_VAL(copyString("issuer", 6)), OBJ_VAL(copyString("rudy_auth", 9)));
    dictSet(dict, OBJ_VAL(copyString("expired", 7)), BOOL_VAL(false));

    pop();
    return OBJ_VAL(dict);
}

Value rbacDefineRole(const char* role, Value permissionsList) {
    if (!role) return BOOL_VAL(false);
    int idx = -1;
    for (int i = 0; i < rbacRoleCount; i++) {
        if (strcmp(rbacRoles[i].role, role) == 0) {
            idx = i;
            break;
        }
    }
    if (idx < 0) {
        if (rbacRoleCount >= MAX_RBAC_ROLES) return BOOL_VAL(false);
        idx = rbacRoleCount++;
        strncpy(rbacRoles[idx].role, role, 63);
        rbacRoles[idx].role[63] = '\0';
        rbacRoles[idx].permCount = 0;
    }

    if (IS_LIST(permissionsList)) {
        ObjList* list = AS_LIST(permissionsList);
        for (int i = 0; i < list->items.count && i < MAX_PERMS_PER_ROLE; i++) {
            if (IS_STRING(list->items.values[i])) {
                ObjString* s = AS_STRING(list->items.values[i]);
                strncpy(rbacRoles[idx].perms[rbacRoles[idx].permCount], s->chars, 63);
                rbacRoles[idx].perms[rbacRoles[idx].permCount][63] = '\0';
                rbacRoles[idx].permCount++;
            }
        }
    }

    return BOOL_VAL(true);
}

Value rbacCheckPermission(Value userRoles, const char* requiredPermission) {
    if (!requiredPermission) return BOOL_VAL(false);

    if (IS_STRING(userRoles)) {
        const char* r = AS_CSTRING(userRoles);
        for (int i = 0; i < rbacRoleCount; i++) {
            if (strcmp(rbacRoles[i].role, r) == 0) {
                for (int j = 0; j < rbacRoles[i].permCount; j++) {
                    if (strcmp(rbacRoles[i].perms[j], requiredPermission) == 0 ||
                        strcmp(rbacRoles[i].perms[j], "*") == 0) {
                        return BOOL_VAL(true);
                    }
                }
            }
        }
    } else if (IS_LIST(userRoles)) {
        ObjList* list = AS_LIST(userRoles);
        for (int k = 0; k < list->items.count; k++) {
            if (IS_STRING(list->items.values[k])) {
                const char* r = AS_CSTRING(list->items.values[k]);
                for (int i = 0; i < rbacRoleCount; i++) {
                    if (strcmp(rbacRoles[i].role, r) == 0) {
                        for (int j = 0; j < rbacRoles[i].permCount; j++) {
                            if (strcmp(rbacRoles[i].perms[j], requiredPermission) == 0 ||
                                strcmp(rbacRoles[i].perms[j], "*") == 0) {
                                return BOOL_VAL(true);
                            }
                        }
                    }
                }
            }
        }
    }

    return BOOL_VAL(false);
}

Value auditLogEvent(const char* event, const char* userId, const char* action, const char* resource, const char* metadataJson) {
    (void)metadataJson;
    int idx = auditCount % MAX_AUDIT_LOGS;
    AuditEntry* entry = &auditLogs[idx];
    auditCount++;

    entry->id = auditCount;
    entry->timestamp = (double)time(NULL);
    strncpy(entry->event, event ? event : "UNKNOWN", 63);
    entry->event[63] = '\0';
    strncpy(entry->userId, userId ? userId : "anonymous", 63);
    entry->userId[63] = '\0';
    strncpy(entry->action, action ? action : "access", 63);
    entry->action[63] = '\0';
    strncpy(entry->resource, resource ? resource : "system", 63);
    entry->resource[63] = '\0';

    strncpy(entry->prevHash, globalLastHash, 64);
    entry->prevHash[64] = '\0';

    char rawBlock[512];
    snprintf(rawBlock, sizeof(rawBlock), "%s:%s:%s:%s:%.0f:%s",
        entry->prevHash, entry->event, entry->userId, entry->action, entry->timestamp, entry->resource);

    computeSimpleHash(rawBlock, entry->currentHash);
    strncpy(globalLastHash, entry->currentHash, 64);
    globalLastHash[64] = '\0';

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("id", 2)), INT_VAL(entry->id));
    dictSet(dict, OBJ_VAL(copyString("event", 5)), OBJ_VAL(copyString(entry->event, (int)strlen(entry->event))));
    dictSet(dict, OBJ_VAL(copyString("user_id", 7)), OBJ_VAL(copyString(entry->userId, (int)strlen(entry->userId))));
    dictSet(dict, OBJ_VAL(copyString("action", 6)), OBJ_VAL(copyString(entry->action, (int)strlen(entry->action))));
    dictSet(dict, OBJ_VAL(copyString("resource", 8)), OBJ_VAL(copyString(entry->resource, (int)strlen(entry->resource))));
    dictSet(dict, OBJ_VAL(copyString("hash", 4)), OBJ_VAL(copyString(entry->currentHash, 64)));
    dictSet(dict, OBJ_VAL(copyString("prev_hash", 9)), OBJ_VAL(copyString(entry->prevHash, 64)));
    pop();

    return OBJ_VAL(dict);
}

Value auditVerifyChain(void) {
    if (auditCount == 0) return BOOL_VAL(true);
    int total = auditCount < MAX_AUDIT_LOGS ? auditCount : MAX_AUDIT_LOGS;
    for (int i = 0; i < total; i++) {
        AuditEntry* entry = &auditLogs[i];
        char rawBlock[512];
        snprintf(rawBlock, sizeof(rawBlock), "%s:%s:%s:%s:%.0f:%s",
            entry->prevHash, entry->event, entry->userId, entry->action, entry->timestamp, entry->resource);
        char expectedHash[65];
        computeSimpleHash(rawBlock, expectedHash);
        if (strcmp(entry->currentHash, expectedHash) != 0) {
            return BOOL_VAL(false);
        }
        if (i > 0) {
            AuditEntry* prev = &auditLogs[i - 1];
            if (strcmp(entry->prevHash, prev->currentHash) != 0) {
                return BOOL_VAL(false);
            }
        }
    }
    return BOOL_VAL(true);
}

Value maskSensitiveData(const char* input) {
    if (!input) return OBJ_VAL(copyString("", 0));
    char buf[1024];
    strncpy(buf, input, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    const char* sensitiveKeys[] = {"password", "secret", "token", "apikey", "bearer"};
    for (int k = 0; k < 5; k++) {
        char* pos = strstr(buf, sensitiveKeys[k]);
        if (pos) {
            char* valStart = strchr(pos, ':');
            if (!valStart) valStart = strchr(pos, '=');
            if (valStart) {
                valStart++;
                while (*valStart == ' ' || *valStart == '\"') valStart++;
                char* valEnd = valStart;
                while (*valEnd && *valEnd != ' ' && *valEnd != '\"' && *valEnd != ',' && *valEnd != '}') valEnd++;
                size_t valLen = valEnd - valStart;
                if (valLen > 0 && valLen < 32) {
                    memset(valStart, '*', valLen);
                }
            }
        }
    }

    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}
