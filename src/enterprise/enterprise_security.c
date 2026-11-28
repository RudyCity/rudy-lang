#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ctype.h>
#include "rudy/enterprise/enterprise_security.h"
#include "rudy/stdlib/builtin_internal.h"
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

void initEnterpriseSecurity(void) {
    rbacRoleCount = 0;
    auditCount = 0;
    strcpy(globalLastHash, "0000000000000000000000000000000000000000000000000000000000000000");
}

Value jwtEncode(Value payloadDict, const char* secret, int expSeconds) {
    if (!secret || secret[0] == '\0') {
        runtimeError("ValueError: JWT secret key cannot be empty.");
        return NONE_VAL;
    }
    const char* sec = secret;
    const char* headerJson = "{\"alg\":\"HS256\",\"typ\":\"JWT\"}";
    char headerB64[128];
    base64url_encode((const uint8_t*)headerJson, strlen(headerJson), headerB64, sizeof(headerB64));

    double now = (double)time(NULL);
    double exp = expSeconds != 0 ? (now + expSeconds) : (now + 3600);

    char payloadJson[2048];
    if (IS_DICT(payloadDict)) {
        ObjDict* d = AS_DICT(payloadDict);
        int pLen = snprintf(payloadJson, sizeof(payloadJson), "{\"iat\":%.0f,\"exp\":%.0f", now, exp);
        for (int i = 0; i < d->capacity; i++) {
            if (d->entries[i].isOccupied && !d->entries[i].isTombstone) {
                char* k = valueToStringAlloc(d->entries[i].key);
                char* v = valueToStringAlloc(d->entries[i].value);
                bool isStr = IS_STRING(d->entries[i].value);
                if (pLen + 64 < (int)sizeof(payloadJson)) {
                    if (isStr) {
                        pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, ",\"%s\":\"%s\"", k, v);
                    } else {
                        pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, ",\"%s\":%s", k, v);
                    }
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

    char payloadB64[2048];
    base64url_encode((const uint8_t*)payloadJson, strlen(payloadJson), payloadB64, sizeof(payloadB64));

    char toSign[4096];
    snprintf(toSign, sizeof(toSign), "%s.%s", headerB64, payloadB64);

    uint8_t sigRaw[32];
    compute_hmac_sha256_raw((const uint8_t*)sec, strlen(sec), (const uint8_t*)toSign, strlen(toSign), sigRaw);

    char sigB64[128];
    base64url_encode(sigRaw, 32, sigB64, sizeof(sigB64));

    char jwtToken[4096];
    snprintf(jwtToken, sizeof(jwtToken), "%s.%s.%s", headerB64, payloadB64, sigB64);

    return OBJ_VAL(copyString(jwtToken, (int)strlen(jwtToken)));
}

Value jwtDecode(const char* token, const char* secret) {
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    if (!token || strlen(token) < 10) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
        dictSetByCString(dict, "error", OBJ_VAL(copyString("Malformed token", 15)));
        pop();
        return OBJ_VAL(dict);
    }

    if (!secret || secret[0] == '\0') {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
        dictSetByCString(dict, "error", OBJ_VAL(copyString("Secret key cannot be empty", 26)));
        pop();
        return OBJ_VAL(dict);
    }

    const char* sec = secret;
    char tokenCopy[4096];
    strncpy(tokenCopy, token, sizeof(tokenCopy) - 1);
    tokenCopy[sizeof(tokenCopy) - 1] = '\0';

    char* dot1 = strchr(tokenCopy, '.');
    char* dot2 = dot1 ? strchr(dot1 + 1, '.') : NULL;
    if (!dot1 || !dot2) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
        dictSetByCString(dict, "error", OBJ_VAL(copyString("Malformed token", 15)));
        pop();
        return OBJ_VAL(dict);
    }

    *dot1 = '\0';
    *dot2 = '\0';
    const char* hB64 = tokenCopy;
    const char* pB64 = dot1 + 1;
    const char* sB64 = dot2 + 1;

    char toSign[4096];
    snprintf(toSign, sizeof(toSign), "%s.%s", hB64, pB64);

    uint8_t expectedSigRaw[32];
    compute_hmac_sha256_raw((const uint8_t*)sec, strlen(sec), (const uint8_t*)toSign, strlen(toSign), expectedSigRaw);

    char expectedSigB64[128];
    base64url_encode(expectedSigRaw, 32, expectedSigB64, sizeof(expectedSigB64));

    // Constant-time comparison against timing attacks
    bool sigValid = timing_safe_compare(sB64, strlen(sB64), expectedSigB64, strlen(expectedSigB64));

    if (!sigValid) {
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
        dictSetByCString(dict, "error", OBJ_VAL(copyString("Signature mismatch", 18)));
        pop();
        return OBJ_VAL(dict);
    }

    // Decode and parse payload JSON dynamically
    uint8_t payloadBytes[2048];
    size_t payloadLen = 0;
    base64url_decode(pB64, strlen(pB64), payloadBytes, sizeof(payloadBytes) - 1, &payloadLen);
    payloadBytes[payloadLen] = '\0';

    const char* p = (const char*)payloadBytes;
    while (*p) {
        while (*p && *p != '\"') p++;
        if (!*p) break;
        p++;
        const char* kStart = p;
        while (*p && *p != '\"') p++;
        if (!*p) break;
        size_t kLen = p - kStart;
        char keyBuf[128];
        if (kLen >= sizeof(keyBuf)) kLen = sizeof(keyBuf) - 1;
        memcpy(keyBuf, kStart, kLen);
        keyBuf[kLen] = '\0';
        p++;

        while (*p && *p != ':') p++;
        if (!*p) break;
        p++;
        while (*p == ' ' || *p == '\t') p++;

        if (*p == '\"') {
            p++;
            const char* vStart = p;
            while (*p && *p != '\"') p++;
            size_t vLen = p - vStart;
            char valBuf[512];
            if (vLen >= sizeof(valBuf)) vLen = sizeof(valBuf) - 1;
            memcpy(valBuf, vStart, vLen);
            valBuf[vLen] = '\0';
            if (*p == '\"') p++;
            {   /* KI-27 (T31): key-first rooting, both-fresh */
                ObjString* k = copyString(keyBuf, (int)kLen);
                push(OBJ_VAL(k));
                Value v = OBJ_VAL(copyString(valBuf, (int)vLen));
                push(v);
                dictSet(dict, OBJ_VAL(k), v);
                pop();
                pop();
            }
        } else if (isdigit((unsigned char)*p) || *p == '-') {
            char numBuf[64];
            int nLen = 0;
            while (*p && (*p == '-' || isdigit((unsigned char)*p) || *p == '.') && nLen < 63) {
                numBuf[nLen++] = *p++;
            }
            numBuf[nLen] = '\0';
            if (strchr(numBuf, '.')) {
                dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), NUMBER_VAL(atof(numBuf)));
            } else {
                dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), INT_VAL(atoll(numBuf)));
            }
        } else if (strncmp(p, "true", 4) == 0) {
            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), BOOL_VAL(true));
            p += 4;
        } else if (strncmp(p, "false", 5) == 0) {
            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), BOOL_VAL(false));
            p += 5;
        } else {
            p++;
        }
    }

    // Standard metadata fallbacks
    Value dummy;
    if (!dictGetByCString(dict, "algorithm", &dummy)) {
        dictSetByCString(dict, "algorithm", OBJ_VAL(copyString("HS256", 5)));
    }
    if (!dictGetByCString(dict, "subject", &dummy)) {
        Value subVal;
        if (dictGetByCString(dict, "sub", &subVal)) {
            dictSet(dict, OBJ_VAL(copyString("subject", 7)), subVal);
        } else {
            dictSetByCString(dict, "subject", OBJ_VAL(copyString("rudy_user", 9)));
        }
    }
    if (!dictGetByCString(dict, "issuer", &dummy)) {
        Value issVal;
        if (dictGetByCString(dict, "iss", &issVal)) {
            dictSet(dict, OBJ_VAL(copyString("issuer", 6)), issVal);
        } else {
            dictSetByCString(dict, "issuer", OBJ_VAL(copyString("rudy_auth", 9)));
        }
    }

    // Expiration check against system timestamp
    double now = (double)time(NULL);
    Value expVal;
    if (dictGetByCString(dict, "exp", &expVal) && IS_NUMBER(expVal)) {
        double exp = AS_NUMBER(expVal);
        if (now > exp) {
            dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
            dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
            dictSet(dict, OBJ_VAL(copyString("expired", 7)), BOOL_VAL(true));
            dictSetByCString(dict, "error", OBJ_VAL(copyString("Token expired", 13)));
            pop();
            return OBJ_VAL(dict);
        }
    }

    dictSet(dict, OBJ_VAL(copyString("expired", 7)), BOOL_VAL(false));
    dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(true));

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
        /* P2 (audit triage 9.1): redefining an existing role must replace its
         * permission list. The old code kept the previous permCount, so the
         * second definition wrote past perms[MAX_PERMS_PER_ROLE] (stack/heap
         * overwrite inside the static role table). */
        rbacRoles[idx].permCount = 0;
        ObjList* list = AS_LIST(permissionsList);
        for (int i = 0; i < list->items.count && rbacRoles[idx].permCount < MAX_PERMS_PER_ROLE; i++) {
            if (IS_STRING(list->items.values[i])) {
                ObjString* s = AS_STRING(list->items.values[i]);
                strncpy(rbacRoles[idx].perms[rbacRoles[idx].permCount], objStringChars(s), 63);
                rbacRoles[idx].perms[rbacRoles[idx].permCount][63] = '\0';
                rbacRoles[idx].permCount++;
            }
        }
        if (list->items.count > MAX_PERMS_PER_ROLE) {
            /* Silent truncation would leave a role quietly missing permissions. */
            fprintf(stderr, "[RBAC] Warning: role '%s' declares %d permissions; only the first %d are kept.\n",
                    rbacRoles[idx].role, list->items.count, MAX_PERMS_PER_ROLE);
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

    compute_sha256((const uint8_t*)rawBlock, strlen(rawBlock), entry->currentHash);
    strncpy(globalLastHash, entry->currentHash, 64);
    globalLastHash[64] = '\0';

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("id", 2)), INT_VAL(entry->id));
    dictSetByCString(dict, "event", OBJ_VAL(copyString(entry->event, (int)strlen(entry->event))));
    dictSetByCString(dict, "user_id", OBJ_VAL(copyString(entry->userId, (int)strlen(entry->userId))));
    dictSetByCString(dict, "action", OBJ_VAL(copyString(entry->action, (int)strlen(entry->action))));
    dictSetByCString(dict, "resource", OBJ_VAL(copyString(entry->resource, (int)strlen(entry->resource))));
    dictSetByCString(dict, "hash", OBJ_VAL(copyString(entry->currentHash, 64)));
    dictSetByCString(dict, "prev_hash", OBJ_VAL(copyString(entry->prevHash, 64)));
    pop();

    return OBJ_VAL(dict);
}

Value auditVerifyChain(void) {
    if (auditCount == 0) return BOOL_VAL(true);

    if (auditCount <= MAX_AUDIT_LOGS) {
        for (int i = 0; i < auditCount; i++) {
            AuditEntry* entry = &auditLogs[i];
            char rawBlock[512];
            snprintf(rawBlock, sizeof(rawBlock), "%s:%s:%s:%s:%.0f:%s",
                entry->prevHash, entry->event, entry->userId, entry->action, entry->timestamp, entry->resource);
            char expectedHash[65];
            compute_sha256((const uint8_t*)rawBlock, strlen(rawBlock), expectedHash);
            if (!timing_safe_compare(entry->currentHash, 64, expectedHash, 64)) {
                return BOOL_VAL(false);
            }
            if (i > 0) {
                AuditEntry* prev = &auditLogs[i - 1];
                if (!timing_safe_compare(entry->prevHash, 64, prev->currentHash, 64)) {
                    return BOOL_VAL(false);
                }
            }
        }
    } else {
        // Chronological traversal for circular ring buffer
        int startIdx = auditCount % MAX_AUDIT_LOGS;
        for (int step = 0; step < MAX_AUDIT_LOGS; step++) {
            int curr = (startIdx + step) % MAX_AUDIT_LOGS;
            AuditEntry* entry = &auditLogs[curr];
            char rawBlock[512];
            snprintf(rawBlock, sizeof(rawBlock), "%s:%s:%s:%s:%.0f:%s",
                entry->prevHash, entry->event, entry->userId, entry->action, entry->timestamp, entry->resource);
            char expectedHash[65];
            compute_sha256((const uint8_t*)rawBlock, strlen(rawBlock), expectedHash);
            if (!timing_safe_compare(entry->currentHash, 64, expectedHash, 64)) {
                return BOOL_VAL(false);
            }
            if (step > 0) {
                int prev = (startIdx + step - 1) % MAX_AUDIT_LOGS;
                if (!timing_safe_compare(entry->prevHash, 64, auditLogs[prev].currentHash, 64)) {
                    return BOOL_VAL(false);
                }
            }
        }
    }
    return BOOL_VAL(true);
}

static const char* find_case_insensitive(const char* haystack, const char* needle) {
    if (!haystack || !needle || !*needle) return NULL;
    size_t needleLen = strlen(needle);
    for (const char* h = haystack; *h; h++) {
        size_t i = 0;
        while (i < needleLen && h[i] && tolower((unsigned char)h[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == needleLen) return h;
    }
    return NULL;
}

Value maskSensitiveData(const char* input) {
    if (!input) return OBJ_VAL(copyString("", 0));
    size_t inLen = strlen(input);
    char* buf = (char*)malloc(inLen + 1);
    if (!buf) return OBJ_VAL(copyString("", 0));
    memcpy(buf, input, inLen + 1);

    const char* sensitiveKeys[] = {"api-key", "passwd", "password", "secret", "token", "apikey", "api_key", "bearer", "authorization"};
    int numKeys = sizeof(sensitiveKeys) / sizeof(sensitiveKeys[0]);

    for (int k = 0; k < numKeys; k++) {
        char* searchStart = buf;
        while (searchStart && *searchStart) {
            char* pos = (char*)find_case_insensitive(searchStart, sensitiveKeys[k]);
            if (!pos) break;

            char* valStart = strchr(pos, ':');
            char* eqPos = strchr(pos, '=');
            if (eqPos && (!valStart || eqPos < valStart)) {
                valStart = eqPos;
            }
            if (valStart) {
                valStart++;
                while (*valStart == ' ' || *valStart == '\"' || *valStart == '\'') valStart++;
                char* valEnd = valStart;
                while (*valEnd && *valEnd != ' ' && *valEnd != '\"' && *valEnd != '\'' && 
                       *valEnd != ',' && *valEnd != '}' && *valEnd != '\r' && *valEnd != '\n' && *valEnd != '&') {
                    valEnd++;
                }
                size_t valLen = (size_t)(valEnd - valStart);
                if (valLen > 0) {
                    /* Triage 9.2: "Authorization: Bearer <credential>" used to
                     * mask only the scheme, leaving the credential in the log.
                     * Mask the scheme, then swallow the credential after it. */
                    static const char* authSchemes[] = {"bearer", "basic", "digest", "token", "negotiate"};
                    bool isAuthScheme = false;
                    for (size_t s = 0; s < sizeof(authSchemes) / sizeof(authSchemes[0]); s++) {
                        size_t sl = strlen(authSchemes[s]);
                        if (valLen == sl) {
                            size_t m = 0;
                            while (m < sl && tolower((unsigned char)valStart[m]) == authSchemes[s][m]) m++;
                            if (m == sl) { isAuthScheme = true; break; }
                        }
                    }
                    memset(valStart, '*', valLen);
                    if (isAuthScheme) {
                        char* cred = valEnd;
                        while (*cred == ' ' || *cred == '\t') cred++;
                        char* credEnd = cred;
                        while (*credEnd && *credEnd != ' ' && *credEnd != '\t' &&
                               *credEnd != '\"' && *credEnd != '\'' && *credEnd != ',' &&
                               *credEnd != '}' && *credEnd != ']' && *credEnd != '\r' &&
                               *credEnd != '\n' && *credEnd != '&') {
                            credEnd++;
                        }
                        if (credEnd > cred) memset(cred, '*', (size_t)(credEnd - cred));
                        if (credEnd > valEnd) valEnd = credEnd;
                    }
                }
                searchStart = valEnd;
            } else {
                searchStart = pos + strlen(sensitiveKeys[k]);
            }
        }
    }

    Value result = OBJ_VAL(copyString(buf, (int)strlen(buf)));
    free(buf);
    return result;
}
