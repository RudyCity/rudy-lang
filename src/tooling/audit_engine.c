#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
// =============================================================================
// audit_engine.c — Deep Semantic Codebase Auditor & Self-Healing CLI
// =============================================================================
// Scans an entire codebase recursively, triangulates backend routes against
// frontend component actions/fetch calls, and detects:
// 1. DISCONNECTED_404 (Missing backend route handlers)
// 2. METHOD_MISMATCH_405 (Verb disparity, e.g. GET vs POST)
// 3. PAYLOAD_MISMATCH_422 (Frontend missing expected JSON body fields)
// 4. SECURITY_GAP_401_403 (Sensitive route lacking @guard or @jwt decorators)
// 5. PERF_N_PLUS_ONE (Database query inside loop in route handler)
// Supports --fix, --apply-fix, --html, and --export-ai.
// =============================================================================

#include "rudy/tooling/audit_engine.h"
#include "rudy/tooling/audit_html_report.h"
#include "rudy/tooling/audit_auto_heal.h"
#include "rudy/core/memory.h"
#include "rudy/core/object.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static void extractPathString(const char* start, char* out, size_t maxLen) {
    size_t idx = 0;
    while (*start && (*start == ' ' || *start == '"' || *start == '\'')) start++;
    while (*start && *start != '"' && *start != '\'' && *start != ')' && *start != ',' && idx + 1 < maxLen) {
        out[idx++] = *start++;
    }
    out[idx] = '\0';
}

static void extractFieldName(const char* start, char* out, size_t maxLen) {
    size_t idx = 0;
    while (*start && !isalnum((unsigned char)*start) && *start != '_') start++;
    while (*start && (isalnum((unsigned char)*start) || *start == '_') && idx + 1 < maxLen) {
        out[idx++] = *start++;
    }
    out[idx] = '\0';
}

bool routePathMatches(const char* actPath, const char* routePath) {
    if (!actPath || !routePath) return false;
    if (strcmp(actPath, routePath) == 0) return true;

    // Strip trailing query parameters from action path if present
    char cleanAct[256];
    strncpy(cleanAct, actPath, sizeof(cleanAct) - 1);
    cleanAct[sizeof(cleanAct) - 1] = '\0';
    char* q = strchr(cleanAct, '?');
    if (q) *q = '\0';

    if (strcmp(cleanAct, routePath) == 0) return true;

    const char* p1 = cleanAct;
    const char* p2 = routePath;

    while (*p1 || *p2) {
        while (*p1 == '/') p1++;
        while (*p2 == '/') p2++;

        if (!*p1 && !*p2) return true;
        if (!*p1 || !*p2) return false;

        const char* seg1_start = p1;
        while (*p1 && *p1 != '/') p1++;
        size_t len1 = (size_t)(p1 - seg1_start);

        const char* seg2_start = p2;
        while (*p2 && *p2 != '/') p2++;
        size_t len2 = (size_t)(p2 - seg2_start);

        bool isParam1 = (len1 > 0 && (seg1_start[0] == ':' ||
                         (seg1_start[0] == '{' && seg1_start[len1 - 1] == '}') ||
                         (seg1_start[0] == '<' && seg1_start[len1 - 1] == '>')));
        bool isParam2 = (len2 > 0 && (seg2_start[0] == ':' ||
                         (seg2_start[0] == '{' && seg2_start[len2 - 1] == '}') ||
                         (seg2_start[0] == '<' && seg2_start[len2 - 1] == '>')));

        if (isParam1 || isParam2) {
            continue;
        }

        if (len1 != len2 || strncmp(seg1_start, seg2_start, len1) != 0) {
            return false;
        }
    }
    return true;
}

static void detectFrontendMethod(const char* lineBuf, char* outMethod, size_t outSize) {
    if (strstr(lineBuf, "axios.post(") || strstr(lineBuf, "http.post(") || strstr(lineBuf, "api.post(")) {
        strncpy(outMethod, "POST", outSize - 1);
        outMethod[outSize - 1] = '\0';
        return;
    }
    if (strstr(lineBuf, "axios.put(") || strstr(lineBuf, "http.put(") || strstr(lineBuf, "api.put(")) {
        strncpy(outMethod, "PUT", outSize - 1);
        outMethod[outSize - 1] = '\0';
        return;
    }
    if (strstr(lineBuf, "axios.patch(") || strstr(lineBuf, "http.patch(") || strstr(lineBuf, "api.patch(")) {
        strncpy(outMethod, "PATCH", outSize - 1);
        outMethod[outSize - 1] = '\0';
        return;
    }
    if (strstr(lineBuf, "axios.delete(") || strstr(lineBuf, "http.delete(") || strstr(lineBuf, "api.delete(")) {
        strncpy(outMethod, "DELETE", outSize - 1);
        outMethod[outSize - 1] = '\0';
        return;
    }
    if (strstr(lineBuf, "axios.get(") || strstr(lineBuf, "http.get(") || strstr(lineBuf, "api.get(")) {
        strncpy(outMethod, "GET", outSize - 1);
        outMethod[outSize - 1] = '\0';
        return;
    }

    const char* m = lineBuf;
    while ((m = strstr(m, "method")) != NULL) {
        bool boundaryBefore = (m == lineBuf || (!isalnum((unsigned char)*(m - 1)) && *(m - 1) != '_'));
        const char* p = m + 6;
        bool boundaryAfter = (*p == '\0' || !isalnum((unsigned char)*p));
        if (boundaryBefore && boundaryAfter) {
            while (*p == ' ' || *p == ':' || *p == '=') p++;
            if (*p == '"' || *p == '\'') p++;
            if (_strnicmp(p, "POST", 4) == 0) { strncpy(outMethod, "POST", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "PUT", 3) == 0) { strncpy(outMethod, "PUT", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "PATCH", 5) == 0) { strncpy(outMethod, "PATCH", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "DELETE", 6) == 0) { strncpy(outMethod, "DELETE", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "OPTIONS", 7) == 0) { strncpy(outMethod, "OPTIONS", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "HEAD", 4) == 0) { strncpy(outMethod, "HEAD", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
            if (_strnicmp(p, "GET", 3) == 0) { strncpy(outMethod, "GET", outSize - 1); outMethod[outSize - 1] = '\0'; return; }
        }
        m += 6;
    }

    strncpy(outMethod, "GET", outSize - 1);
    outMethod[outSize - 1] = '\0';
}

static void scanFileContent(AuditContext* ctx, const char* filePath, const char* content) {
    const char* line = content;
    int lineNum = 1;

    char compFallback[128] = "Component";
    const char* b = strrchr(filePath, '\\');
    if (!b) b = strrchr(filePath, '/');
    if (b) {
        snprintf(compFallback, sizeof(compFallback), "%s", b + 1);
        char* dot = strrchr(compFallback, '.');
        if (dot) *dot = '\0';
    }

    bool activeGuard = false;
    bool inLoop = false;

    while (*line) {
        const char* nextLine = strchr(line, '\n');
        size_t len = nextLine ? (size_t)(nextLine - line) : strlen(line);
        if (len >= 1024) len = 1023;
        char lineBuf[1024];
        memcpy(lineBuf, line, len);
        lineBuf[len] = '\0';

        // Track guards / middlewares
        if (strstr(lineBuf, "@guard") || strstr(lineBuf, "@jwt") ||
            strstr(lineBuf, "@auth") || strstr(lineBuf, "@role") || strstr(lineBuf, "@protect")) {
            activeGuard = true;
        }

        // Track loop context for N+1 detection
        if (strstr(lineBuf, "for ") || strstr(lineBuf, "while ")) {
            inLoop = true;
        } else if (lineBuf[0] != ' ' && lineBuf[0] != '\t' && strstr(lineBuf, "def ")) {
            inLoop = false;
        }

        // 1. Scan for Backend Routes
        const char* routeMethod = NULL;
        const char* routePathStart = NULL;

        if (strstr(lineBuf, "@server.get(") || strstr(lineBuf, "@app.get(") ||
            strstr(lineBuf, "@router.get(") || strstr(lineBuf, "server.get(") ||
            strstr(lineBuf, "app.get(") || strstr(lineBuf, "router.get(")) {
            routeMethod = "GET";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.post(") || strstr(lineBuf, "@app.post(") ||
                   strstr(lineBuf, "@router.post(") || strstr(lineBuf, "server.post(") ||
                   strstr(lineBuf, "app.post(") || strstr(lineBuf, "router.post(")) {
            routeMethod = "POST";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.put(") || strstr(lineBuf, "@app.put(") ||
                   strstr(lineBuf, "@router.put(") || strstr(lineBuf, "server.put(") ||
                   strstr(lineBuf, "app.put(") || strstr(lineBuf, "router.put(")) {
            routeMethod = "PUT";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.patch(") || strstr(lineBuf, "@app.patch(") ||
                   strstr(lineBuf, "@router.patch(") || strstr(lineBuf, "server.patch(") ||
                   strstr(lineBuf, "app.patch(") || strstr(lineBuf, "router.patch(")) {
            routeMethod = "PATCH";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.delete(") || strstr(lineBuf, "@app.delete(") ||
                   strstr(lineBuf, "@router.delete(") || strstr(lineBuf, "server.delete(") ||
                   strstr(lineBuf, "app.delete(") || strstr(lineBuf, "router.delete(")) {
            routeMethod = "DELETE";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.options(") || strstr(lineBuf, "@app.options(") ||
                   strstr(lineBuf, "@router.options(") || strstr(lineBuf, "server.options(") ||
                   strstr(lineBuf, "app.options(") || strstr(lineBuf, "router.options(")) {
            routeMethod = "OPTIONS";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.head(") || strstr(lineBuf, "@app.head(") ||
                   strstr(lineBuf, "@router.head(") || strstr(lineBuf, "server.head(") ||
                   strstr(lineBuf, "app.head(") || strstr(lineBuf, "router.head(")) {
            routeMethod = "HEAD";
            routePathStart = strchr(lineBuf, '(');
        } else if (strstr(lineBuf, "@server.route(") || strstr(lineBuf, "server.route(") ||
                   strstr(lineBuf, "@app.route(") || strstr(lineBuf, "app.route(") ||
                   strstr(lineBuf, "@router.route(") || strstr(lineBuf, "router.route(")) {
            const char* p = strchr(lineBuf, '(');
            if (p && ctx->routeCount < MAX_AUDIT_ROUTES) {
                AuditRoute* r = &ctx->routes[ctx->routeCount++];
                memset(r, 0, sizeof(*r));
                char temp[64];
                extractPathString(p + 1, temp, sizeof(temp));
                if (_stricmp(temp, "GET") == 0 || _stricmp(temp, "POST") == 0 ||
                    _stricmp(temp, "PUT") == 0 || _stricmp(temp, "DELETE") == 0 ||
                    _stricmp(temp, "PATCH") == 0 || _stricmp(temp, "OPTIONS") == 0 ||
                    _stricmp(temp, "HEAD") == 0) {
                    for (char* cp = temp; *cp; cp++) *cp = (char)toupper((unsigned char)*cp);
                    strcpy(r->method, temp);
                    const char* p2 = strchr(p + 1, ',');
                    extractPathString(p2 ? p2 + 1 : "", r->path, sizeof(r->path));
                } else {
                    strcpy(r->method, "GET");
                    strcpy(r->path, temp);
                }
                snprintf(r->file, sizeof(r->file), "%s", filePath);
                r->line = lineNum;
                r->hasGuard = activeGuard;
                activeGuard = false;
                if (strstr(r->path, "admin") || strstr(r->path, "billing") || strstr(r->path, "delete") ||
                    strstr(r->path, "payout") || strstr(r->path, "refund") || strstr(r->path, "secret")) {
                    r->isSensitive = true;
                }
                if (r->path[0] != '/') ctx->routeCount--;
            }
        }

        if (routeMethod && routePathStart && ctx->routeCount < MAX_AUDIT_ROUTES) {
            AuditRoute* r = &ctx->routes[ctx->routeCount++];
            memset(r, 0, sizeof(*r));
            strcpy(r->method, routeMethod);
            extractPathString(routePathStart + 1, r->path, sizeof(r->path));
            snprintf(r->file, sizeof(r->file), "%s", filePath);
            r->line = lineNum;
            r->hasGuard = activeGuard;
            activeGuard = false;
            if (strstr(r->path, "admin") || strstr(r->path, "billing") || strstr(r->path, "delete") ||
                strstr(r->path, "payout") || strstr(r->path, "refund") || strstr(r->path, "secret")) {
                r->isSensitive = true;
            }
            if (r->path[0] != '/') ctx->routeCount--;
        }

        // Expected backend payload field extraction (e.g. req.json()["field"] or req.body.get("field"))
        if (ctx->routeCount > 0) {
            AuditRoute* lastR = &ctx->routes[ctx->routeCount - 1];
            const char* bPos = strstr(lineBuf, "req.body.get(");
            if (!bPos) bPos = strstr(lineBuf, "req.json().get(");
            if (!bPos) bPos = strstr(lineBuf, "request.json().get(");
            if (!bPos) bPos = strstr(lineBuf, "request.body.get(");
            if (!bPos) bPos = strstr(lineBuf, "req[\"body\"].get(");
            if (!bPos) bPos = strstr(lineBuf, "c.req.json().get(");
            if (!bPos) bPos = strstr(lineBuf, "req.json()[");
            if (!bPos) bPos = strstr(lineBuf, "request.json()[");
            if (bPos && lastR->expectedCount < 8) {
                const char* q = strchr(bPos, '(');
                if (!q) q = strchr(bPos, '[');
                if (q) {
                    extractFieldName(q + 1, lastR->expectedFields[lastR->expectedCount], sizeof(lastR->expectedFields[0]));
                    if (lastR->expectedFields[lastR->expectedCount][0]) lastR->expectedCount++;
                }
            }
            // N+1 query loop detection
            if (inLoop && (strstr(lineBuf, "db.query(") || strstr(lineBuf, "sqlite.query(") ||
                           strstr(lineBuf, "cursor.execute("))) {
                lastR->nPlusOneQuery = true;
            }
        }

        // 2. Scan for Frontend Actions & Requests
        const char* fetchPos = strstr(lineBuf, "fetch(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios.get(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios.post(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios.put(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios.patch(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios.delete(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "axios(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "http.get(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "http.post(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "http.put(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "http.patch(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "http.delete(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "api.get(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "api.post(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "api.put(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "api.patch(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "api.delete(");
        if (!fetchPos) fetchPos = strstr(lineBuf, "<form action=\"");
        if (!fetchPos) fetchPos = strstr(lineBuf, "action=\"/api/");
        if (!fetchPos) fetchPos = strstr(lineBuf, "action: \"/api/");
        if (!fetchPos) fetchPos = strstr(lineBuf, "action='/api/");
        if (!fetchPos) fetchPos = strstr(lineBuf, "endpoint=\"/api/");
        if (!fetchPos) fetchPos = strstr(lineBuf, "endpoint: \"/api/");
        if (!fetchPos) fetchPos = strstr(lineBuf, "onClick=\"/api/");

        if (fetchPos && ctx->actionCount < MAX_AUDIT_ACTIONS) {
            AuditAction* a = &ctx->actions[ctx->actionCount++];
            memset(a, 0, sizeof(*a));
            snprintf(a->component, sizeof(a->component), "%s", compFallback);
            snprintf(a->file, sizeof(a->file), "%s", filePath);
            a->line = lineNum;

            detectFrontendMethod(lineBuf, a->method, sizeof(a->method));

            const char* quote = strchr(fetchPos, '"');
            if (!quote) quote = strchr(fetchPos, '\'');
            if (quote) {
                extractPathString(quote + 1, a->action, sizeof(a->action));
            }
            if (a->action[0] != '/' || strcmp(a->action, "/unknown") == 0) {
                ctx->actionCount--;
            }
        }

        // Frontend body payload fields extraction
        if (ctx->actionCount > 0) {
            AuditAction* lastA = &ctx->actions[ctx->actionCount - 1];
            const char* bPos = strstr(lineBuf, "JSON.stringify({");
            if (!bPos) bPos = strstr(lineBuf, "<input name=\"");
            if (!bPos) bPos = strstr(lineBuf, "<input name='");
            if (bPos && lastA->payloadFieldCount < 8) {
                const char* q = (strstr(bPos, "<input") != NULL) ?
                    (strchr(bPos, '"') ? strchr(bPos, '"') : strchr(bPos, '\'')) :
                    strchr(bPos, '{');
                if (q) {
                    extractFieldName(q + 1, lastA->payloadFields[lastA->payloadFieldCount], sizeof(lastA->payloadFields[0]));
                    if (lastA->payloadFields[lastA->payloadFieldCount][0]) lastA->payloadFieldCount++;
                }
            }
        }

        if (!nextLine) break;
        line = nextLine + 1;
        lineNum++;
    }
}

void auditScanDirectory(AuditContext* ctx, const char* dir) {
#ifdef _WIN32
    char pattern[1024];
    snprintf(pattern, sizeof(pattern), "%s\\*.*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) return;

    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
        if (fd.cFileName[0] == '.') continue;
        if (_stricmp(fd.cFileName, "node_modules") == 0 ||
            _stricmp(fd.cFileName, "build") == 0 ||
            _stricmp(fd.cFileName, "third_party") == 0 ||
            _stricmp(fd.cFileName, ".git") == 0) continue;

        char subPath[1024];
        snprintf(subPath, sizeof(subPath), "%s\\%s", dir, fd.cFileName);

        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            auditScanDirectory(ctx, subPath);
        } else {
            const char* ext = strrchr(fd.cFileName, '.');
            if (ext && (_stricmp(ext, ".rdy") == 0 || _stricmp(ext, ".jsx") == 0 ||
                        _stricmp(ext, ".js") == 0 || _stricmp(ext, ".tsx") == 0)) {
                FILE* f = fopen(subPath, "rb");
                if (f) {
                    fseek(f, 0L, SEEK_END);
                    long sz = ftell(f);
                    rewind(f);
                    if (sz > 0 && sz < 1000000) {
                        char* buf = (char*)malloc((size_t)sz + 1);
                        if (buf) {
                            size_t rd = fread(buf, 1, (size_t)sz, f);
                            buf[rd] = '\0';
                            scanFileContent(ctx, subPath, buf);
                            free(buf);
                            ctx->filesScanned++;
                        }
                    }
                    fclose(f);
                }
            }
        }
    } while (FindNextFileA(hFind, &fd));
    FindClose(hFind);
#else
    DIR* dp = opendir(dir);
    if (!dp) return;
    struct dirent* ep;
    while ((ep = readdir(dp)) != NULL) {
        if (strcmp(ep->d_name, ".") == 0 || strcmp(ep->d_name, "..") == 0) continue;
        if (ep->d_name[0] == '.') continue;
        if (strcmp(ep->d_name, "node_modules") == 0 || strcmp(ep->d_name, "build") == 0 ||
            strcmp(ep->d_name, "third_party") == 0 || strcmp(ep->d_name, ".git") == 0) continue;

        char subPath[1024];
        snprintf(subPath, sizeof(subPath), "%s/%s", dir, ep->d_name);

        struct stat st;
        if (stat(subPath, &st) == 0) {
            if (S_ISDIR(st.st_mode)) {
                auditScanDirectory(ctx, subPath);
            } else {
                const char* ext = strrchr(ep->d_name, '.');
                if (ext && (strcmp(ext, ".rdy") == 0 || strcmp(ext, ".jsx") == 0 ||
                            strcmp(ext, ".js") == 0 || strcmp(ext, ".tsx") == 0)) {
                    FILE* f = fopen(subPath, "rb");
                    if (f) {
                        fseek(f, 0L, SEEK_END);
                        long sz = ftell(f);
                        rewind(f);
                        if (sz > 0 && sz < 1000000) {
                            char* buf = (char*)malloc((size_t)sz + 1);
                            if (buf) {
                                size_t rd = fread(buf, 1, (size_t)sz, f);
                                buf[rd] = '\0';
                                scanFileContent(ctx, subPath, buf);
                                free(buf);
                                ctx->filesScanned++;
                            }
                        }
                        fclose(f);
                    }
                }
            }
        }
    }
    closedir(dp);
#endif
}

void auditTriangulateIntegrity(AuditContext* ctx) {
    ctx->missingCount = 0;
    ctx->methodMismatchCount = 0;
    ctx->payloadMismatchCount = 0;
    ctx->securityGapCount = 0;
    ctx->nPlusOneCount = 0;
    ctx->ghostCount = 0;

    for (int a = 0; a < ctx->actionCount; a++) {
        AuditAction* act = &ctx->actions[a];
        bool pathExists = false;
        char existingMethod[16] = "";
        AuditRoute* matchedRoute = NULL;

        for (int r = 0; r < ctx->routeCount; r++) {
            AuditRoute* route = &ctx->routes[r];
            if (routePathMatches(act->action, route->path)) {
                pathExists = true;
                strcpy(existingMethod, route->method);
                if (_stricmp(act->method, route->method) == 0 || _stricmp(act->method, "OPTIONS") == 0) {
                    act->matched = true;
                    route->called = true;
                    matchedRoute = route;
                    break;
                }
            }
        }
        if (!act->matched) {
            if (pathExists) {
                act->methodMismatch = true;
                strcpy(act->expectedMethod, existingMethod);
                ctx->methodMismatchCount++;
            } else {
                ctx->missingCount++;
            }
        } else if (matchedRoute && matchedRoute->expectedCount > 0 && act->payloadFieldCount > 0) {
            for (int k = 0; k < matchedRoute->expectedCount; k++) {
                bool foundField = false;
                for (int m = 0; m < act->payloadFieldCount; m++) {
                    if (strcmp(matchedRoute->expectedFields[k], act->payloadFields[m]) == 0) {
                        foundField = true;
                        break;
                    }
                }
                if (!foundField) {
                    act->payloadMismatch = true;
                    snprintf(act->missingField, sizeof(act->missingField), "%s", matchedRoute->expectedFields[k]);
                    ctx->payloadMismatchCount++;
                    break;
                }
            }
        }
    }

    for (int r = 0; r < ctx->routeCount; r++) {
        AuditRoute* route = &ctx->routes[r];
        if (!route->called) {
            ctx->ghostCount++;
        }
        if (route->isSensitive && !route->hasGuard) {
            ctx->securityGapCount++;
        }
        if (route->nPlusOneQuery) {
            ctx->nPlusOneCount++;
        }
    }
}

Value auditRunAnalysis(const char* projectRoot) {
    AuditContext* ctx = (AuditContext*)calloc(1, sizeof(AuditContext));
    if (!ctx) return NONE_VAL;

    auditScanDirectory(ctx, projectRoot ? projectRoot : ".");
    auditTriangulateIntegrity(ctx);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));

    bool passed = (ctx->missingCount == 0 && ctx->methodMismatchCount == 0 && ctx->payloadMismatchCount == 0);
    dictSet(res, OBJ_VAL(copyString("passed", 6)), BOOL_VAL(passed));
    dictSet(res, OBJ_VAL(copyString("files_scanned", 13)), INT_VAL(ctx->filesScanned));
    dictSet(res, OBJ_VAL(copyString("total_routes", 12)), INT_VAL(ctx->routeCount));
    dictSet(res, OBJ_VAL(copyString("total_actions", 13)), INT_VAL(ctx->actionCount));
    dictSet(res, OBJ_VAL(copyString("missing_count", 13)), INT_VAL(ctx->missingCount));
    dictSet(res, OBJ_VAL(copyString("method_mismatch_count", 21)), INT_VAL(ctx->methodMismatchCount));
    dictSet(res, OBJ_VAL(copyString("payload_mismatch_count", 22)), INT_VAL(ctx->payloadMismatchCount));
    dictSet(res, OBJ_VAL(copyString("security_gap_count", 18)), INT_VAL(ctx->securityGapCount));
    dictSet(res, OBJ_VAL(copyString("n_plus_one_count", 16)), INT_VAL(ctx->nPlusOneCount));
    dictSet(res, OBJ_VAL(copyString("ghost_count", 11)), INT_VAL(ctx->ghostCount));
    dictSet(res, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString(passed ? "PASSED" : "ANOMALIES_FOUND", passed ? 6 : 15)));

    free(ctx);
    pop(); // res
    return OBJ_VAL(res);
}

int handleAuditCommand(int argc, const char* argv[]) {
    const char* targetDir = ".";
    bool jsonOutput = false;
    bool exportAi = false;
    bool fixOutput = false;
    bool applyFix = false;
    bool htmlOutput = false;
    bool autoHeal = false;
    const char* aiExportFile = NULL;
    const char* fixFilePath = NULL;
    const char* htmlFilePath = "audit_report.html";
    const char* autoHealFile = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            jsonOutput = true;
        } else if (strcmp(argv[i], "--export-ai") == 0) {
            exportAi = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') aiExportFile = argv[++i];
        } else if (strcmp(argv[i], "--fix") == 0) {
            fixOutput = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') fixFilePath = argv[++i];
        } else if (strcmp(argv[i], "--apply-fix") == 0) {
            applyFix = true;
        } else if (strcmp(argv[i], "--auto-heal") == 0) {
            autoHeal = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') autoHealFile = argv[++i];
        } else if (strcmp(argv[i], "--html") == 0) {
            htmlOutput = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') htmlFilePath = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: rudy audit [path] [options]\n\n");
            printf("Deep semantic audit for missing routes, 405 mismatches, 422 schemas, and 401 security gaps.\n\n");
            printf("Options:\n");
            printf("  --json                  Output report in machine-readable JSON\n");
            printf("  --html [file.html]      Generate interactive dark-theme HTML report\n");
            printf("  --export-ai [file.json] Generate fine-tuning dataset for custom AI\n");
            printf("  --fix [file.rdy]        Synthesize runnable backend handler stubs\n");
            printf("  --apply-fix             Directly patch synthesized routes into existing server file\n");
            printf("  --auto-heal [file.rdy]  Autonomously heal and generate resilient server implementation\n");
            printf("  -h, --help              Show this help message\n");
            return 0;
        } else if (argv[i][0] != '-') {
            targetDir = argv[i];
        }
    }

    AuditContext* ctx = (AuditContext*)calloc(1, sizeof(AuditContext));
    if (!ctx) {
        printf("Error: Out of memory allocating audit context.\n");
        return 1;
    }
    auditScanDirectory(ctx, targetDir);
    auditTriangulateIntegrity(ctx);

    if (exportAi) {
        FILE* out = aiExportFile ? fopen(aiExportFile, "wb") : stdout;
        if (out) {
            fprintf(out, "[\n");
            int total = ctx->routeCount + ctx->actionCount;
            int written = 0;
            for (int r = 0; r < ctx->routeCount; r++) {
                AuditRoute* route = &ctx->routes[r];
                fprintf(out, "  {\"prompt\": \"Implement backend route for %s %s\", \"completion\": \"@server.route(\\\"%s\\\", \\\"%s\\\")\\ndef handler(): pass\"}%s\n",
                        route->method, route->path, route->method, route->path,
                        (++written < total) ? "," : "");
            }
            for (int a = 0; a < ctx->actionCount; a++) {
                AuditAction* act = &ctx->actions[a];
                fprintf(out, "  {\"prompt\": \"Connect frontend component %s to %s %s\", \"completion\": \"fetch(\\\"%s\\\", {method: \\\"%s\\\"})\"}%s\n",
                        act->component, act->method, act->action, act->action, act->method,
                        (++written < total) ? "," : "");
            }
            fprintf(out, "]\n");
            if (aiExportFile) {
                fclose(out);
                printf("[AI DATASET EXPORTED] Saved %d training pairs to '%s'\n", total, aiExportFile);
            }
        }
        free(ctx);
        return 0;
    }

    if (htmlOutput) {
        auditGenerateHtmlReport(ctx, targetDir, htmlFilePath);
        printf("[HTML REPORT GENERATED] Interactive report saved to '%s'\n", htmlFilePath);
    }

    if (autoHeal) {
        executeAuditAutoHealWithContext(ctx, targetDir, autoHealFile ? autoHealFile : "healed_server.rdy");
    }

    if (fixOutput || applyFix) {
        const char* dest = applyFix ? (ctx->routeCount > 0 ? ctx->routes[0].file : "server.rdy") :
                           (fixFilePath ? fixFilePath : "generated_routes.rdy");
        FILE* fixF = fopen(dest, applyFix ? "a" : "w");
        if (fixF) {
            fprintf(fixF, "\n# =============================================================================\n");
            fprintf(fixF, "# Autonomous Route Handlers Synthesized by Rudy v%s\n", RUDY_VERSION);
            fprintf(fixF, "# =============================================================================\n\n");
            if (!applyFix) fprintf(fixF, "import server\n\n");

            int stubsCount = 0;
            for (int a = 0; a < ctx->actionCount; a++) {
                AuditAction* act = &ctx->actions[a];
                if (!act->matched) {
                    char fnName[128] = "handle";
                    size_t fi = 6;
                    const char* p = act->action;
                    if (strncmp(p, "/api/", 5) == 0) p += 5;
                    else if (*p == '/') p++;

                    if (*p) fnName[fi++] = '_';
                    while (*p && fi < sizeof(fnName) - 1) {
                        if (*p == '/' || *p == '-') {
                            if (fi > 0 && fnName[fi - 1] != '_') fnName[fi++] = '_';
                        } else if (isalnum((unsigned char)*p)) {
                            fnName[fi++] = (char)tolower((unsigned char)*p);
                        }
                        p++;
                    }
                    fnName[fi] = '\0';

                    fprintf(fixF, "@server.route(\"%s\", \"%s\")\n", act->method, act->action);
                    fprintf(fixF, "def %s(req, res):\n", fnName);
                    fprintf(fixF, "    # Auto-synthesized for %s in %s:%d\n", act->component, act->file, act->line);
                    fprintf(fixF, "    return res.json({\"status\": \"success\", \"endpoint\": \"%s\"})\n\n", act->action);
                    stubsCount++;
                }
            }
            fclose(fixF);
            if (applyFix) {
                printf("[APPLY-FIX COMPLETE] Successfully patched %d route handler(s) directly into '%s'\n", stubsCount, dest);
            } else {
                printf("[AUTO-FIX COMPLETE] Synthesized %d backend route stubs in '%s'\n", stubsCount, dest);
            }
        }
    }

    if (jsonOutput) {
        printf("{\n");
        printf("  \"target_dir\": \"%s\",\n", targetDir);
        printf("  \"files_scanned\": %d,\n", ctx->filesScanned);
        printf("  \"total_routes\": %d,\n", ctx->routeCount);
        printf("  \"total_actions\": %d,\n", ctx->actionCount);
        printf("  \"missing_endpoints\": %d,\n", ctx->missingCount);
        printf("  \"method_mismatches\": %d,\n", ctx->methodMismatchCount);
        printf("  \"payload_mismatches\": %d,\n", ctx->payloadMismatchCount);
        printf("  \"security_gaps\": %d,\n", ctx->securityGapCount);
        printf("  \"n_plus_one_queries\": %d,\n", ctx->nPlusOneCount);
        printf("  \"ghost_endpoints\": %d,\n", ctx->ghostCount);
        printf("  \"status\": \"%s\"\n", (ctx->missingCount == 0 && ctx->methodMismatchCount == 0 && ctx->payloadMismatchCount == 0) ? "PASSED" : "ANOMALIES_FOUND");
        printf("}\n");
        int ret = (ctx->missingCount == 0 && ctx->methodMismatchCount == 0 && ctx->payloadMismatchCount == 0) ? 0 : 1;
        free(ctx);
        return ret;
    }

    printf("==================================================================\n");
    printf("  Rudy Deep Semantic Codebase & Route Integrity Auditor (v%s)    \n", RUDY_VERSION);
    printf("==================================================================\n");
    printf("Target Directory  : %s\n", targetDir);
    printf("Files Scanned     : %d\n", ctx->filesScanned);
    printf("Backend Routes    : %d\n", ctx->routeCount);
    printf("Frontend Actions  : %d\n", ctx->actionCount);
    printf("------------------------------------------------------------------\n");

    for (int a = 0; a < ctx->actionCount; a++) {
        AuditAction* act = &ctx->actions[a];
        if (act->matched) {
            if (act->payloadMismatch) {
                printf(" [PAYLOAD 422]      %-6s %-24s <-- %s (%s:%d)\n",
                       act->method, act->action, act->component, act->file, act->line);
                printf("   --> ERROR: Payload mismatch 422! Backend requires field '%s' missing in frontend call.\n",
                       act->missingField);
            } else {
                printf(" [OK CONNECTED]     %-6s %-24s <-- %s (%s:%d)\n",
                       act->method, act->action, act->component, act->file, act->line);
            }
        } else if (act->methodMismatch) {
            printf(" [METHOD MISMATCH]  %-6s %-24s <-- %s (%s:%d)\n",
                   act->method, act->action, act->component, act->file, act->line);
            printf("   --> ERROR: Method mismatch 405! Frontend requests %s '%s', but backend only defines %s '%s'!\n",
                   act->method, act->action, act->expectedMethod, act->action);
        } else {
            printf(" [CRITICAL 404]     %-6s %-24s <-- %s (%s:%d)\n",
                   act->method, act->action, act->component, act->file, act->line);
            printf("   --> ERROR: Missing backend handler for %s '%s'!\n", act->method, act->action);
        }
    }

    for (int r = 0; r < ctx->routeCount; r++) {
        AuditRoute* route = &ctx->routes[r];
        if (route->isSensitive && !route->hasGuard) {
            printf(" [SECURITY 401/403] %-6s %-24s in %s:%d\n",
                   route->method, route->path, route->file, route->line);
            printf("   --> WARNING: Sensitive route has no authentication guard decorator (@guard/@jwt)!\n");
        }
        if (route->nPlusOneQuery) {
            printf(" [PERF N+1 LOOP]    %-6s %-24s in %s:%d\n",
                   route->method, route->path, route->file, route->line);
            printf("   --> WARNING: Database query executed inside loop block!\n");
        }
        if (!route->called) {
            printf(" [GHOST ROUTE]      %-6s %-24s in %s:%d (Unconsumed by UI)\n",
                   route->method, route->path, route->file, route->line);
        }
    }

    printf("------------------------------------------------------------------\n");
    int totalIssues = ctx->missingCount + ctx->methodMismatchCount + ctx->payloadMismatchCount;
    int ret = (totalIssues == 0) ? 0 : 1;
    if (totalIssues == 0) {
        printf("[AUDIT PASSED] 100%% of frontend actions connected and verified!\n");
    } else {
        printf("[AUDIT FAILED] Found %d missing, %d method mismatch, %d payload mismatch!\n",
               ctx->missingCount, ctx->methodMismatchCount, ctx->payloadMismatchCount);
    }
    free(ctx);
    return ret;
}
