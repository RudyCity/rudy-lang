// src/ai/semantic_ast_embed.c
// Rudy AI Semantic Codebase AST Embedding & Relationship Mapping Subsystem
#include "rudy/ai/semantic_ast_embed.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/memory.h"
#include "rudy/core/table.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static inline ObjString* sStr(const char* s) {
    return copyString(s, (int)strlen(s));
}

// -----------------------------------------------------------------------------
// 1. AST Entity & Index Lifecycle
// -----------------------------------------------------------------------------

AstEmbedIndex* astEmbedIndexCreate(void) {
    AstEmbedIndex* idx = (AstEmbedIndex*)malloc(sizeof(AstEmbedIndex));
    if (!idx) return NULL;
    idx->count = 0;
    idx->capacity = 64;
    idx->entities = (AstEntity*)malloc(sizeof(AstEntity) * (size_t)idx->capacity);
    idx->vectorCol = vectorCollectionNew("ast_embeddings", AST_EMBED_DIM, "cosine");
    return idx;
}

void astEmbedIndexFree(AstEmbedIndex* idx) {
    if (!idx) return;
    if (idx->entities) free(idx->entities);
    if (idx->vectorCol) vectorCollectionFree(idx->vectorCol);
    free(idx);
}

static void astIndexAddEntity(AstEmbedIndex* idx, const AstEntity* ent) {
    if (!idx) return;
    if (idx->count >= idx->capacity) {
        int oldCap = idx->capacity;
        idx->capacity = oldCap < 64 ? 64 : oldCap * 2;
        idx->entities = (AstEntity*)realloc(idx->entities, sizeof(AstEntity) * (size_t)idx->capacity);
    }
    idx->entities[idx->count] = *ent;

    // Insert into VectorCollection
    ObjDict* meta = newDict();
    push(OBJ_VAL(meta));
    dictSetByCString(meta, "name", OBJ_VAL(sStr(ent->name))); /* T32 */
    dictSetByCString(meta, "type", NUMBER_VAL((double)ent->type)); /* T32 */
    dictSetByCString(meta, "path", OBJ_VAL(sStr(ent->path))); /* T32 */
    dictSetByCString(meta, "method", OBJ_VAL(sStr(ent->method))); /* T32 */
    dictSetByCString(meta, "file", OBJ_VAL(sStr(ent->filePath))); /* T32 */
    dictSetByCString(meta, "line", NUMBER_VAL((double)ent->line)); /* T32 */

    vectorCollectionInsert(idx->vectorCol, ent->id, ent->embedding, OBJ_VAL(meta));
    pop(); // meta

    idx->count++;
}

// -----------------------------------------------------------------------------
// 2. 64-Dimensional Semantic AST Vector Projection
// -----------------------------------------------------------------------------

void astEmbedComputeVector(const AstEntity* ent, float* outVec, int dim) {
    for (int i = 0; i < dim; i++) outVec[i] = 0.0f;

    // Dims 0..5: Node Type One-Hot
    if (ent->type >= 0 && ent->type <= 5) {
        outVec[ent->type] = 2.0f;
    }

    // Dims 6..10: HTTP Verb One-Hot
    if (strcmp(ent->method, "GET") == 0) outVec[6] = 2.0f;
    else if (strcmp(ent->method, "POST") == 0) outVec[7] = 2.0f;
    else if (strcmp(ent->method, "PUT") == 0) outVec[8] = 2.0f;
    else if (strcmp(ent->method, "DELETE") == 0) outVec[9] = 2.0f;
    else if (ent->method[0] != '\0') outVec[10] = 1.5f;

    // Dims 11..31: Path Token Hashes
    if (ent->path[0] != '\0') {
        const char* p = ent->path;
        char seg[64];
        while (*p) {
            while (*p == '/' || *p == ' ' || *p == ':') p++;
            size_t sidx = 0;
            while (*p && *p != '/' && *p != '?' && sidx + 1 < sizeof(seg)) {
                seg[sidx++] = (char)tolower((unsigned char)*p++);
            }
            seg[sidx] = '\0';
            if (sidx > 0) {
                uint32_t h = 5381;
                for (size_t k = 0; k < sidx; k++) {
                    h = ((h << 5) + h) + (uint32_t)seg[k];
                }
                int slot = 11 + (int)(h % 21);
                outVec[slot] += 1.2f;
                if (outVec[slot] > 3.0f) outVec[slot] = 3.0f;
            }
        }
    }

    // Dims 32..47: Body Fields & Parameter Hashes
    if (ent->bodyFields[0] != '\0') {
        const char* b = ent->bodyFields;
        char field[64];
        while (*b) {
            while (*b == ',' || *b == ' ' || *b == '[' || *b == ']' || *b == '\'' || *b == '"') b++;
            size_t fidx = 0;
            while (*b && *b != ',' && *b != ' ' && *b != ']' && fidx + 1 < sizeof(field)) {
                field[fidx++] = (char)tolower((unsigned char)*b++);
            }
            field[fidx] = '\0';
            if (fidx > 0) {
                uint32_t h = 2166136261u;
                for (size_t k = 0; k < fidx; k++) {
                    h = (h ^ (uint32_t)field[k]) * 16777619u;
                }
                int slot = 32 + (int)(h % 16);
                outVec[slot] += 1.0f;
                if (outVec[slot] > 2.5f) outVec[slot] = 2.5f;
            }
        }
    }

    // Dims 48..55: Security Context & Auth Indicators
    const char* sig = ent->signature;
    if (strstr(sig, "jwt") || strstr(sig, "guard") || strstr(sig, "auth") || strstr(ent->path, "admin") || strstr(sig, "protect")) {
        outVec[48] += 2.0f;
        outVec[49] += 1.5f;
    }
    if (strstr(sig, "token") || strstr(sig, "bearer") || strstr(sig, "session")) {
        outVec[50] += 1.8f;
    }

    // Dims 56..63: Trigram N-gram Character Embeddings
    size_t nameLen = strlen(ent->name);
    for (size_t i = 0; i + 2 < nameLen; i++) {
        uint32_t th = (uint32_t)((unsigned char)ent->name[i] * 31 + (unsigned char)ent->name[i + 1]) * 31 + (unsigned char)ent->name[i + 2];
        int slot = 56 + (int)(th % 8);
        outVec[slot] += 0.4f;
        if (outVec[slot] > 2.0f) outVec[slot] = 2.0f;
    }

    // L2 Vector Normalization
    float sumSq = 0.0f;
    for (int i = 0; i < dim; i++) sumSq += outVec[i] * outVec[i];
    if (sumSq > 1e-7f) {
        float invNorm = 1.0f / sqrtf(sumSq);
        for (int i = 0; i < dim; i++) outVec[i] *= invNorm;
    }
}

// -----------------------------------------------------------------------------
// 3. Recursive Codebase AST Parser & Extractor
// -----------------------------------------------------------------------------

static void parseFileAstEntities(AstEmbedIndex* idx, const char* filePath, const char* content) {
    const char* p = content;
    int line = 1;
    int entitySeq = 1;

    char currentComp[128] = "Component";
    const char* b = strrchr(filePath, '\\');
    if (!b) b = strrchr(filePath, '/');
    if (b) {
        snprintf(currentComp, sizeof(currentComp), "%s", b + 1);
        char* dot = strrchr(currentComp, '.');
        if (dot) *dot = '\0';
    }

    bool activeGuard = false;

    while (*p) {
        // Track line numbers
        if (*p == '\n') {
            line++;
            p++;
            continue;
        }

        // 1. Guard Decorators: @guard(...) or @jwt_required
        if (strncmp(p, "@guard", 6) == 0 || strncmp(p, "@jwt", 4) == 0) {
            activeGuard = true;
            AstEntity ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.id, sizeof(ent.id), "GUARD_%04d_%d", idx->count + 1, line);
            ent.type = AST_ENTITY_SECURITY_GUARD;
            strcpy(ent.name, "SecurityGuard");
            strcpy(ent.filePath, filePath);
            ent.line = line;
            strcpy(ent.signature, "@guard(jwt_required)");
            astEmbedComputeVector(&ent, ent.embedding, AST_EMBED_DIM);
            astIndexAddEntity(idx, &ent);
        }

        // 2. Backend Route Handler: @server.route('METHOD', '/path')
        if (strncmp(p, "@server.route", 13) == 0) {
            while (*p && *p != '(') p++;
            if (*p == '(') {
                p++;
                char method[16] = "GET";
                char path[128] = "/";

                // Extract Method
                while (*p && (*p == ' ' || *p == '\'' || *p == '"')) p++;
                size_t midx = 0;
                while (*p && *p != '\'' && *p != '"' && *p != ',' && midx + 1 < sizeof(method)) {
                    method[midx++] = *p++;
                }
                method[midx] = '\0';

                // Extract Path
                while (*p && *p != ',') p++;
                if (*p == ',') p++;
                while (*p && (*p == ' ' || *p == '\'' || *p == '"')) p++;
                size_t pidx = 0;
                while (*p && *p != '\'' && *p != '"' && *p != ')' && pidx + 1 < sizeof(path)) {
                    path[pidx++] = *p++;
                }
                path[pidx] = '\0';

                // Next line: function name
                char fnName[128] = "route_handler";
                const char* fnSearch = p;
                while (*fnSearch && *fnSearch != '\n') fnSearch++;
                if (*fnSearch == '\n') {
                    fnSearch++;
                    while (*fnSearch && (*fnSearch == ' ' || *fnSearch == '\t')) fnSearch++;
                    if (strncmp(fnSearch, "def ", 4) == 0) {
                        fnSearch += 4;
                        size_t fidx = 0;
                        while (*fnSearch && *fnSearch != '(' && *fnSearch != ' ' && fidx + 1 < sizeof(fnName)) {
                            fnName[fidx++] = *fnSearch++;
                        }
                        fnName[fidx] = '\0';
                    }
                }

                AstEntity ent;
                memset(&ent, 0, sizeof(ent));
                snprintf(ent.id, sizeof(ent.id), "ROUTE_%s_%03d", method, entitySeq++);
                ent.type = AST_ENTITY_ROUTE_HANDLER;
                snprintf(ent.name, sizeof(ent.name), "%s", fnName);
                snprintf(ent.path, sizeof(ent.path), "%s", path);
                snprintf(ent.method, sizeof(ent.method), "%s", method);
                snprintf(ent.filePath, sizeof(ent.filePath), "%s", filePath);
                ent.line = line;
                snprintf(ent.signature, sizeof(ent.signature), "def %s(req, res)", fnName);
                if (activeGuard) {
                    strcat(ent.signature, " [@guard]");
                    activeGuard = false;
                }
                astEmbedComputeVector(&ent, ent.embedding, AST_EMBED_DIM);
                astIndexAddEntity(idx, &ent);
            }
        }

        // 3. Frontend Client Fetch: fetch('/path', {method: 'METHOD', body: ...})
        if (strncmp(p, "fetch(", 6) == 0) {
            p += 6;
            char path[128] = "/";
            char method[16] = "GET";
            char bodyFields[256] = "";

            while (*p && (*p == ' ' || *p == '\'' || *p == '"' || *p == '`')) p++;
            size_t pidx = 0;
            while (*p && *p != '\'' && *p != '"' && *p != '`' && *p != ',' && *p != ')' && pidx + 1 < sizeof(path)) {
                path[pidx++] = *p++;
            }
            path[pidx] = '\0';
            if ((path[0] != '/' && strncmp(path, "http", 4) != 0) ||
                strchr(path, '\n') || strchr(path, '\r') || strchr(path, '{') || strchr(path, '}')) {
                continue;
            }

            // Check options dictionary
            while (*p && *p != ',' && *p != ')' && *p != '\n') p++;
            if (*p == ',') {
                const char* opts = p;
                const char* mPos = strstr(opts, "method");
                if (mPos && mPos - opts < 200) {
                    mPos += 6;
                    while (*mPos && (*mPos == ' ' || *mPos == ':' || *mPos == '\'' || *mPos == '"')) mPos++;
                    size_t mi = 0;
                    while (*mPos && isalpha((unsigned char)*mPos) && mi + 1 < sizeof(method)) {
                        method[mi++] = (char)toupper((unsigned char)*mPos++);
                    }
                    method[mi] = '\0';
                }

                const char* bPos = strstr(opts, "body");
                if (bPos && bPos - opts < 300) {
                    snprintf(bodyFields, sizeof(bodyFields), "data, payload");
                }
            }

            AstEntity ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.id, sizeof(ent.id), "FETCH_%s_%03d", method, entitySeq++);
            ent.type = AST_ENTITY_CLIENT_FETCH;
            snprintf(ent.name, sizeof(ent.name), "%s.fetch", currentComp);
            snprintf(ent.path, sizeof(ent.path), "%s", path);
            snprintf(ent.method, sizeof(ent.method), "%s", method);
            snprintf(ent.filePath, sizeof(ent.filePath), "%s", filePath);
            ent.line = line;
            snprintf(ent.signature, sizeof(ent.signature), "fetch('%s', method='%s')", path, method);
            snprintf(ent.bodyFields, sizeof(ent.bodyFields), "%s", bodyFields);
            astEmbedComputeVector(&ent, ent.embedding, AST_EMBED_DIM);
            astIndexAddEntity(idx, &ent);
        }

        // 4. Form Action: <form action='/path' method='POST'>
        if (strncmp(p, "<form", 5) == 0) {
            char path[128] = "/";
            char method[16] = "POST";
            const char* aPos = strstr(p, "action=");
            if (aPos) {
                aPos += 7;
                while (*aPos && (*aPos == ' ' || *aPos == '\'' || *aPos == '"')) aPos++;
                size_t pi = 0;
                while (*aPos && *aPos != '\'' && *aPos != '"' && *aPos != ' ' && *aPos != '>' && pi + 1 < sizeof(path)) {
                    path[pi++] = *aPos++;
                }
                path[pi] = '\0';
            }
            const char* mPos = strstr(p, "method=");
            if (mPos) {
                mPos += 7;
                while (*mPos && (*mPos == ' ' || *mPos == '\'' || *mPos == '"')) mPos++;
                size_t mi = 0;
                while (*mPos && isalpha((unsigned char)*mPos) && mi + 1 < sizeof(method)) {
                    method[mi++] = (char)toupper((unsigned char)*mPos++);
                }
                method[mi] = '\0';
            }

            AstEntity ent;
            memset(&ent, 0, sizeof(ent));
            snprintf(ent.id, sizeof(ent.id), "FORM_%s_%03d", method, entitySeq++);
            ent.type = AST_ENTITY_FORM_ACTION;
            snprintf(ent.name, sizeof(ent.name), "%s.form", currentComp);
            snprintf(ent.path, sizeof(ent.path), "%s", path);
            snprintf(ent.method, sizeof(ent.method), "%s", method);
            snprintf(ent.filePath, sizeof(ent.filePath), "%s", filePath);
            ent.line = line;
            snprintf(ent.signature, sizeof(ent.signature), "<form action='%s' method='%s'>", path, method);
            astEmbedComputeVector(&ent, ent.embedding, AST_EMBED_DIM);
            astIndexAddEntity(idx, &ent);
        }

        p++;
    }
}

// Helper to read entire file safely
static char* readCodeFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size <= 0 || size > 2 * 1024 * 1024) { // 2MB max
        fclose(f);
        return NULL;
    }
    char* buf = (char*)malloc((size_t)size + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t read = fread(buf, 1, (size_t)size, f);
    buf[read] = '\0';
    fclose(f);
    return buf;
}

static bool isSupportedCodeFile(const char* name) {
    const char* dot = strrchr(name, '.');
    if (!dot) return false;
    return (strcmp(dot, ".rdy") == 0 || strcmp(dot, ".jsx") == 0 ||
            strcmp(dot, ".js") == 0 || strcmp(dot, ".tsx") == 0 ||
            strcmp(dot, ".ts") == 0 || strcmp(dot, ".py") == 0);
}

int astEmbedScanDirectory(AstEmbedIndex* idx, const char* dirPath) {
    if (!idx || !dirPath) return 0;
    int initialCount = idx->count;

#ifdef _WIN32
    char searchPattern[512];
    snprintf(searchPattern, sizeof(searchPattern), "%s\\*.*", dirPath);
    WIN32_FIND_DATAA fd;
    HANDLE hFind = FindFirstFileA(searchPattern, &fd);
    if (hFind != INVALID_HANDLE_VALUE) {
        do {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0 ||
                strcmp(fd.cFileName, "node_modules") == 0 || strcmp(fd.cFileName, ".git") == 0 ||
                strcmp(fd.cFileName, "build") == 0) {
                continue;
            }
            char subPath[512];
            snprintf(subPath, sizeof(subPath), "%s\\%s", dirPath, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                astEmbedScanDirectory(idx, subPath);
            } else if (isSupportedCodeFile(fd.cFileName)) {
                char* content = readCodeFile(subPath);
                if (content) {
                    parseFileAstEntities(idx, subPath, content);
                    free(content);
                }
            }
        } while (FindNextFileA(hFind, &fd));
        FindClose(hFind);
    }
#else
    DIR* dir = opendir(dirPath);
    if (dir) {
        struct dirent* entry;
        while ((entry = readdir(dir)) != NULL) {
            if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0 ||
                strcmp(entry->d_name, "node_modules") == 0 || strcmp(entry->d_name, ".git") == 0 ||
                strcmp(entry->d_name, "build") == 0) {
                continue;
            }
            char subPath[512];
            snprintf(subPath, sizeof(subPath), "%s/%s", dirPath, entry->d_name);
            struct stat st;
            if (stat(subPath, &st) == 0) {
                if (S_ISDIR(st.st_mode)) {
                    astEmbedScanDirectory(idx, subPath);
                } else if (isSupportedCodeFile(entry->d_name)) {
                    char* content = readCodeFile(subPath);
                    if (content) {
                        parseFileAstEntities(idx, subPath, content);
                        free(content);
                    }
                }
            }
        }
        closedir(dir);
    }
#endif

    return idx->count - initialCount;
}

// -----------------------------------------------------------------------------
// 4. Semantic Search & Cross-Linking Correlation
// -----------------------------------------------------------------------------

Value astEmbedSearch(AstEmbedIndex* idx, const char* query, int topK) {
    if (!idx || !query || topK <= 0) return NONE_VAL;

    // Create query entity and compute vector
    AstEntity qEnt;
    memset(&qEnt, 0, sizeof(qEnt));
    qEnt.type = AST_ENTITY_FUNCTION;
    snprintf(qEnt.name, sizeof(qEnt.name), "%s", query);
    snprintf(qEnt.signature, sizeof(qEnt.signature), "%s", query);
    if (strstr(query, "GET") || strstr(query, "get")) strcpy(qEnt.method, "GET");
    else if (strstr(query, "POST") || strstr(query, "post")) strcpy(qEnt.method, "POST");
    if (strstr(query, "/")) {
        const char* sl = strchr(query, '/');
        snprintf(qEnt.path, sizeof(qEnt.path), "%s", sl);
    }
    astEmbedComputeVector(&qEnt, qEnt.embedding, AST_EMBED_DIM);

    return vectorCollectionSearch(idx->vectorCol, qEnt.embedding, topK);
}

Value astEmbedCorrelate(AstEmbedIndex* idx) {
    if (!idx) return NONE_VAL;

    ObjList* matches = newList();
    push(OBJ_VAL(matches));
    ObjList* missingRoutes = newList();
    push(OBJ_VAL(missingRoutes));
    ObjList* methodMismatches = newList();
    push(OBJ_VAL(methodMismatches));

    // Iterate over all frontend client fetch and form action nodes
    for (int i = 0; i < idx->count; i++) {
        const AstEntity* client = &idx->entities[i];
        if (client->type != AST_ENTITY_CLIENT_FETCH && client->type != AST_ENTITY_FORM_ACTION) {
            continue;
        }

        bool matched = false;
        float bestScore = 0.0f;


        for (int j = 0; j < idx->count; j++) {
            const AstEntity* server = &idx->entities[j];
            if (server->type != AST_ENTITY_ROUTE_HANDLER) continue;

            float sim = vectorCosineSimilarity(client->embedding, server->embedding, AST_EMBED_DIM);
            if (sim > bestScore) {
                bestScore = sim;

            }

            if (strcmp(client->path, server->path) == 0) {
                if (strcmp(client->method, server->method) == 0) {
                    matched = true;
                    ObjDict* pair = newDict();
                    push(OBJ_VAL(pair));
                    dictSetByCString(pair, "client", OBJ_VAL(sStr(client->name))); /* T32 */
                    dictSetByCString(pair, "server", OBJ_VAL(sStr(server->name))); /* T32 */
                    dictSetByCString(pair, "path", OBJ_VAL(sStr(client->path))); /* T32 */
                    dictSetByCString(pair, "method", OBJ_VAL(sStr(client->method))); /* T32 */
                    dictSetByCString(pair, "similarity", NUMBER_VAL((double)sim)); /* T32 */
                    listAppend(matches, OBJ_VAL(pair));
                    pop(); // pair
                    break;
                } else {
                    ObjDict* m = newDict();
                    push(OBJ_VAL(m));
                    dictSetByCString(m, "client_component", OBJ_VAL(sStr(client->name))); /* T32 */
                    dictSetByCString(m, "path", OBJ_VAL(sStr(client->path))); /* T32 */
                    dictSetByCString(m, "client_method", OBJ_VAL(sStr(client->method))); /* T32 */
                    dictSetByCString(m, "server_method", OBJ_VAL(sStr(server->method))); /* T32 */
                    listAppend(methodMismatches, OBJ_VAL(m));
                    pop(); // m
                    matched = true;
                    break;
                }
            }
        }

        if (!matched) {
            ObjDict* miss = newDict();
            push(OBJ_VAL(miss));
            dictSetByCString(miss, "client_component", OBJ_VAL(sStr(client->name))); /* T32 */
            dictSetByCString(miss, "path", OBJ_VAL(sStr(client->path))); /* T32 */
            dictSetByCString(miss, "method", OBJ_VAL(sStr(client->method))); /* T32 */
            dictSetByCString(miss, "file", OBJ_VAL(sStr(client->filePath))); /* T32 */
            dictSetByCString(miss, "line", NUMBER_VAL((double)client->line)); /* T32 */
            listAppend(missingRoutes, OBJ_VAL(miss));
            pop(); // miss
        }
    }

    ObjDict* result = newDict();
    push(OBJ_VAL(result));
    dictSet(result, OBJ_VAL(sStr("total_entities")), NUMBER_VAL((double)idx->count));
    dictSet(result, OBJ_VAL(sStr("connected_pairs")), OBJ_VAL(matches));
    dictSet(result, OBJ_VAL(sStr("missing_routes")), OBJ_VAL(missingRoutes));
    dictSet(result, OBJ_VAL(sStr("method_mismatches")), OBJ_VAL(methodMismatches));

    pop(); // result
    pop(); // methodMismatches
    pop(); // missingRoutes
    pop(); // matches

    return OBJ_VAL(result);
}

// -----------------------------------------------------------------------------
// 5. Native Builtin Module: ast_embed
// -----------------------------------------------------------------------------

static AstEmbedIndex* g_activeEmbedIndex = NULL;

Value astEmbedScanNative(int argCount, Value* args) {
    const char* dir = ".";
    if (argCount >= 1 && IS_STRING(args[0])) {
        dir = objStringChars(AS_STRING(args[0]));
    }

    if (g_activeEmbedIndex) {
        astEmbedIndexFree(g_activeEmbedIndex);
    }
    g_activeEmbedIndex = astEmbedIndexCreate();

    int count = astEmbedScanDirectory(g_activeEmbedIndex, dir);

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(sStr("scanned_dir")), OBJ_VAL(sStr(dir)));
    dictSet(res, OBJ_VAL(sStr("entities_indexed")), NUMBER_VAL((double)count));
    dictSet(res, OBJ_VAL(sStr("dimension")), NUMBER_VAL((double)AST_EMBED_DIM));
    pop(); // res

    return OBJ_VAL(res);
}

Value astEmbedSearchNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("ast_embed.search(query[, top_k]) requires query string.");
        return NONE_VAL;
    }
    if (!g_activeEmbedIndex) {
        g_activeEmbedIndex = astEmbedIndexCreate();
        astEmbedScanDirectory(g_activeEmbedIndex, ".");
    }

    const char* q = objStringChars(AS_STRING(args[0]));
    int topK = 5;
    if (argCount >= 2 && IS_NUMBER(args[1])) {
        topK = (int)AS_NUMBER(args[1]);
        if (topK <= 0) topK = 5;
    }

    return astEmbedSearch(g_activeEmbedIndex, q, topK);
}

Value astEmbedCorrelateNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    if (!g_activeEmbedIndex) {
        g_activeEmbedIndex = astEmbedIndexCreate();
        astEmbedScanDirectory(g_activeEmbedIndex, ".");
    }
    return astEmbedCorrelate(g_activeEmbedIndex);
}

Value astEmbedVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(sStr("Rudy Semantic AST Embedding Engine v" RUDY_VERSION " (64D Vector Representation)"));
}

void registerBuiltinSemanticAstEmbed(void) {
    ObjModule* mod = getOrCreateModule("ast_embed");
    defineNativeInTable(&mod->globals, "scan", astEmbedScanNative, -1);
    defineNativeInTable(&mod->globals, "search", astEmbedSearchNative, -1);
    defineNativeInTable(&mod->globals, "correlate", astEmbedCorrelateNative, 0);
    defineNativeInTable(&mod->globals, "version", astEmbedVersionNative, 0);
}

// -----------------------------------------------------------------------------
// 6. CLI Command Handler: rudy embed
// -----------------------------------------------------------------------------

int handleEmbedCommand(int argc, const char* argv[]) {
    const char* targetDir = ".";
    const char* searchQuery = NULL;
    int topK = 5;

    for (int i = 2; i < argc; i++) {
        if (strncmp(argv[i], "--search=", 9) == 0) {
            searchQuery = argv[i] + 9;
        } else if (strncmp(argv[i], "--top=", 6) == 0) {
            topK = atoi(argv[i] + 6);
            if (topK <= 0) topK = 5;
        } else if (argv[i][0] != '-') {
            targetDir = argv[i];
        }
    }

    printf("==================================================================\n");
    printf("     Rudy AI Semantic Codebase AST Embedding Engine v%s\n", RUDY_VERSION);
    printf("==================================================================\n");
    printf("Scanning target codebase directory: '%s' ...\n", targetDir);

    AstEmbedIndex* idx = astEmbedIndexCreate();
    int total = astEmbedScanDirectory(idx, targetDir);
    printf("Successfully extracted and indexed %d AST entities (64D vectors).\n", total);

    if (searchQuery) {
        printf("------------------------------------------------------------------\n");
        printf("Semantic Vector Search for: \"%s\" (Top %d matches):\n", searchQuery, topK);
        Value sRes = astEmbedSearch(idx, searchQuery, topK);
        if (IS_LIST(sRes)) {
            ObjList* l = AS_LIST(sRes);
            for (int i = 0; i < l->items.count; i++) {
                if (IS_DICT(l->items.values[i])) {
                    ObjDict* d = AS_DICT(l->items.values[i]);
                    Value idVal, scoreVal;
                    dictGetByCString(d, "id", &idVal);
                    dictGetByCString(d, "score", &scoreVal);
                    const char* idStr = IS_STRING(idVal) ? AS_CSTRING(idVal) : "unknown";
                    double score = IS_NUMBER(scoreVal) ? AS_NUMBER(scoreVal) : 0.0;
                    printf("  #%d [%.4f] -> Entity ID: %s\n", i + 1, score, idStr);
                }
            }
        }
    } else {
        printf("------------------------------------------------------------------\n");
        printf("Running Codebase Relationship & Correlation Triangulation...\n");
        Value cRes = astEmbedCorrelate(idx);
        if (IS_DICT(cRes)) {
            ObjDict* cd = AS_DICT(cRes);
            Value cpVal, mrVal, mmVal;
            dictGetByCString(cd, "connected_pairs", &cpVal);
            dictGetByCString(cd, "missing_routes", &mrVal);
            dictGetByCString(cd, "method_mismatches", &mmVal);
            int cpCount = IS_LIST(cpVal) ? AS_LIST(cpVal)->items.count : 0;
            int mrCount = IS_LIST(mrVal) ? AS_LIST(mrVal)->items.count : 0;
            int mmCount = IS_LIST(mmVal) ? AS_LIST(mmVal)->items.count : 0;
            printf("Connected Frontend-Backend Pairs : %d\n", cpCount);
            printf("Missing Route Defects (404)     : %d\n", mrCount);
            printf("Method Mismatches (405)          : %d\n", mmCount);
        }
    }

    printf("==================================================================\n");
    astEmbedIndexFree(idx);
    return 0;
}
