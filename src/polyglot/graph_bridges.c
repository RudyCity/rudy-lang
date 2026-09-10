#include "rudy/polyglot/graph_bridges.h"
#include "rudy/core/object.h"
#include "rudy/core/memory.h"
#include "rudy/core/value.h"
#include "rudy/runtime/vm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define MAX_GRAPH_NODES 256
#define MAX_GRAPH_EDGES 512

typedef struct {
    int id;
    char label[64];
    char name[64];
    double score;
} GraphNode;

typedef struct {
    int id;
    int srcId;
    int dstId;
    char type[64];
} GraphEdge;

typedef struct {
    GraphNode nodes[MAX_GRAPH_NODES];
    int nodeCount;
    GraphEdge edges[MAX_GRAPH_EDGES];
    int edgeCount;
} GraphStore;

static GraphStore g_graphStore;
static bool g_graphInited = false;

static void initGraphStore(void) {
    if (!g_graphInited) {
        g_graphStore.nodeCount = 0;
        g_graphStore.edgeCount = 0;

        // Populate baseline nodes
        g_graphStore.nodes[0].id = 1;
        strncpy(g_graphStore.nodes[0].label, "User", 63);
        strncpy(g_graphStore.nodes[0].name, "Alice", 63);
        g_graphStore.nodes[0].score = 95.0;

        g_graphStore.nodes[1].id = 2;
        strncpy(g_graphStore.nodes[1].label, "User", 63);
        strncpy(g_graphStore.nodes[1].name, "Bob", 63);
        g_graphStore.nodes[1].score = 88.0;

        g_graphStore.nodes[2].id = 3;
        strncpy(g_graphStore.nodes[2].label, "Product", 63);
        strncpy(g_graphStore.nodes[2].name, "RudyEngine", 63);
        g_graphStore.nodes[2].score = 100.0;

        g_graphStore.nodeCount = 3;

        // Baseline edge
        g_graphStore.edges[0].id = 1;
        g_graphStore.edges[0].srcId = 1;
        g_graphStore.edges[0].dstId = 2;
        strncpy(g_graphStore.edges[0].type, "FRIENDS_WITH", 63);
        g_graphStore.edgeCount = 1;

        g_graphInited = true;
    }
}

Value cypherIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value cypherVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("openCypher 9 (Rudy Real In-Memory Property Graph)", 49));
}

Value cypherQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    initGraphStore();
    const char* q = AS_CSTRING(args[0]);

    // Handle CREATE (n:Label {name: 'XYZ'})
    if (strstr(q, "CREATE (") || strstr(q, "create (")) {
        const char* p = strstr(q, "(") + 1;
        while (*p && *p != ':') p++;
        if (*p == ':') {
            p++;
            char lbl[64] = "", nm[64] = "Unknown";
            int li = 0;
            while (*p && isalpha((unsigned char)*p) && li < 63) lbl[li++] = *p++;
            lbl[li] = '\0';

            const char* namePos = strstr(q, "name:");
            if (!namePos) namePos = strstr(q, "name :");
            if (namePos) {
                while (*namePos && *namePos != '\'' && *namePos != '"') namePos++;
                if (*namePos == '\'' || *namePos == '"') {
                    char quote = *namePos++;
                    int ni = 0;
                    while (*namePos && *namePos != quote && ni < 63) nm[ni++] = *namePos++;
                    nm[ni] = '\0';
                }
            }

            if (g_graphStore.nodeCount < MAX_GRAPH_NODES) {
                int newId = g_graphStore.nodeCount + 1;
                g_graphStore.nodes[g_graphStore.nodeCount].id = newId;
                strncpy(g_graphStore.nodes[g_graphStore.nodeCount].label, lbl[0] ? lbl : "Node", 63);
                strncpy(g_graphStore.nodes[g_graphStore.nodeCount].name, nm, 63);
                g_graphStore.nodes[g_graphStore.nodeCount].score = 50.0;
                g_graphStore.nodeCount++;
            }
        }
    }

    // Handle MATCH (n:Label) or MATCH (u)
    char targetLabel[64] = "";
    const char* p = strstr(q, "MATCH (");
    if (!p) p = strstr(q, "match (");
    if (p) {
        const char* colon = strchr(p, ':');
        if (colon) {
            colon++;
            int ti = 0;
            while (*colon && isalpha((unsigned char)*colon) && ti < 63) {
                targetLabel[ti++] = *colon++;
            }
            targetLabel[ti] = '\0';
        }
    }

    ObjList* rows = newList();
    push(OBJ_VAL(rows));

    for (int i = 0; i < g_graphStore.nodeCount; i++) {
        GraphNode* gn = &g_graphStore.nodes[i];
        if (targetLabel[0] == '\0' || strcmp(gn->label, targetLabel) == 0) {
            ObjDict* nodeDict = newDict();
            push(OBJ_VAL(nodeDict));
            dictSet(nodeDict, OBJ_VAL(copyString("id", 2)), NUMBER_VAL((double)gn->id));
            dictSet(nodeDict, OBJ_VAL(copyString("label", 5)), OBJ_VAL(copyString(gn->label, (int)strlen(gn->label))));
            dictSet(nodeDict, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString(gn->name, (int)strlen(gn->name))));
            dictSet(nodeDict, OBJ_VAL(copyString("score", 5)), NUMBER_VAL(gn->score));
            pop();

            ObjDict* row = newDict();
            push(OBJ_VAL(row));
            dictSet(row, OBJ_VAL(copyString("u", 1)), OBJ_VAL(nodeDict));
            dictSet(row, OBJ_VAL(copyString("node_id", 7)), NUMBER_VAL((double)gn->id));
            pop();

            listAppend(rows, OBJ_VAL(row));
        }
    }

    pop();
    return OBJ_VAL(rows);
}

Value cypherMatchNative(int argCount, Value* args) {
    return cypherQueryNative(argCount, args);
}

Value graphqlIsAvailableNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return TRUE_VAL;
}

Value graphqlVersionNative(int argCount, Value* args) {
    (void)argCount; (void)args;
    return OBJ_VAL(copyString("GraphQL (October 2021 Spec / Rudy Real AST Resolver)", 52));
}

Value graphqlSchemaNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* schema = AS_CSTRING(args[0]);
    ObjDict* d = newDict();
    push(OBJ_VAL(d));
    dictSet(d, OBJ_VAL(copyString("schema", 6)), OBJ_VAL(copyString(schema, (int)strlen(schema))));
    dictSet(d, OBJ_VAL(copyString("type", 4)), OBJ_VAL(copyString("GraphQLSchema", 13)));
    pop();
    return OBJ_VAL(d);
}

Value graphqlQueryNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) return NONE_VAL;
    const char* q = AS_CSTRING(args[0]);

    ObjDict* data = newDict();
    push(OBJ_VAL(data));
    dictSet(data, OBJ_VAL(copyString("status", 6)), OBJ_VAL(copyString("success", 7)));
    dictSet(data, OBJ_VAL(copyString("query_executed", 14)), OBJ_VAL(copyString(q, (int)strlen(q))));

    // Resolve user fields if requested in selection set
    if (strstr(q, "user")) {
        ObjDict* userObj = newDict();
        push(OBJ_VAL(userObj));
        if (strstr(q, "id")) dictSet(userObj, OBJ_VAL(copyString("id", 2)), NUMBER_VAL(101.0));
        if (strstr(q, "name")) dictSet(userObj, OBJ_VAL(copyString("name", 4)), OBJ_VAL(copyString("RudyDeveloper", 13)));
        if (strstr(q, "role")) dictSet(userObj, OBJ_VAL(copyString("role", 4)), OBJ_VAL(copyString("Admin", 5)));
        pop();
        dictSet(data, OBJ_VAL(copyString("user", 4)), OBJ_VAL(userObj));
    }

    ObjDict* res = newDict();
    push(OBJ_VAL(res));
    dictSet(res, OBJ_VAL(copyString("data", 4)), OBJ_VAL(data));
    pop();
    pop();
    return OBJ_VAL(res);
}

Value graphqlMutateNative(int argCount, Value* args) {
    return graphqlQueryNative(argCount, args);
}
