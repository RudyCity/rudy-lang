// include/rudy/semantic_ast_embed.h
// Rudy AI Semantic Codebase AST Embedding & Relationship Mapping Subsystem
#ifndef RUDY_SEMANTIC_AST_EMBED_H
#define RUDY_SEMANTIC_AST_EMBED_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/ai/vectordb.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AST_EMBED_DIM 64

typedef enum {
    AST_ENTITY_ROUTE_HANDLER,     // Backend route handler (@server.route)
    AST_ENTITY_CLIENT_FETCH,       // Frontend client fetch call (fetch('/api/...'))
    AST_ENTITY_FORM_ACTION,        // Form submission (<form action='/api/...'>)
    AST_ENTITY_DATA_MODEL,         // ORM / database entity model
    AST_ENTITY_SECURITY_GUARD,     // Auth / security guard (@guard)
    AST_ENTITY_FUNCTION            // General function or component
} AstEntityType;

typedef struct {
    char id[64];
    AstEntityType type;
    char name[128];
    char path[128];
    char method[16];
    char filePath[256];
    int line;
    char signature[256];
    char bodyFields[256];
    float embedding[AST_EMBED_DIM];
} AstEntity;

typedef struct {
    AstEntity* entities;
    int count;
    int capacity;
    VectorCollection* vectorCol;
} AstEmbedIndex;

// C API Core Functions
AstEmbedIndex* astEmbedIndexCreate(void);
void astEmbedIndexFree(AstEmbedIndex* idx);
void astEmbedComputeVector(const AstEntity* ent, float* outVec, int dim);
int astEmbedScanDirectory(AstEmbedIndex* idx, const char* dirPath);
Value astEmbedSearch(AstEmbedIndex* idx, const char* query, int topK);
Value astEmbedCorrelate(AstEmbedIndex* idx);

// Builtin Rudy Language Module: ast_embed
Value astEmbedScanNative(int argCount, Value* args);
Value astEmbedSearchNative(int argCount, Value* args);
Value astEmbedCorrelateNative(int argCount, Value* args);
Value astEmbedVersionNative(int argCount, Value* args);

void registerBuiltinSemanticAstEmbed(void);

// CLI Command handler
int handleEmbedCommand(int argc, const char* argv[]);

#ifdef __cplusplus
}
#endif

#endif // RUDY_SEMANTIC_AST_EMBED_H
