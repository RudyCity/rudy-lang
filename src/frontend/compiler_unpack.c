#include "rudy/frontend/compiler_internal.h"

#define MAX_TARGET_NODES 128
#define MAX_TARGET_CHILDREN 32

typedef struct TargetNode {
    bool isGroup;
    bool isStar;
    Token varName;
    int count;
    struct TargetNode* children[MAX_TARGET_CHILDREN];
} TargetNode;

static TargetNode s_nodePool[MAX_TARGET_NODES];
static int s_nodePoolCount = 0;

static TargetNode* parseTarget(void) {
    if (s_nodePoolCount >= MAX_TARGET_NODES) {
        error("Too many targets in unpacking assignment.");
        return NULL;
    }
    TargetNode* node = &s_nodePool[s_nodePoolCount++];
    node->isGroup = false;
    node->isStar = false;
    node->count = 0;

    bool isStar = match(TOKEN_STAR);

    if (match(TOKEN_LPAREN) || match(TOKEN_LBRACKET)) {
        if (isStar) {
            error("Starred expression cannot be a group target.");
            return NULL;
        }
        bool isParen = (parser.previous.type == TOKEN_LPAREN);
        node->isGroup = true;
        while (!check(TOKEN_EOF) && !check(TOKEN_EQUAL)) {
            if (isParen && check(TOKEN_RPAREN)) break;
            if (!isParen && check(TOKEN_RBRACKET)) break;
            TargetNode* child = parseTarget();
            if (child == NULL) break;
            if (node->count < MAX_TARGET_CHILDREN) {
                node->children[node->count++] = child;
            }
            if (!match(TOKEN_COMMA)) break;
        }
        if (isParen) consume(TOKEN_RPAREN, "Expected ')' after tuple targets.");
        else consume(TOKEN_RBRACKET, "Expected ']' after list targets.");
        return node;
    }

    consume(TOKEN_IDENTIFIER, "Expected variable name in assignment target.");
    node->varName = parser.previous;
    node->isStar = isStar;
    return node;
}

static TargetNode* parseTopLevelTargets(bool* outIsBareTuple) {
    s_nodePoolCount = 0;
    TargetNode* root = &s_nodePool[s_nodePoolCount++];
    root->isGroup = true;
    root->isStar = false;
    root->count = 0;

    if (check(TOKEN_LPAREN) || check(TOKEN_LBRACKET)) {
        *outIsBareTuple = false;
        TargetNode* group = parseTarget();
        return group;
    }

    *outIsBareTuple = true;
    while (!check(TOKEN_EOF) && !check(TOKEN_EQUAL)) {
        TargetNode* child = parseTarget();
        if (child == NULL) break;
        if (root->count < MAX_TARGET_CHILDREN) {
            root->children[root->count++] = child;
        }
        if (!match(TOKEN_COMMA)) break;
    }
    return root;
}

static void emitAssignTarget(TargetNode* node) {
    if (node == NULL) return;
    if (node->isGroup) {
        int starIndex = -1;
        for (int i = 0; i < node->count; i++) {
            if (node->children[i]->isStar) {
                if (starIndex != -1) {
                    error("Multiple starred targets in unpacking assignment.");
                    return;
                }
                starIndex = i;
            }
        }

        if (starIndex != -1) {
            uint8_t before = (uint8_t)starIndex;
            uint8_t after = (uint8_t)(node->count - 1 - starIndex);
            emitBytes(OP_UNPACK_EX, before);
            emitByte(after);
        } else {
            emitBytes(OP_UNPACK, (uint8_t)node->count);
        }

        for (int i = 0; i < node->count; i++) {
            emitAssignTarget(node->children[i]);
        }
    } else {
        int local = resolveLocal(current, &node->varName);
        if (local != -1) {
            if (local <= 7) {
                emitByte((uint8_t)(OP_SET_LOCAL_0 + local));
            } else {
                emitBytes(OP_SET_LOCAL, (uint8_t)local);
            }
        } else {
            int upvalue = resolveUpvalue(current, &node->varName);
            if (upvalue != -1) {
                emitBytes(OP_SET_UPVALUE, (uint8_t)upvalue);
            } else {
                int global = identifierConstant(&node->varName);
                emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, global);
            }
        }
        emitByte(OP_POP);
    }
}

bool isMultiAssignment(void) {
    if (parser.current.type != TOKEN_IDENTIFIER &&
        parser.current.type != TOKEN_LPAREN &&
        parser.current.type != TOKEN_LBRACKET &&
        parser.current.type != TOKEN_STAR) {
        return false;
    }

    Lexer savedLex = lexer;
    Token savedCurr = parser.current;
    Token savedPrev = parser.previous;

    bool hasCommaLhs = false;
    bool hasEqual = false;
    bool hasCommaRhs = false;
    bool hasStarLhs = (parser.current.type == TOKEN_STAR);
    bool inLambda = false;
    bool startsBracket = (parser.current.type == TOKEN_LBRACKET);
    bool startsParen = (parser.current.type == TOKEN_LPAREN);

    int depth = (startsBracket || startsParen) ? 1 : 0;
    Token tok;

    while ((tok = scanToken()).type != TOKEN_EOF &&
           tok.type != TOKEN_NEWLINE &&
           tok.type != TOKEN_COLON &&
           tok.type != TOKEN_SEMICOLON) {
        if (tok.type == TOKEN_LPAREN || tok.type == TOKEN_LBRACKET || tok.type == TOKEN_LBRACE) {
            depth++;
        } else if (tok.type == TOKEN_RPAREN || tok.type == TOKEN_RBRACKET || tok.type == TOKEN_RBRACE) {
            depth--;
        } else if (depth == 0) {
            if (!hasEqual) {
                if (tok.type == TOKEN_COMMA) hasCommaLhs = true;
                if (tok.type == TOKEN_STAR) hasStarLhs = true;
                if (tok.type == TOKEN_EQUAL) {
                    hasEqual = true;
                }
            } else {
                if (tok.type == TOKEN_LAMBDA) inLambda = true;
                else if (tok.type == TOKEN_COMMA && !inLambda) hasCommaRhs = true;
            }
        } else if (depth == 1 && (startsParen || startsBracket) && !hasEqual) {
            if (tok.type == TOKEN_COMMA) hasCommaLhs = true;
            if (tok.type == TOKEN_STAR) hasStarLhs = true;
        }
    }

    lexer = savedLex;
    parser.current = savedCurr;
    parser.previous = savedPrev;

    if (!hasEqual) return false;
    if (startsBracket) return true;
    if (startsParen && (hasCommaLhs || hasCommaRhs || hasStarLhs)) return true;
    if (hasCommaLhs || hasCommaRhs || hasStarLhs) return true;
    return false;
}

void multiAssignment(void) {
    bool isBare = false;
    TargetNode* targetRoot = parseTopLevelTargets(&isBare);

    consume(TOKEN_EQUAL, "Expected '=' in assignment.");

    // Parse RHS expressions
    int rhsCount = 0;
    do {
        expression();
        rhsCount++;
    } while (match(TOKEN_COMMA));

    if (rhsCount > 1) {
        emitBytes(OP_BUILD_LIST, (uint8_t)rhsCount);
    }

    // Special case: x = 1, 2 (RHS tuple packing into a single variable without unpacking)
    if (isBare && targetRoot->count == 1 && !targetRoot->children[0]->isStar && rhsCount > 1) {
        TargetNode* singleTarget = targetRoot->children[0];
        if (!singleTarget->isGroup) {
            int local = resolveLocal(current, &singleTarget->varName);
            if (local != -1) {
                if (local <= 7) emitByte((uint8_t)(OP_SET_LOCAL_0 + local));
                else emitBytes(OP_SET_LOCAL, (uint8_t)local);
            } else {
                int upvalue = resolveUpvalue(current, &singleTarget->varName);
                if (upvalue != -1) {
                    emitBytes(OP_SET_UPVALUE, (uint8_t)upvalue);
                } else {
                    int global = identifierConstant(&singleTarget->varName);
                    emitConstOp(OP_SET_GLOBAL, OP_SET_GLOBAL_16, global);
                }
            }
            emitByte(OP_POP);
            if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
                if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
            }
            return;
        }
    }

    emitAssignTarget(targetRoot);

    if (!check(TOKEN_EOF) && !check(TOKEN_DEDENT)) {
        if (match(TOKEN_SEMICOLON)) {} else { match(TOKEN_NEWLINE); }
    }
}
