#ifndef RUDY_COMPILER_INTERNAL_H
#define RUDY_COMPILER_INTERNAL_H

#include "rudy/frontend/compiler.h"
#include "rudy/frontend/lexer.h"
#include "rudy/core/memory.h"
#include "rudy/core/opcode.h"
#include "rudy/core/table.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include "rudy/core/diagnostic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    Token current;
    Token previous;
    bool hadError;
    bool panicMode;
} Parser;

typedef enum {
    PREC_NONE,
    PREC_ASSIGNMENT, // = += -= *= /= //= %= &= |= ^= <<= >>= :=
    PREC_CONDITIONAL, // a if cond else b
    PREC_OR,         // or
    PREC_AND,        // and
    PREC_NOT,        // not
    PREC_BIT_OR,     // |
    PREC_BIT_XOR,    // ^
    PREC_BIT_AND,    // &
    PREC_EQUALITY,   // == != is is not
    PREC_COMPARISON, // < > <= >= in not in
    PREC_SHIFT,      // << >>
    PREC_TERM,       // + -
    PREC_FACTOR,     // * / // % @
    PREC_UNARY,      // - not ~
    PREC_POWER,      // **
    PREC_CALL,       // . () []
    PREC_PRIMARY
} Precedence;

typedef void (*ParseFn)(bool canAssign);

typedef struct {
    ParseFn prefix;
    ParseFn infix;
    Precedence precedence;
} ParseRule;

typedef struct {
    Token name;
    int depth;
    bool isCaptured;
} Local;

typedef struct {
    uint8_t index;
    bool isLocal;
} Upvalue;

typedef enum {
    TYPE_FUNCTION,
    TYPE_INITIALIZER,
    TYPE_METHOD,
    TYPE_SCRIPT
} FunctionType;

typedef struct Loop {
    int start;
    int scopeDepth;
    int breakJumps[64];
    int breakCount;
    int continueJumps[64];
    int continueCount;
    struct Loop* enclosing;
} Loop;

typedef struct ClassCompiler {
    struct ClassCompiler* enclosing;
    bool hasSuperclass;
    Token name;
    Token methods[64];
    int methodCount;
} ClassCompiler;

typedef struct Compiler {
    struct Compiler* enclosing;
    ObjFunction* function;
    FunctionType type;

    Local locals[UINT8_COUNT];
    int localCount;
    Upvalue upvalues[UINT8_COUNT];
    int scopeDepth;

    Loop* currentLoop;
    ClassCompiler* currentClass;
    uint8_t lastOp;
    bool hasLogicalOp;

    Token explicitGlobals[64];
    int explicitGlobalCount;
    Token explicitNonlocals[64];
    int explicitNonlocalCount;

    int exprStartChunkOffset;
    /* KI-16: chunk offset of the comparison opcode emitted by the
     * current condition expression, or -1. emitConditionJump() may
     * fuse it into a fused jump only while it is still the last
     * byte; a stale or folded-away comparison must never fuse. */
    int lastCmpOffset;
    bool strictPython;
} Compiler;

extern Parser parser;
extern Compiler* current;
extern ClassCompiler* currentClass;

// Core parser & error functions
Chunk* currentChunk(void);
void errorAt(Token* token, const char* message);
void error(const char* message);
void errorAtCurrent(const char* message);
void advance(void);
void consume(TokenType type, const char* message);
bool check(TokenType type);
bool match(TokenType type);

// Bytecode emission
void emitByte(uint8_t byte);
void emitBytes(uint8_t byte1, uint8_t byte2);
/* KI-28 (Task 37): explicit-line emit variants for declaration emits.
 * writeChunk stores one line int per byte, so out-of-order line
 * values are safe; these bypass the parser.previous.line stamp. */
void emitByteAtLine(int line, uint8_t byte);
void emitConstOpAtLine(int line, uint8_t op8, uint8_t op16, int constant);
void emitReturn(void);
int emitJump(uint8_t instruction);
void patchJump(int offset);
void emitLoop(int loopStart);
void emitConstant(Value value);
int makeConstant(Value value);
void emitConstOp(uint8_t op8, uint8_t op16, int constant);

// Scopes & symbol resolution
void initCompiler(Compiler* compiler, FunctionType type);
void beginScope(void);
void endScope(void);
ObjString* compilerInternIdentifier(Token* name);
int identifierConstant(Token* name);
bool identifiersEqual(Token* a, Token* b);
int resolveLocal(Compiler* compiler, Token* name);
int addUpvalue(Compiler* compiler, uint8_t index, bool isLocal);
int resolveUpvalue(Compiler* compiler, Token* name);
void addLocal(Token name);
void declareVariable(Token* name);
void markInitialized(void);
void parseVariable(Token* name, int* arg, bool* isLocal);
uint8_t argumentList(bool* outHasVarargs, bool* outHasKwargs);
void namedVariable(Token name, bool canAssign);

ObjFunction* endCompiler(void);

// Expression parsing
void parsePrecedence(Precedence precedence);
void expression(void);
void variable(bool canAssign);
void grouping(bool canAssign);
void call(bool canAssign);
void listLiteral(bool canAssign);
bool generatorExpressionAhead(void);
void generatorExpression(void);
void generatorExpressionDelimited(TokenType terminator);
void generatorExpressionCollection(TokenType terminator, bool dictElements);
void subscript(bool canAssign);
void dictOrSetLiteral(bool canAssign);
void dot(bool canAssign);
void safeDot(bool canAssign);
void unary(bool canAssign);
void binary(bool canAssign);
void comparison(bool canAssign);
void number(bool canAssign);
void imaginary(bool canAssign);
void string(bool canAssign);
void bytesLiteral(bool canAssign);
void fstring(bool canAssign);
void and_(bool canAssign);
void or_(bool canAssign);
void conditional(bool canAssign);
void nullCoalesce(bool canAssign);
void pipeOp(bool canAssign);
void awaitExpression(bool canAssign);
void literal(bool canAssign);
void lambdaExpression(bool canAssign);
void super_(bool canAssign);
ParseRule* getRule(TokenType type);

// Declarations & statements
void block(void);
void function(FunctionType type);
void method(void);
void classDeclaration(void);
void defDeclaration(void);
void recordDeclaration(void);
void enumDeclaration(void);
void matchStatement(void);
void withStatement(void);
void nonlocalStatement(void);
void asyncWithStatement(void);
void asyncForStatement(void);
void importStatement(void);
void lazyImportStatement(void);
void fromStatement(void);
int parseDottedModuleName(void);
void raiseStatement(void);
void breakStatement(void);
void continueStatement(void);
void returnStatement(void);
void passStatement(void);
void yieldExpression(bool canAssign);
void assertStatement(void);
void delStatement(void);
void globalStatement(void);
void statement(void);
void declaration(void);
bool isMultiAssignment(void);
void multiAssignment(void);
void synchronize(void);
void parseTypeAnnotation(void);
bool parseDefaultLiteral(Value* outVal);
bool inspectConstant(Chunk* chunk, int endOffset, Value* outVal, int* outLen);

#endif // RUDY_COMPILER_INTERNAL_H
