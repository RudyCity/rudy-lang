#include "rudy/frontend/compiler_internal.h"

ObjFunction* compile(const char* source) {
    initLexer(source);
    Compiler compiler;
    initCompiler(&compiler, TYPE_SCRIPT);

    parser.hadError = false;
    parser.panicMode = false;

    advance();

    while (!match(TOKEN_EOF)) {
        while (match(TOKEN_SEMICOLON) || match(TOKEN_NEWLINE));
        if (check(TOKEN_EOF)) break;
        if (check(TOKEN_DEDENT)) {
            errorAtCurrent("Unexpected dedent.");
            advance();
            continue;
        }
        declaration();
        while (match(TOKEN_SEMICOLON) || match(TOKEN_NEWLINE));
    }

    ObjFunction* function = endCompiler();
    return parser.hadError ? NULL : function;
}

ObjFunction* compileExpression(const char* source) {
    initLexer(source);
    Compiler compiler;
    initCompiler(&compiler, TYPE_SCRIPT);

    parser.hadError = false;
    parser.panicMode = false;

    advance();
    expression();
    consume(TOKEN_EOF, "Expected end of expression in eval().");
    
    emitByte(OP_RETURN);
    
    ObjFunction* function = endCompiler();
    return parser.hadError ? NULL : function;
}

void markCompilerRoots(void) {
    Compiler* compiler = current;
    while (compiler != NULL) {
        markObject((Obj*)compiler->function);
        compiler = compiler->enclosing;
    }
}
