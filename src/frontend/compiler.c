#include "rudy/frontend/compiler_internal.h"
#include <string.h>

static bool s_strictPythonMode = false;

void compilerSetStrictPython(bool strict) {
    s_strictPythonMode = strict;
}

bool compilerGetStrictPython(void) {
    return s_strictPythonMode;
}

static bool isPythonFileContext(void) {
    const char* file = diagnosticGetCurrentFile();
    if (file == NULL) return false;
    size_t len = strlen(file);
    return (len >= 3 && strcmp(file + len - 3, ".py") == 0);
}

ObjFunction* compile(const char* source) {
    initLexer(source);
    Compiler compiler;
    initCompiler(&compiler, TYPE_SCRIPT);
    compiler.strictPython = s_strictPythonMode || isPythonFileContext();
    compiler.function->isPythonDialect = compiler.strictPython;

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

ObjFunction* compileStrictPython(const char* source) {
    bool prev = s_strictPythonMode;
    s_strictPythonMode = true;
    ObjFunction* fn = compile(source);
    s_strictPythonMode = prev;
    return fn;
}

ObjFunction* compileExpression(const char* source) {
    initLexer(source);
    Compiler compiler;
    initCompiler(&compiler, TYPE_SCRIPT);
    compiler.strictPython = s_strictPythonMode || isPythonFileContext();
    compiler.function->isPythonDialect = compiler.strictPython;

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
