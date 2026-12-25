#ifndef RUDY_DIAGNOSTIC_H
#define RUDY_DIAGNOSTIC_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"
#include <stdio.h>
#include <stdbool.h>

typedef enum {
    DIAG_FORMAT_RICH,   /* Default: Rust/Clang-style visual line snippets, carets, AI remediation */
    DIAG_FORMAT_AI,     /* Rich format + embedded machine-readable JSON block */
    DIAG_FORMAT_JSON,   /* Raw JSON object to stderr */
    DIAG_FORMAT_PLAIN   /* Minimal plain line/col error message */
} DiagnosticFormat;

typedef enum {
    DIAG_CAT_SYNTAX,
    DIAG_CAT_NAME,
    DIAG_CAT_ATTRIBUTE,
    DIAG_CAT_TYPE,
    DIAG_CAT_ARGUMENT,
    DIAG_CAT_INDEX,
    DIAG_CAT_KEY,
    DIAG_CAT_ZERO_DIVISION,
    DIAG_CAT_VALUE,
    DIAG_CAT_IMPORT,
    DIAG_CAT_ASSERT,
    DIAG_CAT_RUNTIME,
    DIAG_CAT_INDENTATION,
    DIAG_CAT_UNBOUND_LOCAL,
    DIAG_CAT_RECURSION
} DiagnosticCategory;

/* Lifecycle & Configuration */
void diagnosticInit(void);
void diagnosticSetFormat(DiagnosticFormat format);
DiagnosticFormat diagnosticGetFormat(void);
bool diagnosticSetFormatByName(const char* name);

/* Active Source Context */
void diagnosticSetCurrentFile(const char* file);
const char* diagnosticGetCurrentFile(void);
void diagnosticSetCurrentSource(const char* source);
const char* diagnosticGetCurrentSource(void);

/* Classification & Taxonomy */
DiagnosticCategory diagnosticClassify(const char* rawMsg);
const char* diagnosticCategoryName(DiagnosticCategory cat);
const char* diagnosticCategoryCode(DiagnosticCategory cat);

/* Fuzzy Matching & Suggestions (Levenshtein Distance) */
int diagnosticLevenshtein(const char* s1, const char* s2);
const char* diagnosticFindBestMatch(const char* target, const char** candidates, int count, int maxDist);
char* diagnosticSuggestGlobal(const char* target);
char* diagnosticSuggestProperty(Value receiver, const char* target);
char* diagnosticSuggestDictKey(ObjDict* dict, const char* target);

/* Diagnostic Emission */
void diagnosticReportCompileError(const char* file, int line, int col, const char* tokenStr, int tokenLen, const char* rawMsg);
void diagnosticReportRuntimeError(const char* rawMsg, Value exVal);

/* P3-3 (Task 36): compile-error collector for the tooling servers.
 * While active, diagnosticReportCompileError captures structured
 * (line, col, message) tuples instead of rendering to stderr. Not
 * reentrant; one capture window at a time. */
void diagnosticCollectorBegin(void);
void diagnosticCollectorEnd(void);
int  diagnosticCollectorCount(void);
bool diagnosticCollectorGet(int index, int* line, int* col,
                            char* msgBuf, size_t msgCap);

#endif /* RUDY_DIAGNOSTIC_H */
