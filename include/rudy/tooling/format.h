#ifndef RUDY_FORMAT_H
#define RUDY_FORMAT_H

#include "rudy/common.h"

/*
 * rudyFormat - format a Rudy source string to canonical style.
 *
 * Input:
 *   source   - NUL-terminated Rudy source code. Not modified.
 *
 * Output:
 *   A newly-allocated, NUL-terminated string containing the
 *   formatted source. The caller is responsible for freeing it
 *   with free().
 *
 * On error (lex failure, OOM):
 *   Returns NULL. The caller should print a message and exit
 *   with a non-zero status.
 *
 * The formatter is IDEMPOTENT: rudyFormat(rudyFormat(x)) is
 * byte-identical to rudyFormat(x). This is a hard requirement
 * enforced by the test suite.
 *
 * Style:
 *   - 4 spaces per indent level (no tabs)
 *   - One space around binary operators
 *   - One space after commas
 *   - No trailing whitespace
 *   - One blank line between top-level definitions
 *   - 100-character soft cap (long lines are left as-is)
 *
 * The formatter uses the Rudy lexer (initLexer + scanToken)
 * to tokenize the input, then re-emits the tokens with
 * canonical whitespace. It does NOT execute the program and
 * does NOT require valid code in the sense of a full parse -
 * it just needs the lexer to succeed.
 */
char* rudyFormat(const char* source);

#endif // RUDY_FORMAT_H
