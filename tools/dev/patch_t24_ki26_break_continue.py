#!/usr/bin/env python3
"""T24 / KI-26 (doctor suite hang): break/continue outside a loop must consume
the offending token so the parser always makes forward progress.

Root cause (proven by fuzz/differential/out/t23_dd.rdy hang, 6.8M identical
error prints in rudy_test suite 179 testDoctorDiagnostics):
  statement() dispatches via check(TOKEN_CONTINUE) -> continueStatement();
  when current->currentLoop == NULL it calls error() and returns WITHOUT
  consuming the token. declaration() then runs synchronize(), but its guard
  `if (parser.previous.type == TOKEN_NEWLINE || TOKEN_DEDENT) return;`
  fires immediately (previous is still the leading DEDENT), so nothing
  advances and statement() re-dispatches the same CONTINUE token forever -
  printing one diagnostic per cycle (panicMode is cleared each round).

Fix: advance() past the stray token in both break/continue error paths;
declaration()'s synchronize() then swallows the remainder of the line.
Idempotent; aborts without writing on anchor mismatch."""
import sys

PATH = "src/frontend/compiler_stmt_control.c"

OLD_BREAK = (
    "void breakStatement(void) {\n"
    "    if (current->currentLoop == NULL) {\n"
    "        error(\"Can't use 'break' outside of a loop.\");\n"
    "        return;\n"
    "    }\n"
)
NEW_BREAK = (
    "void breakStatement(void) {\n"
    "    if (current->currentLoop == NULL) {\n"
    "        error(\"Can't use 'break' outside of a loop.\");\n"
    "        advance(); /* consume stray token: keep the parser moving (KI-26) */\n"
    "        return;\n"
    "    }\n"
)
OLD_CONT = (
    "void continueStatement(void) {\n"
    "    if (current->currentLoop == NULL) {\n"
    "        error(\"Can't use 'continue' outside of a loop.\");\n"
    "        return;\n"
    "    }\n"
)
NEW_CONT = (
    "void continueStatement(void) {\n"
    "    if (current->currentLoop == NULL) {\n"
    "        error(\"Can't use 'continue' outside of a loop.\");\n"
    "        advance(); /* consume stray token: keep the parser moving (KI-26) */\n"
    "        return;\n"
    "    }\n"
)

src = open(PATH, "r", encoding="utf-8", newline="").read()
changed = 0
for old, new, tag in ((OLD_BREAK, NEW_BREAK, "break"), (OLD_CONT, NEW_CONT, "continue")):
    if new in src:
        print(f"[skip] {tag} already patched")
        continue
    n = src.count(old)
    if n != 1:
        print(f"ABORT: {tag} anchor found {n}x (expected 1)")
        sys.exit(1)
    src = src.replace(old, new)
    changed += 1
    print(f"[ok] {tag} error path now consumes token")
if changed:
    open(PATH, "w", encoding="utf-8", newline="").write(src)
print("done")
