import re

# 1. Update compiler_rules.c
with open('src/frontend/compiler_rules.c', 'r') as f:
    rules = f.read()
rules = rules.replace('[TOKEN_YIELD]         = {NULL,     NULL,   PREC_NONE},', '[TOKEN_YIELD]         = {yieldExpression, NULL, PREC_NONE},')
with open('src/frontend/compiler_rules.c', 'w') as f:
    f.write(rules)

# 2. Update compiler_stmt_control.c (remove yieldStatement)
with open('src/frontend/compiler_stmt_control.c', 'r') as f:
    stmt = f.read()

# Remove yieldStatement entirely
start_idx = stmt.find('void yieldStatement(void) {')
end_idx = stmt.find('void raiseStatement(void) {')
if start_idx != -1 and end_idx != -1:
    stmt = stmt[:start_idx] + stmt[end_idx:]

with open('src/frontend/compiler_stmt_control.c', 'w') as f:
    f.write(stmt)

# 3. Update compiler_stmt.c (remove yieldStatement from statement switch)
with open('src/frontend/compiler_stmt.c', 'r') as f:
    stmt2 = f.read()
stmt2 = stmt2.replace('    } else if (check(TOKEN_YIELD)) {\n        yieldStatement();\n', '')
with open('src/frontend/compiler_stmt.c', 'w') as f:
    f.write(stmt2)

# 4. Update compiler_internal.h
with open('include/rudy/frontend/compiler_internal.h', 'r') as f:
    hdr = f.read()
hdr = hdr.replace('void yieldStatement(void);', 'void yieldExpression(bool canAssign);')
with open('include/rudy/frontend/compiler_internal.h', 'w') as f:
    f.write(hdr)

print("Yield statement removed and rules updated.")
