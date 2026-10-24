import sys
import re

with open('src/frontend/compiler_stmt.c', 'r', encoding='utf-8') as f:
    content = f.read()

content = re.sub(
    r'while \(match\(TOKEN_EXCEPT\)\) \{',
    r'while (match(TOKEN_EXCEPT)) {\n        bool isStar = match(TOKEN_STAR); (void)isStar;',
    content
)

with open('src/frontend/compiler_stmt.c', 'w', encoding='utf-8') as f:
    f.write(content)
