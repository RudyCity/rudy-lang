import sys

with open('include/rudy/core/exceptions.h', 'r', encoding='utf-8') as f:
    content = f.read()

if 'exExceptionGroup' not in content:
    content = content.replace(
        'extern ObjClass* exBaseException;',
        'extern ObjClass* exBaseException;\nextern ObjClass* exExceptionGroup;'
    )

with open('include/rudy/core/exceptions.h', 'w', encoding='utf-8') as f:
    f.write(content)
