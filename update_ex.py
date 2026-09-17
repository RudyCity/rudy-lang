import sys

with open('src/core/exceptions.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Add ExceptionGroup
if 'ExceptionGroup' not in content:
    content = content.replace(
        'ObjClass* exBaseException;',
        'ObjClass* exBaseException;\nObjClass* exExceptionGroup;'
    )
    content = content.replace(
        'exBaseException = createExClass("BaseException", NULL);',
        'exBaseException = createExClass("BaseException", NULL);\n    exExceptionGroup = createExClass("ExceptionGroup", exBaseException);'
    )

with open('src/core/exceptions.c', 'w', encoding='utf-8') as f:
    f.write(content)
