import sys

with open('src/stdlib/builtin_core.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace typeName(target) with AS_CSTRING(builtinType(1, &target))
content = content.replace(
    'printf("Help on object of type %s\\n", typeName(target));',
    'Value typeVal = builtinType(1, &target);\n        printf("Help on object of type %s\\n", AS_CSTRING(typeVal));'
)

with open('src/stdlib/builtin_core.c', 'w', encoding='utf-8') as f:
    f.write(content)
