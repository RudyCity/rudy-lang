import sys

with open('src/stdlib/builtin_json.c', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace('static Value pickleDumps(int argCount, Value* args) {', 
'''extern Value builtinBytes(int argCount, Value* args);
static Value pickleDumps(int argCount, Value* args) {''')

with open('src/stdlib/builtin_json.c', 'w', encoding='utf-8') as f:
    f.write(content)
