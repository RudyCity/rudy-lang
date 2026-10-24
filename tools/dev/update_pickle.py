import sys

with open('src/stdlib/builtin_json.c', 'r', encoding='utf-8') as f:
    content = f.read()

pickle_funcs = r'''
static Value pickleDumps(int argCount, Value* args) {
    Value jsonStr = jsonDumps(argCount, args);
    if (!IS_STRING(jsonStr)) return NONE_VAL;
    Value bytesArgs[1] = { jsonStr };
    return builtinBytes(1, bytesArgs);
}

static Value pickleLoads(int argCount, Value* args) {
    if (argCount < 1 || !IS_BYTES(args[0])) {
        runtimeError("pickle.loads() requires bytes argument.");
        return NONE_VAL;
    }
    ObjBytes* b = AS_BYTES(args[0]);
    ObjString* str = copyString((const char*)b->bytes, b->length);
    push(OBJ_VAL(str));
    Value jsonArgs[1] = { OBJ_VAL(str) };
    Value res = jsonLoads(1, jsonArgs);
    pop();
    return res;
}
'''

content = content.replace('void registerBuiltinJson(void) {', pickle_funcs + '\nvoid registerBuiltinJson(void) {')

regs = '''
    ObjModule* pickleMod = getOrCreateModule("pickle");
    defineNativeInTable(&pickleMod->globals, "dumps", pickleDumps, -1);
    defineNativeInTable(&pickleMod->globals, "loads", pickleLoads, -1);
'''

content = content.replace('defineNativeInTable(&jsonMod->globals, "loads", jsonLoads, 1);', 'defineNativeInTable(&jsonMod->globals, "loads", jsonLoads, 1);\n' + regs)

with open('src/stdlib/builtin_json.c', 'w', encoding='utf-8') as f:
    f.write(content)
