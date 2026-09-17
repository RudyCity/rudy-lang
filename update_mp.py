import sys

with open('src/stdlib/builtin_concurrency.c', 'r', encoding='utf-8') as f:
    content = f.read()

regs = '''
    ObjModule* mpMod = getOrCreateModule("multiprocessing");
    defineNativeInTable(&mpMod->globals, "Process", threadingThreadNative, -1);
    defineNativeInTable(&mpMod->globals, "Lock", threadingLockNative, 0);
'''

content = content.replace('void registerBuiltinConcurrency(void) {', 'void registerBuiltinConcurrency(void) {\n' + regs)

with open('src/stdlib/builtin_concurrency.c', 'w', encoding='utf-8') as f:
    f.write(content)
