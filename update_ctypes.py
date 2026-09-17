import sys

with open('src/stdlib/builtin_ffi.c', 'r', encoding='utf-8') as f:
    content = f.read()

regs = '''
    ObjModule* ctypesMod = getOrCreateModule("ctypes");
    defineNativeInTable(&ctypesMod->globals, "CDLL", ffiOpenNative, 1);
'''

content = content.replace('void registerBuiltinFfi(void) {', 'void registerBuiltinFfi(void) {\n' + regs)

with open('src/stdlib/builtin_ffi.c', 'w', encoding='utf-8') as f:
    f.write(content)
