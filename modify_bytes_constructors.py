with open('src/stdlib/builtin_core.c', 'r') as f:
    text = f.read()

import re

# For bytes()
bytes_repl = """    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->length));
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        return OBJ_VAL(allocateBytes(src->bytes, src->count));
    } else if (IS_LIST(arg)) {"""

# Find builtinBytes and replace IS_LIST
start = text.find('Value builtinBytes')
end = text.find('Value builtinComplex')
bytes_func = text[start:end]
bytes_func = bytes_func.replace('    } else if (IS_LIST(arg)) {', bytes_repl)
text = text[:start] + bytes_func + text[end:]

# For bytearray()
ba_repl = """    } else if (IS_BYTES(arg)) {
        ObjBytes* src = AS_BYTES(arg);
        ObjByteArray* ba = allocateByteArray(src->length);
        ba->count = src->length;
        if (src->length > 0) memcpy(ba->bytes, src->bytes, src->length);
        return OBJ_VAL(ba);
    } else if (IS_BYTEARRAY(arg)) {
        ObjByteArray* src = AS_BYTEARRAY(arg);
        ObjByteArray* ba = allocateByteArray(src->count);
        ba->count = src->count;
        if (src->count > 0) memcpy(ba->bytes, src->bytes, src->count);
        return OBJ_VAL(ba);
    } else if (IS_LIST(arg)) {"""

start = text.find('Value builtinByteArray')
end = text.find('Value builtinList')
ba_func = text[start:end]
ba_func = ba_func.replace('    } else if (IS_LIST(arg)) {', ba_repl)
text = text[:start] + ba_func + text[end:]

with open('src/stdlib/builtin_core.c', 'w') as f:
    f.write(text)
