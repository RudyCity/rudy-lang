with open('src/core/object_core.c', 'r') as f:
    text = f.read()

alloc = """ObjComplex* allocateComplex(double real, double imag) {
    ObjComplex* obj = ALLOCATE_OBJ(ObjComplex, OBJ_COMPLEX);
    obj->real = real;
    obj->imag = imag;
    return obj;
}

ObjList* newList(void) {"""
text = text.replace('ObjList* newList(void) {', alloc, 1)

with open('src/core/object_core.c', 'w') as f:
    f.write(text)

with open('src/core/memory.c', 'r') as f:
    mem = f.read()

mem = mem.replace('        case OBJ_BYTEARRAY:', '        case OBJ_BYTEARRAY:\n        case OBJ_COMPLEX:')
free_case = """        case OBJ_COMPLEX: {
            FREE(ObjComplex, object);
            break;
        }
        case OBJ_STRING: {"""
mem = mem.replace('        case OBJ_STRING: {', free_case, 1)

with open('src/core/memory.c', 'w') as f:
    f.write(mem)
