with open('src/core/value.c', 'r') as f:
    text = f.read()

eq = """            if (objA->type == OBJ_COMPLEX) {
                ObjComplex* cA = (ObjComplex*)objA;
                ObjComplex* cB = (ObjComplex*)objB;
                return cA->real == cB->real && cA->imag == cB->imag;
            }
            if (objA->type == OBJ_LIST) {"""
text = text.replace('            if (objA->type == OBJ_LIST) {', eq, 1)

truthy = """            if (obj->type == OBJ_COMPLEX) {
                ObjComplex* c = (ObjComplex*)obj;
                return c->real != 0.0 || c->imag != 0.0;
            }
            if (obj->type == OBJ_LIST) {"""
text = text.replace('            if (obj->type == OBJ_LIST) {', truthy, 1)

with open('src/core/value.c', 'w') as f:
    f.write(text)

with open('src/core/object_core.c', 'r') as f:
    text = f.read()

hash_code = """    if (obj->type == OBJ_COMPLEX) {
        ObjComplex* c = (ObjComplex*)obj;
        // Simple hash combination
        uint32_t hr = hashValue(NUMBER_VAL(c->real));
        uint32_t hi = hashValue(NUMBER_VAL(c->imag));
        return hr ^ (hi * 16777619u);
    }
    if (obj->type == OBJ_BYTEARRAY) {"""
text = text.replace('    if (obj->type == OBJ_BYTEARRAY) {', hash_code, 1)

with open('src/core/object_core.c', 'w') as f:
    f.write(text)
