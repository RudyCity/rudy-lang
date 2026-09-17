with open('src/runtime/vm_ops_arith.c', 'r') as f:
    text = f.read()

helpers = """static bool isNumberOrComplex(Value v) {
    return IS_NUMBER(v) || IS_COMPLEX(v);
}
static void getComplex(Value v, double* r, double* i) {
    if (IS_COMPLEX(v)) {
        ObjComplex* c = AS_COMPLEX(v);
        *r = c->real;
        *i = c->imag;
    } else {
        *r = AS_NUMBER(v);
        *i = 0.0;
    }
}
"""

text = text.replace('bool vmExecuteAdd(void) {', helpers + 'bool vmExecuteAdd(void) {')

with open('src/runtime/vm_ops_arith.c', 'w') as f:
    f.write(text)
