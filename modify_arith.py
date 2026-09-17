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

text = text.replace('bool vmExecuteAdd(void) {', helpers + '\nbool vmExecuteAdd(void) {', 1)

add_code = """    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 + r2, i1 + i2));
        vm.stackTop--;
        return true;
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {"""
text = text.replace('    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {', add_code, 1)

sub_code = """    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 - r2, i1 - i2));
        vm.stackTop--;
        return true;
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {"""
text = text.replace('    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {', sub_code, 1) # This replaces the first occurrence after Add, which should be in Subtract if I do it iteratively, wait.

# Actually let's do a more robust replacement.
