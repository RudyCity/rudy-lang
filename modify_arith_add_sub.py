with open('src/runtime/vm_ops_arith.c', 'r') as f:
    text = f.read()

add_code = """    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 + r2, i1 + i2));
        vm.stackTop--;
        return true;
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {"""

# Replace for add
text = text.replace('bool vmExecuteAdd(void) {', '###ADD_MARKER###')
parts = text.split('###ADD_MARKER###')
parts[1] = parts[1].replace('    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {', add_code, 1)
text = 'bool vmExecuteAdd(void) {'.join(parts)

sub_code = """    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1 - r2, i1 - i2));
        vm.stackTop--;
        return true;
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {"""

text = text.replace('bool vmExecuteSubtract(void) {', '###SUB_MARKER###')
parts = text.split('###SUB_MARKER###')
parts[1] = parts[1].replace('    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {', sub_code, 1)
text = 'bool vmExecuteSubtract(void) {'.join(parts)

with open('src/runtime/vm_ops_arith.c', 'w') as f:
    f.write(text)
