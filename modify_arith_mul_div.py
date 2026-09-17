with open('src/runtime/vm_ops_arith.c', 'r') as f:
    text = f.read()

mul_code = """    } else if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1*r2 - i1*i2, r1*i2 + i1*r2));
        vm.stackTop--;
        return true;
    } else if (IS_NUMBER(a) && IS_NUMBER(b)) {"""

# Replace for multiply (the 3rd occurrence of `IS_NUMBER(a) && IS_NUMBER(b)` in the file is likely Mul, let's just use string replace with surrounding context)
text = text.replace('bool vmExecuteMultiply(void) {\n    Value b = vm.stackTop[-1];\n    Value a = vm.stackTop[-2];', 'bool vmExecuteMultiply(void) {\n    Value b = vm.stackTop[-1];\n    Value a = vm.stackTop[-2];\n\n    if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {\n        double r1, i1, r2, i2;\n        getComplex(a, &r1, &i1);\n        getComplex(b, &r2, &i2);\n        vm.stackTop[-2] = OBJ_VAL(allocateComplex(r1*r2 - i1*i2, r1*i2 + i1*r2));\n        vm.stackTop--;\n        return true;\n    }')

div_code = """bool vmExecuteDivide(void) {
    Value b = vm.stackTop[-1];
    Value a = vm.stackTop[-2];

    if ((IS_COMPLEX(a) && isNumberOrComplex(b)) || (isNumberOrComplex(a) && IS_COMPLEX(b))) {
        double r1, i1, r2, i2;
        getComplex(a, &r1, &i1);
        getComplex(b, &r2, &i2);
        double denom = r2*r2 + i2*i2;
        if (denom == 0.0) {
            runtimeError("ZeroDivisionError: complex division by zero");
            return false;
        }
        vm.stackTop[-2] = OBJ_VAL(allocateComplex((r1*r2 + i1*i2)/denom, (i1*r2 - r1*i2)/denom));
        vm.stackTop--;
        return true;
    }"""
text = text.replace('bool vmExecuteDivide(void) {\n    Value b = vm.stackTop[-1];\n    Value a = vm.stackTop[-2];', div_code)

with open('src/runtime/vm_ops_arith.c', 'w') as f:
    f.write(text)
