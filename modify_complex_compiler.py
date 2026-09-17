with open('src/frontend/compiler_expr.c', 'r') as f:
    text = f.read()

imaginary = """void imaginary(bool canAssign) {
    (void)canAssign;
    double value = strtod(parser.previous.start, NULL);
    emitConstant(OBJ_VAL(allocateComplex(0.0, value)));
}

"""
text = text.replace('void string(bool canAssign) {', imaginary + 'void string(bool canAssign) {', 1)

with open('src/frontend/compiler_expr.c', 'w') as f:
    f.write(text)

with open('include/rudy/frontend/compiler_internal.h', 'r') as f:
    text = f.read()

text = text.replace('void number(bool canAssign);', 'void number(bool canAssign);\nvoid imaginary(bool canAssign);')

with open('include/rudy/frontend/compiler_internal.h', 'w') as f:
    f.write(text)

with open('src/frontend/compiler_rules.c', 'r') as f:
    text = f.read()

text = text.replace('    [TOKEN_FLOAT]         = {number,   NULL,   PREC_NONE},', '    [TOKEN_FLOAT]         = {number,   NULL,   PREC_NONE},\n    [TOKEN_IMAGINARY]     = {imaginary, NULL, PREC_NONE},')

with open('src/frontend/compiler_rules.c', 'w') as f:
    f.write(text)
