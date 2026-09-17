with open('src/runtime/vm_ops_arith.c', 'r') as f:
    text = f.read()

decls = """static bool isNumberOrComplex(Value v);
static void getComplex(Value v, double* r, double* i);
"""

text = text.replace('#include "rudy/runtime/vm_internal.h"', '#include "rudy/runtime/vm_internal.h"\n' + decls)

with open('src/runtime/vm_ops_arith.c', 'w') as f:
    f.write(text)
