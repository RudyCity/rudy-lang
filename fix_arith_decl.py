with open('src/runtime/vm_ops_arith.c', 'r') as f:
    text = f.read()

decls = """static bool isNumberOrComplex(Value v);
static void getComplex(Value v, double* r, double* i);
"""

text = text.replace('#include "rudy/runtime/vm_ops_arith.h"\n#include "rudy/runtime/vm.h"', '#include "rudy/runtime/vm_ops_arith.h"\n#include "rudy/runtime/vm.h"\n' + decls)

with open('src/runtime/vm_ops_arith.c', 'w') as f:
    f.write(text)
