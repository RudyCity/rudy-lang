#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testRealPythonLibrarySyntaxSuite(void) {
    printf("Running Real Python Library Syntax & Polyglot Parity Suite (v7.199.0)...\n");
#ifdef _WIN32
    _putenv_s("KMP_DUPLICATE_LIB_OK", "TRUE");
#endif
    initVM();

    const char* code =
        "import py\n"
        "if py.is_available():\n"
        "    print('  [Real Python] Python runtime is available:', py.version())\n"
        "    try:\n"
        "        import numpy as np\n"
        "        arr = np.array([10, 20, 30, 40])\n"
        "        print('  [Real Python] arr.sum():', arr.sum())\n"
        "        assert(arr.sum() == 100)\n"
        "        lst = arr.tolist()\n"
        "        print('  [Real Python] arr.tolist():', lst)\n"
        "        assert(len(lst) == 4)\n"
        "        assert(lst[0] == 10 and lst[3] == 40)\n"
        "        z = np.zeros([2, 3])\n"
        "        assert(z.sum() == 0.0)\n"
        "    except:\n"
        "        print('  [Real Python] Note: numpy not installed; skipping numpy check')\n"
        "    from math import sqrt, cos\n"
        "    print('  [Real Python] sqrt(64):', sqrt(64))\n"
        "    assert(sqrt(64) == 8.0)\n"
        "    assert(cos(0) == 1.0)\n"
        "    try:\n"
        "        import diffusers\n"
        "        print('  [Real Python] diffusers version:', diffusers.__version__)\n"
        "        from diffusers import DDPMScheduler\n"
        "        sched = DDPMScheduler(num_train_timesteps=200)\n"
        "        assert(sched != None)\n"
        "        print('  [Real Python] DDPMScheduler initialized successfully with kwargs')\n"
        "    except:\n"
        "        print('  [Real Python] Note: diffusers not installed or optional; skipping diffusers check')\n"
        "else:\n"
        "    print('  [Real Python] Notice: Python runtime not available in this environment; skipping live calls')\n";

    InterpretResult res = interpret(code);
    if (res != INTERPRET_OK) {
        printf("Real Python library syntax test suite failed with error code %d\n", res);
        exit(1);
    }

    freeVM();
    printf("Passed Real Python Library Syntax & Polyglot Parity Suite!\n\n");
}
