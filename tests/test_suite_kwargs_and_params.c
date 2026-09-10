#include "rudy/common.h"
#include "rudy/frontend/compiler.h"
#include "rudy/core/memory.h"
#include "rudy/runtime/vm.h"
#include "rudy/tooling/cli.h"
#include "test_suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void testKwargsAndLargeParamClassSuite(void) {
    printf("Running Kwargs, Large Parameter Classes & Unpacking Test Suite...\n");

    const char* code =
        "# 1. Large parameter class (> 16 params, 25 params with defaults)\n"
        "class ModelConfigHuge:\n"
        "    def __init__(self, p1=1, p2=2, p3=3, p4=4, p5=5, p6=6, p7=7, p8=8, p9=9, p10=10,\n"
        "                 p11=11, p12=12, p13=13, p14=14, p15=15, p16=16, p17=17, p18=18, p19=19, p20=20,\n"
        "                 p21=21, p22=22, p23=23, p24=24, top_k=25):\n"
        "        self.p1 = p1\n"
        "        self.p18 = p18\n"
        "        self.top_k = top_k\n"
        "\n"
        "h1 = ModelConfigHuge()\n"
        "if h1.p1 != 1 or h1.p18 != 18 or h1.top_k != 25:\n"
        "    raise 'FAIL: ModelConfigHuge default args'\n"
        "\n"
        "h2 = ModelConfigHuge(top_k=99, p18=77)\n"
        "if h2.p1 != 1 or h2.p18 != 77 or h2.top_k != 99:\n"
        "    raise 'FAIL: ModelConfigHuge keyword args'\n"
        "\n"
        "# 2. Class with kwargs in __init__ called from another class __init__\n"
        "class InnerConfig:\n"
        "    def __init__(self, dim=256, top_k=50, **kwargs):\n"
        "        self.dim = dim\n"
        "        self.top_k = top_k\n"
        "        self.kwargs = kwargs\n"
        "\n"
        "class OuterConfig:\n"
        "    def __init__(self, model=None):\n"
        "        if model is None:\n"
        "            self.model = InnerConfig(top_k=10, custom_flag='active')\n"
        "        else:\n"
        "            self.model = model\n"
        "\n"
        "cfg = OuterConfig()\n"
        "if cfg.model.dim != 256 or cfg.model.top_k != 10 or cfg.model.kwargs.get('custom_flag') != 'active':\n"
        "    raise 'FAIL: InnerConfig kwargs called inside OuterConfig'\n"
        "\n"
        "# 3. Factory function returning class with kwargs\n"
        "def make_model(**kwargs):\n"
        "    return InnerConfig(**kwargs)\n"
        "\n"
        "fm = make_model(dim=512, top_k=5, extra=123)\n"
        "if fm.dim != 512 or fm.top_k != 5 or fm.kwargs.get('extra') != 123:\n"
        "    raise 'FAIL: make_model factory with kwargs'\n"
        "\n"
        "# 4. Mixed explicit kwargs and **kwargs unpacking\n"
        "def mixed_fn(a=1, b=2, c=3):\n"
        "    return a + b + c\n"
        "\n"
        "kw_part = {'c': 30}\n"
        "res_mix1 = mixed_fn(a=10, **kw_part)\n"
        "if res_mix1 != 42:\n"
        "    raise 'FAIL: mixed_fn(a=10, **kw_part)'\n"
        "\n"
        "res_mix2 = mixed_fn(**kw_part, a=100)\n"
        "if res_mix2 != 132:\n"
        "    raise 'FAIL: mixed_fn(**kw_part, a=100)'\n"
        "\n"
        "# 5. Multiple values for same argument raises TypeError\n"
        "caught_dup = False\n"
        "try:\n"
        "    mixed_fn(1, a=2)\n"
        "except Exception as e:\n"
        "    caught_dup = True\n"
        "if not caught_dup:\n"
        "    raise 'FAIL: duplicate argument did not raise exception'\n";

    initVM();
    InterpretResult res = interpret(code);
    freeVM();

    if (res != INTERPRET_OK) {
        fprintf(stderr, "testKwargsAndLargeParamClassSuite failed with status %d\n", res);
        exit(1);
    }

    printf("Kwargs, Large Parameter Classes & Unpacking Test Suite: ALL PASSED\n");
    printf("Passed!\n");
}
