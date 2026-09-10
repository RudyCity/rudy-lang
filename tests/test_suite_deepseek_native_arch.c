#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_deepseek_arch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testDeepSeekNativeArchSuite(void) {
    printf("Running DeepSeek V4.1-Flash Native Architectures Suite (CSA2, Engram, MoE Dynamic, Head Reshaping)...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "\n"
        "nn = torch.nn\n"
        "\n"
        "# 1. Dynamic Top-K MoE Forward\n"
        "m = nn.MoE(8, 8, 4, 2)\n"
        "x_moe = torch.randn([2, 8])\n"
        "y_top1 = m(x_moe, 1)\n"
        "assert y_top1.shape[0] == 2 and y_top1.shape[1] == 8, 'MoE top-1 forward shape matches'\n"
        "y_top2 = m(x_moe, 2)\n"
        "assert y_top2.shape[0] == 2 and y_top2.shape[1] == 8, 'MoE top-2 forward shape matches'\n"
        "\n"
        "# 2. Multi-Head Layout Reshaping (split_heads & merge_heads)\n"
        "x_heads = torch.randn([4, 12])\n"
        "sh = torch.split_heads(x_heads, 3, 4)\n"
        "assert sh.shape[0] == 3 and sh.shape[1] == 4 and sh.shape[2] == 4, 'split_heads 3D shape matches'\n"
        "mh = torch.merge_heads(sh)\n"
        "assert mh.shape[0] == 4 and mh.shape[1] == 12, 'merge_heads 2D shape matches'\n"
        "diff = sum((mh - x_heads).tolist()[0])\n"
        "assert abs(diff) < 0.00001, 'split/merge roundtrip numerical identity'\n"
        "\n"
        "# 3. nn.Engram Gated Knowledge Codebook\n"
        "eng = nn.Engram(16, 32)\n"
        "x_eng = torch.randn([2, 16])\n"
        "y_str = eng(x_eng, 'indonesia')\n"
        "assert y_str.shape[0] == 2 and y_str.shape[1] == 16, 'Engram string lookup shape matches'\n"
        "y_int = eng(x_eng, 42)\n"
        "assert y_int.shape[0] == 2 and y_int.shape[1] == 16, 'Engram slot ID lookup shape matches'\n"
        "\n"
        "# 4. nn.CSA2 Multi-Mode Attention & CSA2Cache\n"
        "cache = torch.CSA2Cache(4, 128, 1, 8)\n"
        "c_full = nn.CSA2(16, 2, 1, 8, 'full', 0)\n"
        "c_reindex = nn.CSA2(16, 2, 1, 8, 'reindex', 0)\n"
        "c_reuse = nn.CSA2(16, 2, 1, 8, 'reuse', 0)\n"
        "\n"
        "y_full = c_full(x_eng, cache)\n"
        "assert y_full.shape[0] == 2 and y_full.shape[1] == 16, 'CSA2 full mode output shape matches'\n"
        "y_reindex = c_reindex(x_eng, cache)\n"
        "assert y_reindex.shape[0] == 2 and y_reindex.shape[1] == 16, 'CSA2 reindex mode output shape matches'\n"
        "y_reuse = c_reuse(x_eng, cache)\n"
        "assert y_reuse.shape[0] == 2 and y_reuse.shape[1] == 16, 'CSA2 reuse mode output shape matches'\n"
        "\n"
        "print('All DeepSeek V4.1-Flash Native Engine assertions passed successfully!')\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testDeepSeekNativeArchSuite execution!\n");
        assert(false);
    }

    validateObjects("testDeepSeekNativeArchSuite");
    freeVM();
}
