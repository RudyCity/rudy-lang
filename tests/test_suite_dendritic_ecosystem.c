#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testDendriticEcosystemSuite(void) {
    printf("Running Biologically Inspired Dendritic Micro-Neuron Ecosystem Suite (DendriticFFN, Transformer, D-LoRA, Plasticity, .rasm)...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "nn = torch.nn\n"
        "\n"
        "# 1. DendriticFFN Construction & Autograd Execution\n"
        "ffn = nn.DendriticFFN(8, 16, 2, 'silu')\n"
        "assert ffn['type'] == 'DendriticFFN', 'DendriticFFN type matches'\n"
        "assert ffn['d_model'] == 8 and ffn['d_ffn'] == 16, 'DendriticFFN dimensions match'\n"
        "assert ffn['num_dendrites'] == 2, 'DendriticFFN num_dendrites'\n"
        "assert len(ffn['parameters']) > 0, 'DendriticFFN has parameters'\n"
        "\n"
        "x_ffn = torch.randn([2, 8])\n"
        "y_ffn = ffn(x_ffn)\n"
        "assert y_ffn.shape[0] == 2 and y_ffn.shape[1] == 8, 'DendriticFFN output shape [2, 8]'\n"
        "loss_ffn = torch.sum(y_ffn)\n"
        "loss_ffn.backward()\n"
        "assert ffn['w_down'].grad != None, 'DendriticFFN w_down accumulated gradient'\n"
        "\n"
        "# 2. DendriticTransformerBlock with Multihead Attention & Residuals\n"
        "block = nn.DendriticTransformerBlock(8, 2, 16, 2)\n"
        "assert block['type'] == 'DendriticTransformerBlock', 'DendriticTransformerBlock type'\n"
        "assert block['d_model'] == 8 and block['n_heads'] == 2, 'Block parameters match'\n"
        "x_block = torch.randn([2, 8])\n"
        "y_block = block(x_block)\n"
        "assert y_block.shape[0] == 2 and y_block.shape[1] == 8, 'Block output shape [2, 8]'\n"
        "loss_block = torch.sum(y_block)\n"
        "loss_block.backward()\n"
        "\n"
        "# 3. Dendritic-LoRA (D-LoRA) Non-Linear Adapters\n"
        "dlora = nn.DendriticLoRA(8, 8, 4, 2, 2.0)\n"
        "assert dlora['type'] == 'DendriticLoRA', 'DendriticLoRA type matches'\n"
        "assert dlora['rank'] == 4 and dlora['num_dendrites'] == 2, 'D-LoRA geometry'\n"
        "assert dlora['merged'] == False, 'D-LoRA unmerged initial state'\n"
        "x_lora = torch.randn([2, 8])\n"
        "y_lora = dlora(x_lora)\n"
        "assert y_lora.shape[0] == 2 and y_lora.shape[1] == 8, 'D-LoRA output shape [2, 8]'\n"
        "loss_lora = torch.sum(y_lora)\n"
        "loss_lora.backward()\n"
        "assert dlora['w_up'].grad != None, 'D-LoRA w_up gradient accumulated'\n"
        "\n"
        "# 4. Biologically Plausible Local Learning (torch.plasticity)\n"
        "dl_local = nn.DendriticLinear(4, 2, 2, 'silu', True)\n"
        "x_plast = torch.randn([1, 4])\n"
        "w0_before = dl_local['branch_weights'][0].tolist()[0][0]\n"
        "ok_heb = torch.plasticity.hebbian_step(dl_local, x_plast, None, 0.05, 'oja')\n"
        "assert ok_heb == True, 'hebbian_step executed successfully'\n"
        "w0_after = dl_local['branch_weights'][0].tolist()[0][0]\n"
        "assert w0_before != w0_after, 'Hebbian plasticity modified synaptic weight in-place'\n"
        "\n"
        "# 5. STDP (Spike-Timing-Dependent Plasticity)\n"
        "pre_s = torch.tensor([1.0, 0.0, 1.0, 0.0])\n"
        "post_s = torch.tensor([1.0, 0.0])\n"
        "ok_stdp = torch.plasticity.stdp_step(dl_local, pre_s, post_s, 10.0, 0.02)\n"
        "assert ok_stdp == True, 'stdp_step executed successfully'\n"
        "\n"
        "# 6. Dendritic Neural Assembly (.rasm) Export & High-Speed Inference\n"
        "ok_asm = torch.export_dendritic_asm(dl_local, 'build/test_dendritic_model.rasm')\n"
        "assert ok_asm == True, 'export_dendritic_asm succeeded'\n"
        "out_asm = torch.run_dendritic_asm('build/test_dendritic_model.rasm', x_plast)\n"
        "assert out_asm.shape[0] == 1 and out_asm.shape[1] == 2, 'run_dendritic_asm output shape'\n"
        "\n"
        "print('All Dendritic Micro-Neuron Ecosystem assertions passed successfully!')\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testDendriticEcosystemSuite execution!\n");
        assert(false);
    }

    validateObjects("testDendriticEcosystemSuite");
    freeVM();
}
