#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_dendritic_arch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testDendriticArchSuite(void) {
    printf("Running Biologically Inspired Dendritic Micro-Neuron Architecture Suite (DendriticLinear, MicroNeuronLayer, XOR)...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "\n"
        "nn = torch.nn\n"
        "\n"
        "# 1. Layer Construction & Parameter Verification\n"
        "dl = nn.DendriticLinear(4, 2, 3, 'silu', True)\n"
        "assert dl['type'] == 'DendriticLinear', 'DendriticLinear type matches'\n"
        "assert dl['in_features'] == 4 and dl['out_features'] == 2, 'feature dimensions match'\n"
        "assert dl['num_dendrites'] == 3, 'num_dendrites matches'\n"
        "assert len(dl['branch_weights']) == 3, '3 dendritic branch weights'\n"
        "assert dl['branch_weights'][0].shape[0] == 4 and dl['branch_weights'][0].shape[1] == 2, 'W_k shape matches [4, 2]'\n"
        "assert len(dl['soma_weights']) == 3, '3 soma modulation weights'\n"
        "assert dl['soma_weights'][0].shape[0] == 1 and dl['soma_weights'][0].shape[1] == 2, 'alpha_k shape matches [1, 2]'\n"
        "assert len(dl['parameters']) == 10, 'parameters list: 3 W + 3 b_branch + 3 alpha + 1 b_soma'\n"
        "\n"
        "mn = nn.MicroNeuronLayer(4, 2, 8, True)\n"
        "assert mn['type'] == 'MicroNeuronLayer', 'MicroNeuronLayer type matches'\n"
        "assert mn['w_micro'].shape[0] == 4 and mn['w_micro'].shape[1] == 8, 'W_micro shape [4, 8]'\n"
        "assert mn['w_gate'].shape[0] == 4 and mn['w_gate'].shape[1] == 8, 'W_gate shape [4, 8]'\n"
        "assert mn['w_soma'].shape[0] == 8 and mn['w_soma'].shape[1] == 2, 'W_soma shape [8, 2]'\n"
        "\n"
        "# 2. Forward Evaluation\n"
        "x = torch.randn([3, 4])\n"
        "y_dl = dl(x)\n"
        "assert y_dl.shape[0] == 3 and y_dl.shape[1] == 2, 'DendriticLinear forward shape [3, 2]'\n"
        "y_mn = mn(x)\n"
        "assert y_mn.shape[0] == 3 and y_mn.shape[1] == 2, 'MicroNeuronLayer forward shape [3, 2]'\n"
        "\n"
        "# 3. Autograd Backward Propagation\n"
        "loss_dl = torch.sum(y_dl)\n"
        "loss_dl.backward()\n"
        "assert dl['branch_weights'][0].grad != None, 'gradient flowed to branch weight W_0'\n"
        "assert dl['branch_weights'][1].grad != None, 'gradient flowed to branch weight W_1'\n"
        "assert dl['soma_weights'][0].grad != None, 'gradient flowed to soma weight alpha_0'\n"
        "assert dl['soma_bias'].grad != None, 'gradient flowed to soma bias'\n"
        "\n"
        "loss_mn = torch.sum(y_mn)\n"
        "loss_mn.backward()\n"
        "assert mn['w_micro'].grad != None, 'gradient flowed to W_micro'\n"
        "assert mn['w_gate'].grad != None, 'gradient flowed to W_gate'\n"
        "assert mn['w_soma'].grad != None, 'gradient flowed to W_soma'\n"
        "\n"
        "# 4. Single-Neuron Non-Linear XOR Solution (Biologically Active Dendrite Proof)\n"
        "# A single classical artificial neuron cannot solve XOR (Minsky & Papert 1969).\n"
        "# A single biological neuron with 2 dendritic branches solves XOR in 1 layer.\n"
        "xor_model = nn.DendriticLinear(2, 1, 2, 'relu', True)\n"
        "\n"
        "# Branch 1: detects (x0 AND NOT x1) -> W = [1.0, -1.0], b = -0.5\n"
        "xor_model['branch_weights'][0] = torch.tensor([[1.0], [-1.0]])\n"
        "xor_model['branch_biases'][0] = torch.tensor([[-0.5]])\n"
        "xor_model['soma_weights'][0] = torch.tensor([[1.0]])\n"
        "\n"
        "# Branch 2: detects (NOT x0 AND x1) -> W = [-1.0, 1.0], b = -0.5\n"
        "xor_model['branch_weights'][1] = torch.tensor([[-1.0], [1.0]])\n"
        "xor_model['branch_biases'][1] = torch.tensor([[-0.5]])\n"
        "xor_model['soma_weights'][1] = torch.tensor([[1.0]])\n"
        "xor_model['soma_bias'] = torch.tensor([[0.0]])\n"
        "\n"
        "# Test all 4 XOR coordinates:\n"
        "# (0, 0) -> B1: relu(-0.5)=0, B2: relu(-0.5)=0 -> soma = 0.0\n"
        "# (1, 0) -> B1: relu(0.5)=0.5, B2: relu(-1.5)=0 -> soma = 0.5\n"
        "# (0, 1) -> B1: relu(-1.5)=0, B2: relu(0.5)=0.5 -> soma = 0.5\n"
        "# (1, 1) -> B1: relu(-0.5)=0, B2: relu(-0.5)=0 -> soma = 0.0\n"
        "x_00 = torch.tensor([[0.0, 0.0]])\n"
        "x_10 = torch.tensor([[1.0, 0.0]])\n"
        "x_01 = torch.tensor([[0.0, 1.0]])\n"
        "x_11 = torch.tensor([[1.0, 1.0]])\n"
        "\n"
        "out_00 = xor_model(x_00).data[0][0]\n"
        "out_10 = xor_model(x_10).data[0][0]\n"
        "out_01 = xor_model(x_01).data[0][0]\n"
        "out_11 = xor_model(x_11).data[0][0]\n"
        "\n"
        "assert out_00 == 0.0, 'XOR(0, 0) == 0.0'\n"
        "assert out_10 > 0.4, 'XOR(1, 0) > 0.4 (activated)'\n"
        "assert out_01 > 0.4, 'XOR(0, 1) > 0.4 (activated)'\n"
        "assert out_11 == 0.0, 'XOR(1, 1) == 0.0'\n"
        "\n"
        "print('All Dendritic Micro-Neuron Architecture assertions passed successfully!')\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testDendriticArchSuite execution!\n");
        assert(false);
    }

    validateObjects("testDendriticArchSuite");
    freeVM();
}