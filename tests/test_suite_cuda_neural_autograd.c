#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/cuda_autograd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testCudaNeuralAutogradSuite(void) {
    printf("Running Native CUDA GPU Autograd & Neural Engine Suite...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "\n"
        "nn = torch.nn\n"
        "optim = torch.optim\n"
        "\n"
        "cuda_avail = torch.cuda.is_available()\n"
        "dev = 'cuda' if cuda_avail else 'cpu'\n"
        "\n"
        "# 1. Telemetry and Device Check\n"
        "assert torch.cuda.device_count() >= 0, 'Device count non-negative'\n"
        "if cuda_avail:\n"
        "    dev_name = torch.cuda.get_device_name(0)\n"
        "    assert len(dev_name) > 0, 'Valid CUDA device name returned'\n"
        "\n"
        "# 2. nn.Embedding GPU Forward & Backward Verification\n"
        "V = 20\n"
        "D = 8\n"
        "emb = nn.Embedding(V, D)\n"
        "emb.to(dev)\n"
        "indices = torch.tensor([1.0, 5.0, 10.0])\n"
        "indices.to(dev)\n"
        "emb_out = emb(indices)\n"
        "assert emb_out != None, 'Embedding output non-null'\n"
        "assert emb_out.shape[0] == 3 and emb_out.shape[1] == D, 'Embedding output shape matches'\n"
        "\n"
        "# 3. nn.Linear GPU Forward Verification\n"
        "l1 = nn.Linear(D, 16)\n"
        "l1.to(dev)\n"
        "h1 = l1(emb_out)\n"
        "assert h1.shape[0] == 3 and h1.shape[1] == 16, 'Linear forward shape matches'\n"
        "\n"
        "# 4. nn.RMSNorm GPU Forward Verification\n"
        "norm = nn.RMSNorm(16)\n"
        "norm.to(dev)\n"
        "h_norm = norm(h1)\n"
        "assert h_norm.shape[0] == 3 and h_norm.shape[1] == 16, 'RMSNorm forward shape matches'\n"
        "\n"
        "# 5. Head Layer and Loss Function\n"
        "l2 = nn.Linear(16, 4)\n"
        "l2.to(dev)\n"
        "logits = l2(h_norm)\n"
        "assert logits.shape[0] == 3 and logits.shape[1] == 4, 'Logits shape matches'\n"
        "\n"
        "target = torch.randn([3, 4])\n"
        "target.to(dev)\n"
        "criterion = nn.MSELoss()\n"
        "loss = criterion(logits, target)\n"
        "initial_loss = loss.item()\n"
        "assert initial_loss >= 0.0, 'Loss non-negative'\n"
        "\n"
        "# 6. Full Graph Backward Pass (Reverse DAG Traversal)\n"
        "loss.backward()\n"
        "assert l2.weight.grad() != None, 'l2 weight grad computed'\n"
        "assert l1.weight.grad() != None, 'l1 weight grad computed'\n"
        "assert norm.weight.grad() != None, 'norm weight grad computed'\n"
        "assert emb.weight.grad() != None, 'emb weight grad computed'\n"
        "\n"
        "# 7. In-Place AdamW Optimizer Step\n"
        "params = [emb.weight, l1.weight, l1.bias, norm.weight, l2.weight, l2.bias]\n"
        "opt = optim.AdamW(params, lr=0.02, weight_decay=0.01)\n"
        "opt.step()\n"
        "opt.zero_grad()\n"
        "assert l2.weight.grad().tolist()[0][0] == 0.0, 'Gradients zeroed after zero_grad'\n"
        "\n"
        "# 8. Convergence Validation (3 steps)\n"
        "for step in range(3):\n"
        "    opt.zero_grad()\n"
        "    out = l2(norm(l1(emb(indices))))\n"
        "    step_loss = criterion(out, target)\n"
        "    step_loss.backward()\n"
        "    opt.step()\n"
        "\n"
        "final_out = l2(norm(l1(emb(indices))))\n"
        "final_loss = criterion(final_out, target).item()\n"
        "assert final_loss < initial_loss, 'Loss converges successfully across training steps'\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testCudaNeuralAutogradSuite execution!\n");
        exit(1);
    }

    validateObjects("testCudaNeuralAutogradSuite");
    freeVM();
    printf("Native CUDA GPU Autograd Suite passed successfully.\n");
}
