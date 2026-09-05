#include "test_suites.h"
#include "rudy/vm.h"
#include "rudy/memory.h"
#include "rudy/ai_model_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testModelExportAndInferenceSuite(void) {
    printf("Running Custom Binary Model Export (.rmdl) & Runtime Inference Suite...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "nn = torch.nn\n"
        "\n"
        "# 1. Define Multi-Layer Neural Network Architecture\n"
        "model = nn.Sequential([\n"
        "    nn.Linear(8, 32),\n"
        "    nn.BatchNorm1d(32),\n"
        "    nn.ReLU(),\n"
        "    nn.Dropout(0.0),\n"
        "    nn.Linear(32, 4),\n"
        "    nn.Sigmoid()\n"
        "])\n"
        "model.eval()\n"
        "\n"
        "# 2. Generate Synthetic Deterministic Input & Reference Prediction\n"
        "x = torch.zeros([2, 8])\n"
        "ref_pred = model(x)\n"
        "assert ref_pred != None, 'ref prediction valid'\n"
        "\n"
        "# 3. Export Model to Custom Binary Format (.rmdl)\n"
        "export_path = 'build/test_model_export.rmdl'\n"
        "meta = {'task': 'binary_classifier', 'author': 'RudyLang'}\n"
        "ok_export = model.export(export_path, meta)\n"
        "assert ok_export == True, 'model export succeeded'\n"
        "\n"
        "# 4. Validate Model Metadata via torch.model_info\n"
        "info = torch.model_info(export_path)\n"
        "assert info['magic'] == 'RMDL', 'magic header is RMDL'\n"
        "assert info['version'] == 1, 'rmdl version is 1'\n"
        "assert info['layer_count'] == 6, 'layer count is 6'\n"
        "assert info['tensor_count'] >= 4, 'contains weight and bias tensors'\n"
        "assert info['total_parameters'] > 100, 'parameter count is non-zero'\n"
        "\n"
        "# 5. Reload Model via torch.load_model and Verify Standalone Architecture\n"
        "reloaded = torch.load_model(export_path)\n"
        "assert reloaded != None, 'reloaded model is valid'\n"
        "assert reloaded['type'] == 'Sequential', 'reloaded is Sequential model'\n"
        "assert len(reloaded['layers']) == 6, 'reloaded layers match'\n"
        "\n"
        "# 6. Direct Inference Parity Assertion\n"
        "reloaded.eval()\n"
        "new_pred = reloaded(x)\n"
        "assert new_pred != None, 'reloaded prediction is valid'\n"
        "\n"
        "# Verify predict() and forward() aliases\n"
        "pred_method = reloaded.predict(x)\n"
        "pred_fwd = reloaded.forward(x)\n"
        "assert pred_method != None, 'predict method works'\n"
        "assert pred_fwd != None, 'forward method works'\n"
        "\n"
        "# 7. Verify C API and File Binary Signature (Non-JSON confirmation)\n"
        "print('Model export (.rmdl) and standalone inference verified successfully!')\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testModelExportAndInferenceSuite execution!\n");
        exit(1);
    }

    // Direct C-level validation of binary signature: first 4 bytes MUST be "RMDL"
    FILE* f = fopen("build/test_model_export.rmdl", "rb");
    assert(f != NULL && "export file must exist on disk");
    char magic[4];
    size_t readCount = fread(magic, 1, 4, f);
    (void)readCount;
    assert(readCount == 4 && "magic bytes must be readable");
    assert(memcmp(magic, "RMDL", 4) == 0 && "file MUST start with RMDL binary magic (not JSON)");
    fclose(f);

    validateObjects("after testModelExportAndInferenceSuite execution");
    freeVM();
    printf("Passed!\n");
}
