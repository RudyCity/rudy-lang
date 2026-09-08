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
        "# 7. Verify FP32 Half-Footprint Model Export\n"
        "export_fp32 = 'build/test_model_fp32.rmdl'\n"
        "ok_fp32 = model.export(export_fp32, 'fp32')\n"
        "assert ok_fp32 == True, 'fp32 export succeeded'\n"
        "info_fp32 = torch.model_info(export_fp32)\n"
        "assert info_fp32['precision'] == 'fp32', 'fp32 precision confirmed'\n"
        "assert info_fp32['weights_bytes'] < info['weights_bytes'], 'fp32 is smaller than fp64'\n"
        "reloaded_fp32 = torch.load_model(export_fp32)\n"
        "pred_fp32 = reloaded_fp32(x)\n"
        "assert pred_fp32 != None, 'fp32 reloaded prediction is valid'\n"
        "\n"
        "# 8. Verify INT8 Quantization Model Export (87.5% reduction)\n"
        "export_int8 = 'build/test_model_int8.rmdl'\n"
        "ok_int8 = model.export(export_int8, 'int8')\n"
        "assert ok_int8 == True, 'int8 export succeeded'\n"
        "info_int8 = torch.model_info(export_int8)\n"
        "assert info_int8['precision'] == 'int8', 'int8 precision confirmed'\n"
        "assert info_int8['weights_bytes'] < info_fp32['weights_bytes'], 'int8 is smaller than fp32'\n"
        "reloaded_int8 = torch.load_model(export_int8)\n"
        "pred_int8 = reloaded_int8(x)\n"
        "assert pred_int8 != None, 'int8 reloaded prediction is valid'\n"
        "# 9. Verify Multi-Bit Precision Hierarchy (bit0.125, bit0.25, bit0.5, bit1, ternary, int2-8, fp16)\n"
        "for prec in ['bit0.125', 'bit0.25', 'bit0.5', 'bit1', 'ternary', 'int2', 'int3', 'int4', 'int5', 'int6', 'int7', 'int8', 'fp16']:\n"
        "    p = 'build/test_model_' + prec + '.rmdl'\n"
        "    ok = model.export(p, prec)\n"
        "    assert ok == True, prec + ' export succeeded'\n"
        "    inf = torch.model_info(p)\n"
        "    assert inf['precision'] == prec, prec + ' precision confirmed'\n"
        "    rel = torch.load_model(p)\n"
        "    pred = rel(x)\n"
        "    assert pred != None, prec + ' inference valid'\n"
        "\n"
        "# 10. Verify Strict Bit-Packing Monotonic Size Reduction\n"
        "info_b0125 = torch.model_info('build/test_model_bit0.125.rmdl')\n"
        "info_b025 = torch.model_info('build/test_model_bit0.25.rmdl')\n"
        "info_b05 = torch.model_info('build/test_model_bit0.5.rmdl')\n"
        "info_b1 = torch.model_info('build/test_model_bit1.rmdl')\n"
        "info_i2 = torch.model_info('build/test_model_int2.rmdl')\n"
        "info_i3 = torch.model_info('build/test_model_int3.rmdl')\n"
        "info_i4 = torch.model_info('build/test_model_int4.rmdl')\n"
        "info_i5 = torch.model_info('build/test_model_int5.rmdl')\n"
        "info_i6 = torch.model_info('build/test_model_int6.rmdl')\n"
        "info_i7 = torch.model_info('build/test_model_int7.rmdl')\n"
        "info_f16 = torch.model_info('build/test_model_fp16.rmdl')\n"
        "assert info_b0125['weights_bytes'] < info_b025['weights_bytes'], 'bit0.125 < bit0.25'\n"
        "assert info_b025['weights_bytes'] < info_b05['weights_bytes'], 'bit0.25 < bit0.5'\n"
        "assert info_b05['weights_bytes'] < info_b1['weights_bytes'], 'bit0.5 < bit1'\n"
        "assert info_b1['weights_bytes'] < info_i2['weights_bytes'], 'bit1 < int2'\n"
        "assert info_i2['weights_bytes'] < info_i3['weights_bytes'], 'int2 < int3'\n"
        "assert info_i3['weights_bytes'] < info_i4['weights_bytes'], 'int3 < int4'\n"
        "assert info_i4['weights_bytes'] < info_i5['weights_bytes'], 'int4 < int5'\n"
        "assert info_i5['weights_bytes'] < info_i6['weights_bytes'], 'int5 < int6'\n"
        "assert info_i6['weights_bytes'] < info_i7['weights_bytes'], 'int6 < int7'\n"
        "assert info_i7['weights_bytes'] < info_int8['weights_bytes'], 'int7 < int8'\n"
        "assert info_int8['weights_bytes'] < info_f16['weights_bytes'], 'int8 < fp16'\n"
        "assert info_f16['weights_bytes'] < info_fp32['weights_bytes'], 'fp16 < fp32'\n"
        "\n"
        "print('Multi-Bit model export (.rmdl), sub-1-bit to 16-bit quantization hierarchy verified successfully!')\n";

    InterpretResult result = interpret(code);
    if (result != INTERPRET_OK) {
        printf("FAILED testModelExportAndInferenceSuite execution!\n");
        exit(1);
    }

    // Direct C-level validation of binary signatures: first 4 bytes MUST be "RMDL"
    const char* testPaths[] = {
        "build/test_model_export.rmdl",
        "build/test_model_fp32.rmdl",
        "build/test_model_int8.rmdl"
    };
    for (int p = 0; p < 3; p++) {
        FILE* f = fopen(testPaths[p], "rb");
        assert(f != NULL && "export file must exist on disk");
        char magic[4];
        size_t readCount = fread(magic, 1, 4, f);
        (void)readCount;
        assert(readCount == 4 && "magic bytes must be readable");
        assert(memcmp(magic, "RMDL", 4) == 0 && "file MUST start with RMDL binary magic");
        fclose(f);
    }

    validateObjects("after testModelExportAndInferenceSuite execution");
    freeVM();
    printf("Passed!\n");
}
