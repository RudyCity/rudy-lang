#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_model_asm.h"
#include "rudy/ai/ai_model_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void testNeuralAssemblySuite(void) {
    printf("Running Rudy Neural Assembly (.rasm) Converter & Runtime Execution Suite...\n");
    initVM();
    validateObjects("initVM");

    const char* code =
        "import torch\n"
        "nn = torch.nn\n"
        "\n"
        "# 1. Construct Neural Network Architecture\n"
        "model = nn.Sequential([\n"
        "    nn.Linear(8, 16),\n"
        "    nn.BatchNorm1d(16),\n"
        "    nn.ReLU(),\n"
        "    nn.Dropout(0.0),\n"
        "    nn.Linear(16, 2),\n"
        "    nn.Softmax()\n"
        "])\n"
        "model.eval()\n"
        "\n"
        "# 2. Forward Inference on Synthetic Input\n"
        "x = torch.zeros([2, 8])\n"
        "ref_out = model(x)\n"
        "assert ref_out != None, 'reference output valid'\n"
        "\n"
        "# 3. Direct Training Export to Custom Assembly (.rasm)\n"
        "asm_path = 'build/test_model.rasm'\n"
        "meta = {'model_name': 'RudyClassifierASM', 'version': '2.1.0', 'author': 'Rudy ASM Engine'}\n"
        "ok_asm = model.export_asm(asm_path, meta)\n"
        "assert ok_asm == True, 'direct export_asm succeeded'\n"
        "\n"
        "# 4. Auto-detect .rasm extension via standard export()\n"
        "auto_asm_path = 'build/test_model_auto.rasm'\n"
        "ok_auto = model.export(auto_asm_path, meta)\n"
        "assert ok_auto == True, 'auto-detect export succeeded'\n"
        "\n"
        "# 5. Inspect Model Metadata via torch.model_info_asm\n"
        "info = torch.model_info_asm(asm_path)\n"
        "assert info != None, 'info is not None'\n"
        "assert info['format'] == 'Rudy Neural Assembly (.rasm)', 'format is correct'\n"
        "assert info['layer_count'] == 6, 'layer count matches'\n"
        "assert info['total_parameters'] > 50, 'total parameters non-zero'\n"
        "assert info['model_name'] == 'RudyClassifierASM', 'model name matches'\n"
        "\n"
        "# 6. Reload Model from .rasm Container via torch.load_asm\n"
        "reloaded = torch.load_asm(asm_path)\n"
        "assert reloaded != None, 'reloaded model valid'\n"
        "assert reloaded['type'] == 'Sequential', 'reloaded is Sequential'\n"
        "assert len(reloaded['layers']) == 6, 'reloaded layer count matches'\n"
        "assert reloaded['precision'] == 'asm_x86_64', 'precision is asm_x86_64'\n"
        "\n"
        "# 7. Standalone Forward Inference Execution with Reloaded ASM Model\n"
        "reloaded.eval()\n"
        "asm_out = reloaded(x)\n"
        "assert asm_out != None, 'asm output valid'\n"
        "\n"
        "# Verify predict() and forward() method aliases\n"
        "p_out = reloaded.predict(x)\n"
        "f_out = reloaded.forward(x)\n"
        "assert p_out != None, 'predict works'\n"
        "assert f_out != None, 'forward works'\n"
        "\n"
        "# 8. Assembly-Level Training Step Execution (In-Place SGD Backprop)\n"
        "target = torch.zeros([2, 2])\n"
        "initial_loss = reloaded.train_step(x, target, 0.01)\n"
        "assert initial_loss >= 0.0, 'train_step returns valid scalar loss'\n"
        "step_loss = torch.train_asm_step(reloaded, x, target, 0.01)\n"
        "assert step_loss >= 0.0, 'torch.train_asm_step returns valid scalar loss'\n"
        "\n"
        "# 9. Natural Language Text Generation on .rasm Model\n"
        "gen_text = reloaded.generate('What is Rudy?')\n"
        "assert gen_text != None and len(gen_text) > 0, 'reloaded rasm generate text works'\n"
        "chat_text = reloaded.chat('What is Rudy?')\n"
        "assert chat_text != None and len(chat_text) > 0, 'reloaded rasm chat text works'\n";

    interpret(code);
    validateObjects("testNeuralAssemblySuite_interpret");

    // 8. C API Verification: Verify .rasm file on disk has valid assembly sections
    FILE* f = fopen("build/test_model.rasm", "r");
    assert(f != NULL && "build/test_model.rasm exists");
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(fsize > 0 && "rasm file is not empty");
    char* buffer = (char*)malloc((size_t)fsize + 1);
    assert(buffer != NULL && "rasm read buffer allocated");
    size_t n = fread(buffer, 1, (size_t)fsize, f);
    fclose(f);
    buffer[n] = 0;

    assert(strstr(buffer, "; Rudy Neural Assembly (.rasm)") != NULL && "contains header banner");
    assert(strstr(buffer, "section .rodata align=32") != NULL && "contains .rodata section");
    assert(strstr(buffer, "section .text") != NULL && "contains .text section");
    assert(strstr(buffer, "global rudy_model_forward") != NULL && "contains global symbol");
    assert(strstr(buffer, "global rudy_model_backward") != NULL && "contains backward symbol");
    assert(strstr(buffer, "global rudy_model_step_sgd") != NULL && "contains step_sgd symbol");
    assert(strstr(buffer, "rudy_model_forward:") != NULL && "contains entrypoint label");
    assert(strstr(buffer, "rudy_model_backward:") != NULL && "contains backward label");
    assert(strstr(buffer, "rudy_model_step_sgd:") != NULL && "contains step_sgd label");
    assert(strstr(buffer, "vmovups") != NULL && "contains AVX2 SIMD instructions");
    free(buffer);

    // 9. C API Verification: Convert .rmdl to .rasm
    bool convOk = rasmExportModelFromRmdl("build/test_model_export.rmdl", "build/test_converted.rasm", NULL);
    if (convOk) {
        Value convertedVal = rasmLoadModel("build/test_converted.rasm");
        (void)convertedVal;
        assert(!IS_NONE(convertedVal) && "converted .rasm loaded successfully");
    }

    // 10. Native Rudy torch.rmdl_to_asm Verification
    Value rmdlArgs[2];
    rmdlArgs[0] = OBJ_VAL(copyString("build/test_model_export.rmdl", 28));
    push(rmdlArgs[0]); /* KI-27 (T33): root before building the next fresh arg */
    rmdlArgs[1] = OBJ_VAL(copyString("build/test_converted_native.rasm", 32));
    push(rmdlArgs[1]);
    Value rmdlConvRes = torchConvertRmdlToAsmNative(2, rmdlArgs);
    pop();
    pop();
    (void)rmdlConvRes;
    assert(IS_BOOL(rmdlConvRes) && AS_BOOL(rmdlConvRes) == true && "torch.rmdl_to_asm succeeded");
    Value nativeAsmVal = rasmLoadModel("build/test_converted_native.rasm");
    (void)nativeAsmVal;
    assert(!IS_NONE(nativeAsmVal) && "native converted .rasm loaded successfully");

    freeVM();
    printf("Rudy Neural Assembly (.rasm) Suite Passed.\n");
}
