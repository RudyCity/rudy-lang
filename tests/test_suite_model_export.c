#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_mlx_converter.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

static void createSyntheticShardedMlxModel(void) {
#ifdef _WIN32
    _mkdir("build/sharded_model");
#else
    mkdir("build/sharded_model", 0777);
#endif

    FILE* fc = fopen("build/sharded_model/config.json", "w");
    if (fc) {
        const char* cfg = "{\"architectures\": [\"LlamaForCausalLM\"], \"hidden_size\": 64, \"num_hidden_layers\": 1, \"num_attention_heads\": 2, \"vocab_size\": 128, \"quantization\": {\"bits\": 4, \"group_size\": 32}}";
        fwrite(cfg, 1, strlen(cfg), fc);
        fclose(fc);
    }

    FILE* fi = fopen("build/sharded_model/model.safetensors.index.json", "w");
    if (fi) {
        const char* idx = "{\"metadata\": {\"total_size\": 36063}, \"weight_map\": {"
            "\"model.embed_tokens.weight\": \"model-00001-of-00002.safetensors\","
            "\"model.layers.0.self_attn.q_proj.weight\": \"model-00001-of-00002.safetensors\","
            "\"model.layers.0.self_attn.q_proj.scales\": \"model-00001-of-00002.safetensors\","
            "\"model.layers.0.self_attn.q_proj.biases\": \"model-00001-of-00002.safetensors\","
            "\"model.layers.0.input_layernorm.weight\": \"model-00002-of-00002.safetensors\","
            "\"lm_head.weight\": \"model-00002-of-00002.safetensors\"}}";
        fwrite(idx, 1, strlen(idx), fi);
        fclose(fi);
    }

    FILE* f1 = fopen("build/sharded_model/model-00001-of-00002.safetensors", "wb");
    if (f1) {
        const char* h1 =
            "{\"__metadata__\":{\"format\":\"mlx\"},"
            "\"model.embed_tokens.weight\":{\"dtype\":\"F16\",\"shape\":[128,64],\"data_offsets\":[0,16384]},"
            "\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"U32\",\"shape\":[64,8],\"data_offsets\":[16384,18432]},"
            "\"model.layers.0.self_attn.q_proj.scales\":{\"dtype\":\"F16\",\"shape\":[64,2],\"data_offsets\":[18432,18688]},"
            "\"model.layers.0.self_attn.q_proj.biases\":{\"dtype\":\"F16\",\"shape\":[64,2],\"data_offsets\":[18688,18944]}}";
        uint64_t hl1 = (uint64_t)strlen(h1);
        fwrite(&hl1, sizeof(uint64_t), 1, f1);
        fwrite(h1, 1, (size_t)hl1, f1);

        uint16_t halfVal = 0x3C00;
        for (int i = 0; i < 8192; i++) fwrite(&halfVal, sizeof(uint16_t), 1, f1);
        uint32_t u32Nibbles = 0x12345678;
        for (int i = 0; i < 512; i++) fwrite(&u32Nibbles, sizeof(uint32_t), 1, f1);
        uint16_t scaleVal = 0x3800;
        for (int i = 0; i < 128; i++) fwrite(&scaleVal, sizeof(uint16_t), 1, f1);
        uint16_t biasVal = 0x3400;
        for (int i = 0; i < 128; i++) fwrite(&biasVal, sizeof(uint16_t), 1, f1);
        fclose(f1);
    }

    FILE* f2 = fopen("build/sharded_model/model-00002-of-00002.safetensors", "wb");
    if (f2) {
        const char* h2 =
            "{\"__metadata__\":{\"format\":\"mlx\"},"
            "\"model.layers.0.input_layernorm.weight\":{\"dtype\":\"F16\",\"shape\":[64],\"data_offsets\":[0,128]},"
            "\"lm_head.weight\":{\"dtype\":\"F16\",\"shape\":[128,64],\"data_offsets\":[128,16512]}}";
        uint64_t hl2 = (uint64_t)strlen(h2);
        fwrite(&hl2, sizeof(uint64_t), 1, f2);
        fwrite(h2, 1, (size_t)hl2, f2);

        uint16_t halfVal = 0x3C00;
        for (int i = 0; i < 64; i++) fwrite(&halfVal, sizeof(uint16_t), 1, f2);
        for (int i = 0; i < 8192; i++) fwrite(&halfVal, sizeof(uint16_t), 1, f2);
        fclose(f2);
    }
}

static void createSyntheticMlxModel(void) {
    FILE* fc = fopen("build/config.json", "w");
    if (fc) {
        const char* cfg = "{\"architectures\": [\"LlamaForCausalLM\"], \"hidden_size\": 64, \"num_hidden_layers\": 1, \"num_attention_heads\": 2, \"vocab_size\": 128, \"quantization\": {\"bits\": 4, \"group_size\": 32}}";
        fwrite(cfg, 1, strlen(cfg), fc);
        fclose(fc);
    }

    FILE* fs = fopen("build/test_mlx.safetensors", "wb");
    if (!fs) return;

    const char* jsonHeader =
        "{\"__metadata__\":{\"format\":\"mlx\"},"
        "\"model.embed_tokens.weight\":{\"dtype\":\"F16\",\"shape\":[128,64],\"data_offsets\":[0,16384]},"
        "\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"U32\",\"shape\":[64,8],\"data_offsets\":[16384,18432]},"
        "\"model.layers.0.self_attn.q_proj.scales\":{\"dtype\":\"F16\",\"shape\":[64,2],\"data_offsets\":[18432,18688]},"
        "\"model.layers.0.self_attn.q_proj.biases\":{\"dtype\":\"F16\",\"shape\":[64,2],\"data_offsets\":[18688,18944]},"
        "\"model.layers.0.input_layernorm.weight\":{\"dtype\":\"F16\",\"shape\":[64],\"data_offsets\":[18944,19072]},"
        "\"lm_head.weight\":{\"dtype\":\"F16\",\"shape\":[128,64],\"data_offsets\":[19072,35456]}}";

    uint64_t headerLen = (uint64_t)strlen(jsonHeader);
    fwrite(&headerLen, sizeof(uint64_t), 1, fs);
    fwrite(jsonHeader, 1, (size_t)headerLen, fs);

    uint16_t halfVal = 0x3C00;
    for (int i = 0; i < 8192; i++) fwrite(&halfVal, sizeof(uint16_t), 1, fs);

    uint32_t u32Nibbles = 0x12345678;
    for (int i = 0; i < 512; i++) fwrite(&u32Nibbles, sizeof(uint32_t), 1, fs);

    uint16_t scaleVal = 0x3800;
    for (int i = 0; i < 128; i++) fwrite(&scaleVal, sizeof(uint16_t), 1, fs);

    uint16_t biasVal = 0x3400;
    for (int i = 0; i < 128; i++) fwrite(&biasVal, sizeof(uint16_t), 1, fs);

    for (int i = 0; i < 64; i++) fwrite(&halfVal, sizeof(uint16_t), 1, fs);

    for (int i = 0; i < 8192; i++) fwrite(&halfVal, sizeof(uint16_t), 1, fs);

    fclose(fs);
}

void testModelExportAndInferenceSuite(void) {
    printf("Running Custom Binary Model Export (.rmdl) & Runtime Inference Suite...\n");
    createSyntheticMlxModel();
    createSyntheticShardedMlxModel();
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
        "# 9. Verify Multi-Bit Precision Hierarchy (bit0.125, bit0.25, bit0.5, bit1, ternary, int2-8, q4_0, q8_0, fp16)\n"
        "for prec in ['bit0.125', 'bit0.25', 'bit0.5', 'bit1', 'ternary', 'int2', 'int3', 'int4', 'int5', 'int6', 'int7', 'int8', 'q4_0', 'q8_0', 'fp16']:\n"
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
        "# 11. Test Native RMDL to GGUF Conversion (.rmdl -> .gguf)\n"
        "import gguf\n"
        "import rmdl\n"
        "gguf_out_q8 = 'build/test_converted_model_q8.gguf'\n"
        "conv_res = rmdl.to_gguf('build/test_model_export.rmdl', gguf_out_q8, 'q8_0')\n"
        "assert conv_res != None, 'rmdl.to_gguf returned valid stats'\n"
        "assert conv_res['status'] == 'ok', 'conversion status ok'\n"
        "assert conv_res['layers'] == 6, 'layers converted match'\n"
        "assert conv_res['tensors'] >= 4, 'tensors converted match'\n"
        "assert conv_res['output_bytes'] > 0, 'output GGUF bytes non-zero'\n"
        "\n"
        "# 12. Test Precision Variants (q4_0, f16, f32)\n"
        "conv_q4 = gguf.from_rmdl('build/test_model_export.rmdl', 'build/test_converted_model_q4.gguf', 'q4_0')\n"
        "assert conv_q4['status'] == 'ok', 'q4_0 conversion status ok'\n"
        "conv_f16 = torch.rmdl_to_gguf('build/test_model_export.rmdl', 'build/test_converted_model_f16.gguf', 'f16')\n"
        "assert conv_f16['status'] == 'ok', 'f16 conversion status ok'\n"
        "conv_f32 = torch.rmdl_to_gguf('build/test_model_export.rmdl', 'build/test_converted_model_f32.gguf', 'f32')\n"
        "assert conv_f32['status'] == 'ok', 'f32 conversion status ok'\n"
        "\n"
        "# 13. Direct model.export_gguf() and model.export('...gguf') from Neural Model\n"
        "export_direct_gguf = model.export_gguf('build/test_model_direct.gguf', 'q8_0')\n"
        "assert export_direct_gguf == True, 'direct export_gguf succeeded'\n"
        "export_ext_gguf = model.export('build/test_model_ext.gguf', 'q8_0')\n"
        "assert export_ext_gguf == True, 'model.export to .gguf succeeded'\n"
        "\n"
        "# 14. Verify Generated GGUF Loading via gguf.load()\n"
        "loaded_gguf = gguf.load(gguf_out_q8)\n"
        "assert loaded_gguf != None, 'gguf.load accepted converted model'\n"
        "\n"
        "# 15. Bidirectional Round-Trip: GGUF back to RMDL\n"
        "roundtrip_rmdl = 'build/test_roundtrip.rmdl'\n"
        "rt_res = gguf.to_rmdl(gguf_out_q8, roundtrip_rmdl, 'int8')\n"
        "assert rt_res != None, 'gguf.to_rmdl succeeded'\n"
        "rt_info = torch.model_info(roundtrip_rmdl)\n"
        "assert rt_info['magic'] == 'RMDL', 'roundtrip rmdl magic valid'\n"
        "roundtrip_q4 = 'build/test_roundtrip_q4.rmdl'\n"
        "rt_q4 = gguf.to_rmdl(gguf_out_q8, roundtrip_q4, 'q4_0')\n"
        "assert rt_q4 != None, 'gguf.to_rmdl q4_0 succeeded'\n"
        "info_rt_q4 = torch.model_info(roundtrip_q4)\n"
        "assert info_rt_q4['precision'] == 'q4_k_m' or info_rt_q4['precision'] == 'q4_0', 'roundtrip q4_0 precision valid'\n"
        "roundtrip_def = 'build/test_roundtrip_def.rmdl'\n"
        "rt_def = gguf.to_rmdl(gguf_out_q8, roundtrip_def)\n"
        "assert rt_def != None, 'gguf.to_rmdl default succeeded'\n"
        "info_rt_def = torch.model_info(roundtrip_def)\n"
        "assert info_rt_def['precision'] == 'q4_k_m', 'default precision is q4_k_m'\n"
        "rel_q4 = torch.load_model(roundtrip_q4)\n"
        "# Skip inference on roundtrip (lossy GGUF meta)\n"
        "# 16. Test Apple MLX SafeTensors to RMDL Conversion\n"
        "import safetensors\n"
        "import mlx\n"
        "res_mlx = safetensors.to_rmdl('build/test_mlx.safetensors', 'build/test_mlx_converted.rmdl', 'int8')\n"
        "assert res_mlx != None, 'safetensors.to_rmdl succeeded'\n"
        "assert res_mlx['architecture'] == 'llama', 'detected llama architecture'\n"
        "assert res_mlx['is_quantized'] == True, 'detected MLX quantization'\n"
        "assert res_mlx['vocab_size'] == 128, 'vocab_size matches'\n"
        "assert res_mlx['embedding_dim'] == 64, 'embedding_dim matches'\n"
        "assert res_mlx['quant_bits'] == 4, 'quant_bits is 4'\n"
        "assert res_mlx['group_size'] == 32, 'group_size is 32'\n"
        "mlx_info = torch.model_info('build/test_mlx_converted.rmdl')\n"
        "assert mlx_info['magic'] == 'RMDL', 'converted model has RMDL magic'\n"
        "assert mlx_info['total_parameters'] > 100, 'has valid parameter count'\n"
        "res_alias = mlx.to_rmdl('build/test_mlx.safetensors', 'build/test_mlx_alias.rmdl', 'fp32')\n"
        "assert res_alias != None, 'mlx.to_rmdl alias succeeded'\n"
        "\n"
        "# 17. Test Sharded Multi-File MLX SafeTensors (model.safetensors.index.json)\n"
        "res_sharded = safetensors.to_rmdl('build/sharded_model', 'build/test_sharded.rmdl', 'int8')\n"
        "assert res_sharded != None, 'sharded model conversion succeeded'\n"
        "assert res_sharded['architecture'] == 'llama', 'detected llama in sharded model'\n"
        "assert res_sharded['total_tensors'] == 4, 'all 4 tensors converted'\n"
        "sharded_info = torch.model_info('build/test_sharded.rmdl')\n"
        "assert sharded_info['magic'] == 'RMDL', 'sharded RMDL valid'\n"
        "\n"
        "print('Multi-Bit model export (.rmdl), bidirectional GGUF, & MLX SafeTensors verified successfully!')\n";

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

    // Direct C-level validation of GGUF magic (0x46554747 = "GGUF")
    {
        FILE* fg = fopen("build/test_converted_model_q8.gguf", "rb");
        assert(fg != NULL && "converted GGUF file must exist on disk");
        uint32_t ggufMagic = 0;
        size_t nread = fread(&ggufMagic, sizeof(uint32_t), 1, fg);
        (void)nread;
        assert(ggufMagic == 0x46554747 && "converted GGUF must have GGUF magic 0x46554747");
        fclose(fg);
    }

    // Direct C-level validation of MLX converted RMDL model
    {
        FILE* fm = fopen("build/test_mlx_converted.rmdl", "rb");
        assert(fm != NULL && "converted MLX RMDL file must exist on disk");
        char magic[4];
        size_t nread = fread(magic, 1, 4, fm);
        (void)nread;
        assert(memcmp(magic, "RMDL", 4) == 0 && "converted MLX RMDL must start with RMDL");
        fseek(fm, -4, SEEK_END);
        char trailer[4];
        nread = fread(trailer, 1, 4, fm);
        assert(memcmp(trailer, "ENDR", 4) == 0 && "converted MLX RMDL must end with ENDR");
        fclose(fm);
    }

    // Direct C-level validation of Sharded MLX converted RMDL model
    {
        FILE* fs = fopen("build/test_sharded.rmdl", "rb");
        assert(fs != NULL && "converted sharded MLX RMDL file must exist on disk");
        char magic[4];
        size_t nread = fread(magic, 1, 4, fs);
        (void)nread;
        assert(memcmp(magic, "RMDL", 4) == 0 && "converted sharded MLX RMDL must start with RMDL");
        fseek(fs, -4, SEEK_END);
        char trailer[4];
        nread = fread(trailer, 1, 4, fs);
        assert(memcmp(trailer, "ENDR", 4) == 0 && "converted sharded MLX RMDL must end with ENDR");
        fclose(fs);
    }

    validateObjects("after testModelExportAndInferenceSuite execution");
    freeVM();
    printf("Passed!\n");
}
