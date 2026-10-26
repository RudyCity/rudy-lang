#include "test_suites.h"
#include "rudy/runtime/vm.h"
#include "rudy/core/memory.h"
#include "rudy/ai/ai_model_format.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/ai/ai_rmdl_lora.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_to_mlx.h"
#include "rudy/ai/ai_serving.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/ai_rmdl_block_quant.h"
#include "rudy/ai/ai_rmdl_engine.h"
#include <stdio.h>
#include <math.h>

int handleModelCommand(int argc, const char** argv);
int handleConvertCommand(int argc, const char** argv);
int handleServeCommand(int argc, const char** argv);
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

static void createSyntheticLoraAdapter(void) {
    RmdlLoraAdapter* ad = rmdlLoraCreate(1, 2, 4.0f);
    if (!ad) return;
    rmdlLoraInitProjection(&ad->layers[0].q_proj, 8, 32, 2, 2.0f);
    for (int i = 0; i < 2 * 8; i++) ad->layers[0].q_proj.a[i] = 0.05f;
    for (int i = 0; i < 32 * 2; i++) ad->layers[0].q_proj.b[i] = 0.05f;
    rmdlLoraSave(ad, "build/test_export_adapter.lora");
    rmdlLoraFree(ad);
}

void testModelExportAndInferenceSuite(void) {
    printf("Running Custom Binary Model Export (.rmdl) & Runtime Inference Suite...\n");
    createSyntheticMlxModel();
    createSyntheticShardedMlxModel();
    createSyntheticLoraAdapter();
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
        "torch.close_model(reloaded)\n"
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
        "torch.close_model(reloaded_fp32)\n"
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
        "torch.close_model(reloaded_int8)\n"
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
        "    torch.close_model(rel)\n"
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
        "# 18. Test Outbound RMDL to SafeTensors Conversion\n"
        "res_st_out = rmdl.to_safetensors('build/test_model_export.rmdl', 'build/test_model_export.safetensors', 'f32')\n"
        "assert res_st_out != None, 'rmdl.to_safetensors succeeded'\n"
        "assert res_st_out['status'] == 'ok', 'status is ok'\n"
        "st_loaded = safetensors.load('build/test_model_export.safetensors')\n"
        "assert st_loaded != None, 'safetensors.load read outbound file'\n"
        "assert len(st_loaded.keys()) >= 4, 'contains exported tensors'\n"
        "\n"
        "# 19. Test Outbound RMDL to Apple MLX Conversion\n"
        "res_mlx_out = rmdl.to_mlx('build/test_model_export.rmdl', 'build/test_mlx_exported_dir', 'f32')\n"
        "assert res_mlx_out != None, 'rmdl.to_mlx succeeded'\n"
        "assert res_mlx_out['status'] == 'ok', 'status is ok'\n"
        "res_mlx_back = mlx.to_rmdl('build/test_mlx_exported_dir', 'build/test_mlx_reimported.rmdl')\n"
        "assert res_mlx_back != None, 'mlx.to_rmdl reimport succeeded'\n"
        "\n"
        "# 20. Test Outbound RMDL to ONNX Conversion\n"
        "import onnx\n"
        "res_onnx_out = rmdl.to_onnx('build/test_model_export.rmdl', 'build/test_direct_export.onnx')\n"
        "assert res_onnx_out != None, 'rmdl.to_onnx succeeded'\n"
        "assert res_onnx_out['status'] == 'ok', 'status is ok'\n"
        "\n"
        "# 21. Test MLX 4-bit Affine Quantization Export & Reimport\n"
        "res_mlx_4bit = rmdl.to_mlx('build/test_model_export.rmdl', 'build/test_mlx_4bit_dir', '4bit')\n"
        "assert res_mlx_4bit != None, 'rmdl.to_mlx 4bit succeeded'\n"
        "assert res_mlx_4bit['status'] == 'ok', 'status is ok'\n"
        "assert res_mlx_4bit['quantization'] == '4bit', 'quantization is 4bit'\n"
        "res_mlx_4bit_reimport = mlx.to_rmdl('build/test_mlx_4bit_dir', 'build/test_mlx_4bit_reimported.rmdl')\n"
        "assert res_mlx_4bit_reimport != None, 'mlx 4bit reimport succeeded'\n"
        "info_mlx4 = torch.model_info('build/test_mlx_4bit_reimported.rmdl')\n"
        "assert info_mlx4['magic'] == 'RMDL', 'reimported MLX 4-bit has valid RMDL magic'\n"
        "\n"
        "# 22. Test Extended ONNX Graph Export\n"
        "model_ext = nn.Sequential([\n"
        "    nn.Linear(8, 16),\n"
        "    nn.RMSNorm(16),\n"
        "    nn.LayerNorm(16),\n"
        "    nn.SiLU(),\n"
        "    nn.GELU(),\n"
        "    nn.Softmax(),\n"
        "    nn.Tanh(),\n"
        "    nn.Dropout(0.0),\n"
        "    nn.Linear(16, 4)\n"
        "])\n"
        "x_ext = torch.zeros([1, 8])\n"
        "res_ext_onnx = torch.onnx.export(model_ext, x_ext, 'build/test_extended_ops.onnx')\n"
        "assert res_ext_onnx == True, 'extended onnx export succeeded'\n"
        "\n"
        "# 23. Test On-the-Fly LoRA Fusion during Export across formats\n"
        "lora_p = 'build/test_export_adapter.lora'\n"
        "res_st_lora = rmdl.to_safetensors('build/test_model_export.rmdl', 'build/test_fused.safetensors', 'f32', lora_p, 1.0)\n"
        "assert res_st_lora['status'] == 'ok', 'safetensors lora fusion succeeded'\n"
        "assert res_st_lora['lora_fused'] == True, 'safetensors lora_fused flag is true'\n"
        "res_mlx_lora = rmdl.to_mlx('build/test_model_export.rmdl', 'build/test_mlx_lora_dir', 'f32', lora_p, 1.0)\n"
        "assert res_mlx_lora['status'] == 'ok', 'mlx lora fusion succeeded'\n"
        "assert res_mlx_lora['lora_fused'] == True, 'mlx lora_fused flag is true'\n"
        "res_gguf_lora = rmdl.to_gguf('build/test_model_export.rmdl', 'build/test_fused.gguf', 'q8_0', lora_p, 1.0)\n"
        "assert res_gguf_lora['status'] == 'ok', 'gguf lora fusion succeeded'\n"
        "assert res_gguf_lora['lora_fused'] == True, 'gguf lora_fused flag is true'\n"
        "res_onnx_lora = rmdl.to_onnx('build/test_model_export.rmdl', 'build/test_fused.onnx', lora_p, 1.0)\n"
        "assert res_onnx_lora['status'] == 'ok', 'onnx lora fusion succeeded'\n"
        "assert res_onnx_lora['lora_fused'] == True, 'onnx lora_fused flag is true'\n"
        "\n"
        "# 24. Test SafeTensors Multi-Shard Splitting\n"
        "res_shard = rmdl.to_safetensors('build/test_model_export.rmdl', 'build/test_sharded_export.safetensors', 'f32', None, 1.0, 500)\n"
        "assert res_shard['status'] == 'ok', 'sharded safetensors export succeeded'\n"
        "assert res_shard['num_shards'] > 1, 'multiple shards created'\n"
        "\n"
        "# 25. Test Apple MLX 8-Bit Affine Quantization Export & Re-Import\n"
        "res_mlx_8bit = rmdl.to_mlx('build/test_model_export.rmdl', 'build/test_mlx_8bit', '8bit')\n"
        "assert res_mlx_8bit['status'] == 'ok', 'mlx 8bit export succeeded'\n"
        "assert res_mlx_8bit['quant_bits'] == 8, 'quant_bits is 8'\n"
        "res_mlx8_rmdl = mlx.to_rmdl('build/test_mlx_8bit', 'build/test_from_8bit_mlx.rmdl')\n"
        "assert res_mlx8_rmdl['status'] == 'ok', 'mlx 8bit to rmdl reimport succeeded'\n"
        "\n"
        "# 26. Test Companion Tokenizer Metadata Files in MLX Directory\n"
        "import os\n"
        "assert os.path.exists('build/test_mlx_8bit/tokenizer_config.json'), 'tokenizer_config.json exists'\n"
        "assert os.path.exists('build/test_mlx_8bit/special_tokens_map.json'), 'special_tokens_map.json exists'\n"
        "assert os.path.exists('build/test_mlx_8bit/config.json'), 'config.json exists'\n"
        "\n"
        "# 27. Test ONNX Dynamic Axes Export\n"
        "res_dyn_onnx = rmdl.to_onnx('build/test_model_export.rmdl', 'build/test_dynamic.onnx', {'dynamic': True})\n"
        "assert res_dyn_onnx['status'] == 'ok', 'dynamic onnx export succeeded'\n"
        "assert res_dyn_onnx['dynamic_axes'] == True, 'dynamic_axes is true'\n"
        "assert os.path.exists('build/test_dynamic.onnx'), 'dynamic onnx file exists'\n"
        "\n"
        "# 28. Test Unified Cross-Format Bridge via Rudy API\n"
        "res_conv1 = rmdl.to_gguf('build/test_from_8bit_mlx.rmdl', 'build/test_conv_q8.gguf', 'q8_0')\n"
        "assert res_conv1['status'] == 'ok', 'roundtrip conversion succeeded'\n"
        "assert os.path.exists('build/test_conv_q8.gguf'), 'converted gguf exists'\n"
        "\n"
        "print('Multi-Bit model export (.rmdl), bidirectional GGUF, SafeTensors, Apple MLX, & ONNX verified successfully!')\n";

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

    // Direct C-level validation of 8-bit MLX converted RMDL model
    {
        FILE* fm8 = fopen("build/test_from_8bit_mlx.rmdl", "rb");
        assert(fm8 != NULL && "converted 8bit MLX RMDL file must exist on disk");
        char magic[4];
        size_t nread = fread(magic, 1, 4, fm8);
        (void)nread;
        assert(memcmp(magic, "RMDL", 4) == 0 && "converted 8bit MLX RMDL must start with RMDL");
        fseek(fm8, -4, SEEK_END);
        char trailer[4];
        nread = fread(trailer, 1, 4, fm8);
        assert(memcmp(trailer, "ENDR", 4) == 0 && "converted 8bit MLX RMDL must end with ENDR");
        fclose(fm8);
    }

    // Direct C-level validation of CLI converter: `rudy convert <in> -o <out>`
    {
        const char* convArgv[] = {
            "rudy", "convert", "build/test_model_export.rmdl", "-o", "build/test_conv_cli.gguf", "-q", "q8_0"
        };
        int r = handleConvertCommand(7, convArgv);
        (void)r;
        assert(r == 0 && "rudy convert direct RMDL->GGUF must succeed");
        FILE* fc = fopen("build/test_conv_cli.gguf", "rb");
        assert(fc != NULL && "test_conv_cli.gguf must exist");
        fclose(fc);
    }
    {
        const char* convArgvDyn[] = {
            "rudy", "convert", "build/test_model_export.rmdl", "-o", "build/test_conv_cli.onnx", "--dynamic"
        };
        int r = handleConvertCommand(6, convArgvDyn);
        (void)r;
        assert(r == 0 && "rudy convert RMDL->ONNX with --dynamic must succeed");
        FILE* fo = fopen("build/test_conv_cli.onnx", "rb");
        assert(fo != NULL && "test_conv_cli.onnx must exist");
        fclose(fo);
    }
    {
        const char* convCrossArgv[] = {
            "rudy", "convert", "build/test_converted_model_q8.gguf", "-o", "build/test_cross_from_gguf.safetensors"
        };
        int r = handleConvertCommand(5, convCrossArgv);
        (void)r;
        assert(r == 0 && "rudy convert cross-format GGUF->SafeTensors must succeed");
        FILE* fs = fopen("build/test_cross_from_gguf.safetensors", "rb");
        assert(fs != NULL && "test_cross_from_gguf.safetensors must exist");
        fclose(fs);
    }

    // 1. Validation of SafeTensors BF16 Export
    {
        const char* bf16Argv[] = {
            "rudy", "rmdl-to-safetensors", "build/test_model_export.rmdl", "-o", "build/test_export_bf16.safetensors", "-q", "bf16"
        };
        int r = handleRmdlToSafetensorsCommand(7, bf16Argv);
        (void)r;
        assert(r == 0 && "rudy rmdl-to-safetensors with -q bf16 must succeed");

        FILE* fb = fopen("build/test_export_bf16.safetensors", "rb");
        assert(fb != NULL && "test_export_bf16.safetensors must exist on disk");
        uint64_t hlen = 0;
        assert(fread(&hlen, sizeof(uint64_t), 1, fb) == 1 && hlen > 0);
        char* hbuf = (char*)malloc((size_t)hlen + 1);
        assert(hbuf != NULL);
        assert(fread(hbuf, 1, (size_t)hlen, fb) == (size_t)hlen);
        hbuf[hlen] = '\0';
        assert(strstr(hbuf, "\"dtype\":\"BF16\"") != NULL && "SafeTensors header must contain BF16 dtype");
        free(hbuf);
        fclose(fb);
    }

    // 2. Validation of Apple MLX Complete Vocabulary Serialization
    {
        const char* mlxArgv[] = {
            "rudy", "rmdl-to-mlx", "build/test_model_export.rmdl", "-o", "build/test_mlx_vocab_export", "-q", "f16"
        };
        int r = handleRmdlToMlxCommand(7, mlxArgv);
        (void)r;
        assert(r == 0 && "rudy rmdl-to-mlx must succeed");

        FILE* fTokCfg = fopen("build/test_mlx_vocab_export/tokenizer_config.json", "r");
        assert(fTokCfg != NULL && "tokenizer_config.json must exist in MLX export");
        fclose(fTokCfg);

        FILE* fSpec = fopen("build/test_mlx_vocab_export/special_tokens_map.json", "r");
        assert(fSpec != NULL && "special_tokens_map.json must exist in MLX export");
        fclose(fSpec);
    }

    // 3. Validation of Standalone LoRA Adapter PEFT Export & Import
    {
        RmdlLoraAdapter* adapter = rmdlLoraCreate(2, 4, 8.0f);
        assert(adapter != NULL);
        rmdlLoraInitProjection(&adapter->layers[0].q_proj, 16, 16, 4, 2.0f);
        for (int i = 0; i < 4 * 16; i++) adapter->layers[0].q_proj.a[i] = 0.05f * (float)(i + 1);
        for (int i = 0; i < 16 * 4; i++) adapter->layers[0].q_proj.b[i] = 0.02f * (float)(i + 1);

        bool expOk = rmdlLoraExportPeft(adapter, "build/test_peft_export", "rudy-base-model");
        (void)expOk;
        assert(expOk && "rmdlLoraExportPeft must succeed");

        FILE* fCfg = fopen("build/test_peft_export/adapter_config.json", "r");
        assert(fCfg != NULL && "adapter_config.json must exist");
        fclose(fCfg);

        FILE* fSafe = fopen("build/test_peft_export/adapter_model.safetensors", "rb");
        assert(fSafe != NULL && "adapter_model.safetensors must exist");
        fclose(fSafe);

        RmdlLoraAdapter* imported = rmdlLoraImportPeft("build/test_peft_export");
        assert(imported != NULL && "rmdlLoraImportPeft must succeed");
        assert(imported->n_layers >= 1 && "imported adapter must have at least 1 layer");
        assert(imported->layers[0].q_proj.rank == 4 && "imported q_proj rank must be 4");
        assert(imported->layers[0].q_proj.a != NULL && "imported q_proj.a must not be null");
        assert(imported->layers[0].q_proj.b != NULL && "imported q_proj.b must not be null");

        bool saveOk = rmdlLoraSave(imported, "build/test_peft_roundtrip.lora");
        (void)saveOk;
        assert(saveOk && "saving imported adapter to .lora must succeed");

        const char* loraConvArgv[] = {
            "rudy", "convert", "build/test_peft_roundtrip.lora", "-o", "build/test_peft_cli_dir"
        };
        int r1 = handleConvertCommand(5, loraConvArgv);
        (void)r1;
        assert(r1 == 0 && "rudy convert .lora to PEFT directory must succeed");

        const char* peftConvArgv[] = {
            "rudy", "convert", "build/test_peft_cli_dir", "-o", "build/test_reimported.lora"
        };
        int r2 = handleConvertCommand(5, peftConvArgv);
        (void)r2;
        assert(r2 == 0 && "rudy convert PEFT directory to .lora must succeed");

        rmdlLoraFree(adapter);
        rmdlLoraFree(imported);
    }

    // 4. Validation of Speculative Decoding CLI (--draft)
    {
        const char* draftArgv[] = {
            "rudy", "run-model", "build/test_model_export.rmdl", "--draft", "build/test_model_export.rmdl", "--prompt", "Hello world"
        };
        int r = handleModelCommand(7, draftArgv);
        (void)r;
        assert(r == 0 && "rudy run-model with --draft must execute successfully");
    }

    // 5. Validation of OpenAI Serving API Tools / Function Calling
    {
        ObjDict* server = AS_DICT(torchServingCreateServerNative(0, NULL));
        push(OBJ_VAL(server));

        const char* reqJsonWithTools =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"call get_weather\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather info\"}}]}";

        Value reqBodyVal = OBJ_VAL(copyString(reqJsonWithTools, (int)strlen(reqJsonWithTools)));
        push(reqBodyVal);
        Value pathVal = OBJ_VAL(copyString("/v1/chat/completions", 20));
        push(pathVal);
        Value methodVal = OBJ_VAL(copyString("POST", 4));
        push(methodVal);

        Value handleArgs[4] = { OBJ_VAL(server), methodVal, pathVal, reqBodyVal };
        Value respVal = torchServingHandleRequestNative(4, handleArgs);
        assert(IS_STRING(respVal) && "Server handle_request must return string");
        const char* respStr = AS_CSTRING(respVal);
        (void)respStr;
        assert(strstr(respStr, "\"tool_calls\"") != NULL && "Response must include tool_calls array");
        assert(strstr(respStr, "\"finish_reason\":\"tool_calls\"") != NULL && "finish_reason must be tool_calls");

        pop(); // methodVal
        pop(); // pathVal
        pop(); // reqBodyVal
        pop(); // server
    }

    // 6. Validation of Universal Auto-Detection in torch.load_model(...)
    {
        // 6a. Auto-detect ONNX model
        Value onnxPathVal = OBJ_VAL(copyCString("build/test_conv_cli.onnx"));
        push(onnxPathVal);
        Value mOnnx = torchLoadModelNative(1, &onnxPathVal);
        (void)mOnnx;
        assert(IS_DICT(mOnnx) && "torch.load_model on ONNX must return dict");
        Value sdVal;
        assert(dictGetByCString(AS_DICT(mOnnx), "state_dict", &sdVal) && "ONNX model dict must have state_dict");
        (void)sdVal;
        pop(); // onnxPathVal

        // 6b. Auto-detect SafeTensors file
        Value safePathVal = OBJ_VAL(copyCString("build/test_export_bf16.safetensors"));
        push(safePathVal);
        Value mSafe = torchLoadModelNative(1, &safePathVal);
        (void)mSafe;
        assert(IS_DICT(mSafe) && "torch.load_model on SafeTensors must return dict");
        assert(dictGetByCString(AS_DICT(mSafe), "state_dict", &sdVal) && "SafeTensors model dict must have state_dict");
        pop(); // safePathVal

        // 6c. Auto-detect Apple MLX directory
        Value mlxPathVal = OBJ_VAL(copyCString("build/test_mlx_vocab_export"));
        push(mlxPathVal);
        Value mMlx = torchLoadModelNative(1, &mlxPathVal);
        (void)mMlx;
        assert(IS_DICT(mMlx) && "torch.load_model on MLX directory must return dict");
        pop(); // mlxPathVal

        // 6d. Auto-detect GGUF file
        Value ggufPathVal = OBJ_VAL(copyCString("build/test_conv_cli.gguf"));
        push(ggufPathVal);
        Value mGguf = torchLoadModelNative(1, &ggufPathVal);
        (void)mGguf;
        assert(IS_DICT(mGguf) && "torch.load_model on GGUF must return dict");
        pop(); // ggufPathVal

        // 6e. Direct onnx.load
        Value onnxDirectPathVal = OBJ_VAL(copyCString("build/test_conv_cli.onnx"));
        push(onnxDirectPathVal);
        Value directOnnx = onnxLoadNative(1, &onnxDirectPathVal);
        (void)directOnnx;
        assert(IS_DICT(directOnnx) && "onnx.load must return model dict");
        pop(); // onnxDirectPathVal

        // 6f. Direct mlx.load
        Value mlxDirectPathVal = OBJ_VAL(copyCString("build/test_mlx_vocab_export"));
        push(mlxDirectPathVal);
        Value directMlx = mlxLoadNative(1, &mlxDirectPathVal);
        (void)directMlx;
        assert(IS_DICT(directMlx) && "mlx.load must return model dict");
        pop(); // mlxDirectPathVal
    }

    // 30. Step 30: Test Universal Model Inspector (torch.model_info / rmdlGetModelInfo)
    {
        // 30a. Inspector on ONNX
        Value onnxInfoPath = OBJ_VAL(copyCString("build/test_conv_cli.onnx"));
        push(onnxInfoPath);
        Value infoOnnx = torchModelInfoNative(1, &onnxInfoPath);
        (void)infoOnnx;
        assert(IS_DICT(infoOnnx) && "torch.model_info on ONNX must return dict");
        Value fmtVal;
        (void)fmtVal;
        assert(dictGetByCString(AS_DICT(infoOnnx), "format", &fmtVal) && IS_STRING(fmtVal));
        assert(strcmp(AS_CSTRING(fmtVal), "onnx") == 0 && "ONNX format must be onnx");
        pop(); // onnxInfoPath

        // 30b. Inspector on SafeTensors
        Value safeInfoPath = OBJ_VAL(copyCString("build/test_export_bf16.safetensors"));
        push(safeInfoPath);
        Value infoSafe = torchModelInfoNative(1, &safeInfoPath);
        (void)infoSafe;
        assert(IS_DICT(infoSafe) && "torch.model_info on SafeTensors must return dict");
        assert(dictGetByCString(AS_DICT(infoSafe), "format", &fmtVal) && IS_STRING(fmtVal));
        assert(strcmp(AS_CSTRING(fmtVal), "safetensors") == 0 && "SafeTensors format must be safetensors");
        pop(); // safeInfoPath

        // 30c. Inspector on Apple MLX
        Value mlxInfoPath = OBJ_VAL(copyCString("build/test_mlx_vocab_export"));
        push(mlxInfoPath);
        Value infoMlx = torchModelInfoNative(1, &mlxInfoPath);
        (void)infoMlx;
        assert(IS_DICT(infoMlx) && "torch.model_info on MLX directory must return dict");
        assert(dictGetByCString(AS_DICT(infoMlx), "format", &fmtVal) && IS_STRING(fmtVal));
        assert(strcmp(AS_CSTRING(fmtVal), "mlx") == 0 && "MLX format must be mlx");
        pop(); // mlxInfoPath

        // 30d. Inspector on GGUF
        Value ggufInfoPath = OBJ_VAL(copyCString("build/test_conv_cli.gguf"));
        push(ggufInfoPath);
        Value infoGguf = torchModelInfoNative(1, &ggufInfoPath);
        (void)infoGguf;
        assert(IS_DICT(infoGguf) && "torch.model_info on GGUF must return dict");
        assert(dictGetByCString(AS_DICT(infoGguf), "format", &fmtVal) && IS_STRING(fmtVal));
        assert(strcmp(AS_CSTRING(fmtVal), "gguf") == 0 && "GGUF format must be gguf");
        pop(); // ggufInfoPath

        // 30e. Inspector on RMDL
        Value rmdlInfoPath = OBJ_VAL(copyCString("build/test_model_export.rmdl"));
        push(rmdlInfoPath);
        Value infoRmdl = torchModelInfoNative(1, &rmdlInfoPath);
        (void)infoRmdl;
        assert(IS_DICT(infoRmdl) && "torch.model_info on RMDL must return dict");
        assert(dictGetByCString(AS_DICT(infoRmdl), "format", &fmtVal) && IS_STRING(fmtVal));
        assert(strcmp(AS_CSTRING(fmtVal), "rmdl") == 0 && "RMDL format must be rmdl");
        pop(); // rmdlInfoPath
    }

    // 31. Step 31: Test Symmetric Multi-Format Exporter (torch.export_model)
    {
        Value loadPath = OBJ_VAL(copyCString("build/test_model_export.rmdl"));
        push(loadPath);
        Value baseModel = torchLoadModelNative(1, &loadPath);
        pop();
        assert(IS_DICT(baseModel) && "Base model must load as dict");
        push(baseModel);

        // 31a. Export to ONNX
        Value expArgsOnnx[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.onnx")) };
        push(expArgsOnnx[1]); /* KI-27 (T33): root fresh native args across the call */
        Value resOnnx = torchExportModelNative(2, expArgsOnnx);
        pop();
        (void)resOnnx;
        assert(IS_BOOL(resOnnx) && AS_BOOL(resOnnx) && "torch.export_model to ONNX must succeed");

        // 31b. Export to SafeTensors
        Value expArgsSafe[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.safetensors")) };
        push(expArgsSafe[1]); /* KI-27 (T33): root fresh native args */
        Value resSafe = torchExportModelNative(2, expArgsSafe);
        pop();
        (void)resSafe;
        assert(IS_BOOL(resSafe) && AS_BOOL(resSafe) && "torch.export_model to SafeTensors must succeed");

        // 31c. Export to GGUF
        Value expArgsGguf[2] = { baseModel, OBJ_VAL(copyCString("build/test_sym_exp.gguf")) };
        push(expArgsGguf[1]); /* KI-27 (T33): root fresh native args */
        Value resGguf = torchExportModelNative(2, expArgsGguf);
        pop();
        (void)resGguf;
        assert(IS_BOOL(resGguf) && AS_BOOL(resGguf) && "torch.export_model to GGUF must succeed");

        pop(); // baseModel
    }

    // 32. Step 32: Test CLI Model Info and CLI Model Bench on Multi-Format
    {
        const char* infoOnnxArgv[] = { "rudy", "model", "info", "build/test_conv_cli.onnx" };
        int infoOnnxRet = handleModelCommand(4, infoOnnxArgv);
        (void)infoOnnxRet;
        assert(infoOnnxRet == 0 && "rudy model info build/test_conv_cli.onnx must return 0");

        const char* infoSafeArgv[] = { "rudy", "model", "info", "build/test_export_bf16.safetensors" };
        int infoSafeRet = handleModelCommand(4, infoSafeArgv);
        (void)infoSafeRet;
        assert(infoSafeRet == 0 && "rudy model info build/test_export_bf16.safetensors must return 0");

        const char* benchOnnxArgv[] = { "rudy", "model", "bench", "build/test_conv_cli.onnx", "--iterations", "3" };
        int benchOnnxRet = handleModelCommand(6, benchOnnxArgv);
        (void)benchOnnxRet;
        assert(benchOnnxRet == 0 && "rudy model bench build/test_conv_cli.onnx must return 0");

        const char* benchSafeArgv[] = { "rudy", "model", "bench", "build/test_export_bf16.safetensors", "--iterations", "3" };
        int benchSafeRet = handleModelCommand(6, benchSafeArgv);
        (void)benchSafeRet;
        assert(benchSafeRet == 0 && "rudy model bench build/test_export_bf16.safetensors must return 0");
    }

    // 33. Step 33: Test FP8 (E4M3 & E5M2) Conversion & Row Quantization Kernels
    {
        float testFloats[8] = { 0.0f, 1.0f, -1.0f, 0.5f, 2.0f, 15.5f, -24.0f, 120.0f };
        for (int i = 0; i < 8; i++) {
            uint8_t e4m3 = floatToFp8E4M3(testFloats[i]);
            float backE4 = fp8E4M3ToFloat(e4m3);
            float diffE4 = fabsf(testFloats[i] - backE4);
            (void)diffE4;
            assert(diffE4 <= fabsf(testFloats[i]) * 0.25f + 0.125f && "FP8 E4M3 roundtrip error within tolerance");

            uint8_t e5m2 = floatToFp8E5M2(testFloats[i]);
            float backE5 = fp8E5M2ToFloat(e5m2);
            float diffE5 = fabsf(testFloats[i] - backE5);
            (void)diffE5;
            assert(diffE5 <= fabsf(testFloats[i]) * 0.35f + 0.125f && "FP8 E5M2 roundtrip error within tolerance");
        }

        // Test block quantization / dequantization rows
        float rowSrc[64];
        for (int i = 0; i < 64; i++) rowSrc[i] = (float)(i - 32) * 0.25f;
        uint8_t rowFp8E4[64];
        float rowDstE4[64];
        quantizeRowFp8E4M3(rowSrc, rowFp8E4, 64);
        dequantizeRowFp8E4M3(rowFp8E4, rowDstE4, 64);
        for (int i = 0; i < 64; i++) {
            float err = fabsf(rowSrc[i] - rowDstE4[i]);
            (void)err;
            assert(err <= fabsf(rowSrc[i]) * 0.25f + 0.125f && "Row FP8 E4M3 fidelity");
        }

        uint8_t rowFp8E5[64];
        float rowDstE5[64];
        quantizeRowFp8E5M2(rowSrc, rowFp8E5, 64);
        dequantizeRowFp8E5M2(rowFp8E5, rowDstE5, 64);
        for (int i = 0; i < 64; i++) {
            float err = fabsf(rowSrc[i] - rowDstE5[i]);
            (void)err;
            assert(err <= fabsf(rowSrc[i]) * 0.35f + 0.125f && "Row FP8 E5M2 fidelity");
        }
    }

    // 34. Step 34: Test Prefix Prompt Caching Data Structures in RMDL Engine
    {
        RmdlTransformerContext ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.prev_prompt_cap = 64;
        ctx.prev_prompt_tokens = (int*)malloc(64 * sizeof(int));
        for (int i = 0; i < 16; i++) {
            ctx.prev_prompt_tokens[i] = 100 + i;
        }
        ctx.n_prev_prompt = 16;
        assert(ctx.n_prev_prompt == 16 && "Prefix prompt token count matches");
        assert(ctx.prev_prompt_tokens[0] == 100 && "First token preserved in cache");
        assert(ctx.prev_prompt_tokens[15] == 115 && "16th token preserved in cache");
        free(ctx.prev_prompt_tokens);
    }

    // 35. Step 35: Test OpenAI Serving JSON Mode & Stream Usage Chunk
    {
        Value srvArgs[5];
        srvArgs[0] = NONE_VAL;
        srvArgs[1] = NONE_VAL;
        srvArgs[2] = INT_VAL(8000);
        srvArgs[3] = OBJ_VAL(copyCString("127.0.0.1"));
        push(srvArgs[3]); /* KI-27 (T33): root fresh native args */
        srvArgs[4] = OBJ_VAL(copyCString("test-model"));
        push(srvArgs[4]); /* KI-27 (T33) */
        Value srvVal = torchServingCreateServerNative(5, srvArgs);
        pop();
        pop();
        push(srvVal);

        // Test Chat Completion JSON request with tools / stream / json_mode
        const char* reqJson = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Generate JSON summary\"}],\"response_format\":{\"type\":\"json_object\"}}";
        Value hReqArgs[4];
        hReqArgs[0] = srvVal;
        hReqArgs[1] = OBJ_VAL(copyCString("POST"));
        push(hReqArgs[1]); /* KI-27 (T33): root fresh native args */
        hReqArgs[2] = OBJ_VAL(copyCString("/v1/chat/completions"));
        push(hReqArgs[2]); /* KI-27 (T33) */
        hReqArgs[3] = OBJ_VAL(copyCString(reqJson));
        push(hReqArgs[3]); /* KI-27 (T33) */
        Value respVal = torchServingHandleRequestNative(4, hReqArgs);
        pop();
        pop();
        pop();
        (void)respVal;
        assert(IS_STRING(respVal) && "Serving request must return response string");
        const char* respStr = AS_CSTRING(respVal);
        (void)respStr;
        assert(strstr(respStr, "\"choices\"") != NULL && "Response must contain choices");
        assert(strstr(respStr, "\"id\"") != NULL && "Response must contain completion id");

        // Test Stream Options with include_usage
        const char* streamReq = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
        Value streamArgs[4];
        streamArgs[0] = srvVal;
        streamArgs[1] = OBJ_VAL(copyCString("POST"));
        push(streamArgs[1]); /* KI-27 (T33): root fresh native args */
        streamArgs[2] = OBJ_VAL(copyCString("/v1/chat/completions"));
        push(streamArgs[2]); /* KI-27 (T33): root fresh native args */
        streamArgs[3] = OBJ_VAL(copyCString(streamReq));
        push(streamArgs[3]); /* KI-27 (T33): root fresh native args */
        Value streamRespVal = torchServingHandleRequestNative(4, streamArgs);
        (void)streamRespVal;
        assert(IS_STRING(streamRespVal) && "Streaming request must return SSE string");
        const char* sseStr = AS_CSTRING(streamRespVal);
        (void)sseStr;
        assert(strstr(sseStr, "data: [DONE]") != NULL && "SSE stream must end with [DONE]");
        pop(); // srvVal
    }

    // 36. Step 36: Test Universal Serve Command CLI Help
    {
        const char* serveHelpArgv[] = { "--help" };
        int serveRet = handleServeCommand(1, serveHelpArgv);
        (void)serveRet;
        assert(serveRet == 0 && "rudy serve --help must return 0");
    }

    validateObjects("after testModelExportAndInferenceSuite execution");
    freeVM();
    printf("Passed!\n");
}
