#include "rudy/stdlib/builtin_internal.h"
#include "rudy/ai/ai_autoheal_engine.h"
#include "rudy/ai/ai_rsi_engine.h"

#include "rudy/runtime/gpu.h"
#include "rudy/runtime/jit.h"
#include "rudy/ai/nn.h"
#include "rudy/ai/gguf.h"
#include "rudy/ai/ai_gguf_converter.h"
#include "rudy/ai/ai_rmdl_to_gguf.h"
#include "rudy/ai/ai_rmdl_to_safetensors.h"
#include "rudy/ai/ai_rmdl_to_mlx.h"
#include "rudy/ai/onnx_import.h"
#include "rudy/ai/ai_mlx_converter.h"
#include "rudy/tooling/mobile.h"
#include "rudy/tooling/mobile_toolchain.h"
#include "rudy/polyglot/webgpu.h"
#include "rudy/ai/torch.h"
#include "rudy/core/psutil.h"
#include "rudy/web/http_server.h"
#include "rudy/web/protobuf.h"
#include "rudy/web/grpc.h"
#include "rudy/ai/vectordb.h"
#include "rudy/ai/onnx_engine.h"
#include "rudy/polyglot/hermes_bridge.h"
#include "rudy/runtime/hot_reload.h"
#include "rudy/polyglot/lua_bridge.h"
#include "rudy/polyglot/python_bridge.h"
#include "rudy/polyglot/rust_bridge.h"
#include "rudy/polyglot/zig_bridge.h"
#include "rudy/polyglot/ruby_bridge.h"
#include "rudy/polyglot/lisp_bridge.h"
#include "rudy/polyglot/julia_bridge.h"
#include "rudy/polyglot/go_bridge.h"
#include "rudy/polyglot/transpile_bridges.h"
#include "rudy/polyglot/r_bridge.h"
#include "rudy/polyglot/prolog_bridge.h"
#include "rudy/polyglot/csharp_bridge.h"
#include "rudy/polyglot/php_bridge.h"
#include "rudy/polyglot/elixir_bridge.h"
#include "rudy/polyglot/haskell_bridge.h"
#include "rudy/polyglot/clojure_bridge.h"
#include "rudy/polyglot/graph_bridges.h"
#include "rudy/polyglot/cuda_bridge.h"
#include "rudy/polyglot/shell_bridge.h"
#include "rudy/stdlib/database.h"
#include "rudy/tooling/pkg_manager.h"
#include "rudy/web/web_framework.h"
#include "rudy/tooling/lsp_server.h"
#include "rudy/ai/llm_pipeline.h"
#include "rudy/enterprise/edge_worker.h"
#include "rudy/tooling/test_framework.h"
#include "rudy/web/react_engine.h"
#include "rudy/ai/semantic_ast_embed.h"
#include "rudy/tooling/e2e_runner.h"

void defineNativeInTable(Table* table, const char* name, NativeFn function, int arity) {
    push(OBJ_VAL(copyString(name, (int)strlen(name))));
    push(OBJ_VAL(newNative(function, name, arity)));
    tableSet(table, AS_STRING(vm.stackTop[-2]), vm.stackTop[-1]);
    pop();
    pop();
}

ObjModule* getOrCreateModule(const char* name) {
    ObjString* modName = copyString(name, (int)strlen(name));
    // GC discipline: root modName across newModule()/tableSet(), both of
    // which can trigger a collection that would otherwise sweep the still
    // unanchored key string (use-after-free manifesting as a missing module
    // entry in later VM lifetimes sharing the process).
    push(OBJ_VAL(modName));
    Value modVal;
    if (tableGet(&vm.modules, modName, &modVal)) {
        pop();
        return AS_MODULE(modVal);
    }
    ObjModule* module = newModule(modName);
    push(OBJ_VAL(module));
    tableSet(&vm.modules, modName, OBJ_VAL(module));
    {   /* B-7: mark modules backed by native built-ins. The import loader must
         * never execute a working-directory file into one of these, or a local
         * "os.rdy" would run inside the built-in "os" namespace. */
        ObjString* builtinKey = copyString("__builtin_module__", 18);
        push(OBJ_VAL(builtinKey));
        tableSet(&module->globals, builtinKey, BOOL_VAL(true));
        pop();
    }
    pop();
    pop();
    return module;
}

void registerStandardModules(void) {
    registerBuiltinMath();
    registerBuiltinJson();
    registerBuiltinOsSys();
    registerBuiltinTensorGpu();
    registerBuiltinNet();
    registerBuiltinFfi();
    registerBuiltinCrypto();
    registerBuiltinSqlite();
    registerBuiltinText();
    registerBuiltinConcurrency();
    registerBuiltinBridges();
    registerBuiltinPolyglot();
    registerBuiltinStdlibSys();
    registerBuiltinStdlibData();
    registerBuiltinStdlibFormats();
    registerBuiltinEnterprise();
    registerBuiltinStdlibExt();
    registerBuiltinReflect();
    registerBuiltinRe();
    registerBuiltinArgparse();
    registerBuiltinUrl();
    registerBuiltinGlob();
    registerBuiltinUnittest();
    registerBuiltinTraceback();
    registerBuiltinReact();
    registerBuiltinAutoHeal();
    registerBuiltinRsi();
    registerBuiltinSemanticAstEmbed();
    registerBuiltinE2ERunner();

    // 66b. nn & optim modules
    ObjModule* nnMod = getOrCreateModule("nn");
    defineNativeInTable(&nnMod->globals, "Linear", nnLinearNative, -1);
    defineNativeInTable(&nnMod->globals, "Sequential", nnSequentialNative, 1);
    defineNativeInTable(&nnMod->globals, "ReLU", nnReLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Sigmoid", nnSigmoidNative, -1);
    defineNativeInTable(&nnMod->globals, "Tanh", nnTanhNative, -1);
    defineNativeInTable(&nnMod->globals, "Softmax", nnSoftmaxNative, -1);
    defineNativeInTable(&nnMod->globals, "SiLU", nnSiLUNative, -1);
    defineNativeInTable(&nnMod->globals, "Identity", nnIdentityNative, -1);
    defineNativeInTable(&nnMod->globals, "mse_loss", nnMSELossNative, 2);
    defineNativeInTable(&nnMod->globals, "cross_entropy", nnCrossEntropyLossNative, 2);
    defineNativeInTable(&nnMod->globals, "bce_loss", nnBCELossNative, 2);
    defineNativeInTable(&nnMod->globals, "bce_with_logits_loss", nnBCEWithLogitsLossNative, 2);
    defineNativeInTable(&nnMod->globals, "BCEWithLogitsLoss", nnBCEWithLogitsLossNative, -1);

    ObjModule* optimMod = getOrCreateModule("optim");
    defineNativeInTable(&optimMod->globals, "SGD", optimSGDNative, -1);
    defineNativeInTable(&optimMod->globals, "Adam", optimAdamNative, -1);

    // 67. gguf module
    ObjModule* ggufMod = getOrCreateModule("gguf");
    defineNativeInTable(&ggufMod->globals, "load", ggufLoadNative, -1);
    defineNativeInTable(&ggufMod->globals, "create_mock", ggufCreateMockNative, -1);
    defineNativeInTable(&ggufMod->globals, "is_available", ggufIsAvailableNative, 0);
    defineNativeInTable(&ggufMod->globals, "supported_quants", ggufSupportedQuantsNative, 0);
    defineNativeInTable(&ggufMod->globals, "to_rmdl", ggufToRmdlNative, -1);
    defineNativeInTable(&ggufMod->globals, "convert_to_rmdl", ggufToRmdlNative, -1);
    defineNativeInTable(&ggufMod->globals, "from_rmdl", ggufFromRmdlNative, -1);
    defineNativeInTable(&ggufMod->globals, "convert_from_rmdl", ggufFromRmdlNative, -1);

    // 68. rmdl module
    ObjModule* rmdlMod = getOrCreateModule("rmdl");
    defineNativeInTable(&rmdlMod->globals, "to_gguf", rmdlToGgufNative, -1);
    defineNativeInTable(&rmdlMod->globals, "convert_to_gguf", rmdlToGgufNative, -1);
    defineNativeInTable(&rmdlMod->globals, "to_safetensors", rmdlToSafetensorsNative, -1);
    defineNativeInTable(&rmdlMod->globals, "to_mlx", rmdlToMlxNative, -1);
    defineNativeInTable(&rmdlMod->globals, "to_onnx", rmdlToOnnxNative, -1);

    // 68b. safetensors & mlx converters to rmdl & from rmdl
    ObjModule* safeMod = getOrCreateModule("safetensors");
    defineNativeInTable(&safeMod->globals, "to_rmdl", safetensorsToRmdlNative, -1);
    defineNativeInTable(&safeMod->globals, "convert_to_rmdl", safetensorsToRmdlNative, -1);
    defineNativeInTable(&safeMod->globals, "from_rmdl", safetensorsFromRmdlNative, -1);

    ObjModule* mlxMod = getOrCreateModule("mlx");
    defineNativeInTable(&mlxMod->globals, "to_rmdl", mlxToRmdlNative, -1);
    defineNativeInTable(&mlxMod->globals, "convert_to_rmdl", mlxToRmdlNative, -1);
    defineNativeInTable(&mlxMod->globals, "from_rmdl", mlxFromRmdlNative, -1);
    defineNativeInTable(&mlxMod->globals, "load", mlxLoadNative, -1);

    ObjModule* onnxMod = getOrCreateModule("onnx");
    defineNativeInTable(&onnxMod->globals, "from_rmdl", onnxFromRmdlNative, -1);
    defineNativeInTable(&onnxMod->globals, "to_rmdl", onnxToRmdlNative, -1);
    defineNativeInTable(&onnxMod->globals, "load", onnxLoadNative, 1);

    // 68. mobile module
    ObjModule* mobileMod = getOrCreateModule("mobile");
    defineNativeInTable(&mobileMod->globals, "platform", mobilePlatformNative, 0);
    defineNativeInTable(&mobileMod->globals, "is_mobile", mobileIsMobileNative, 0);
    defineNativeInTable(&mobileMod->globals, "show_toast", mobileShowToastNative, 1);
    defineNativeInTable(&mobileMod->globals, "vibrate", mobileVibrateNative, -1);
    defineNativeInTable(&mobileMod->globals, "battery_level", mobileGetBatteryNative, 0);
    defineNativeInTable(&mobileMod->globals, "screen_size", mobileScreenSizeNative, 0);
    defineNativeInTable(&mobileMod->globals, "camera_capture", mobileCameraCaptureNative, -1);
    defineNativeInTable(&mobileMod->globals, "init", mobileToolchainInitNative, -1);
    defineNativeInTable(&mobileMod->globals, "build", mobileToolchainBuildNative, -1);
    defineNativeInTable(&mobileMod->globals, "generate_bridges", mobileToolchainGenBridgesNative, -1);

    // 69. webgpu module
    ObjModule* webgpuMod = getOrCreateModule("webgpu");
    defineNativeInTable(&webgpuMod->globals, "is_available", webgpuIsAvailableNative, 0);
    defineNativeInTable(&webgpuMod->globals, "request_adapter", webgpuRequestAdapterNative, 0);
    defineNativeInTable(&webgpuMod->globals, "create_buffer", webgpuCreateBufferNative, -1);
    defineNativeInTable(&webgpuMod->globals, "create_shader_module", webgpuCreateShaderNative, 1);
    defineNativeInTable(&webgpuMod->globals, "dispatch_compute", webgpuDispatchComputeNative, -1);
    defineNativeInTable(&webgpuMod->globals, "read_buffer", webgpuReadBufferNative, 1);
    defineNativeInTable(&webgpuMod->globals, "write_buffer", webgpuWriteBufferNative, -1);
    defineNativeInTable(&webgpuMod->globals, "is_native", webgpuIsNativeNative, 0);

    // 70. torch module (PyTorch ecosystem)
    registerTorchModule();

    // 71. psutil module (Process & System Telemetry)
    initPsutilModule();

    // 100. SQL & NoSQL Database Engine Suite (postgres, mysql, redis, mongo, cassandra, neo4j)
    initDatabaseModules();

    // 101. Native LLM Inference & RAG AI Pipeline (llm, ai, rag)
    initLlmPipelineModules();

    // 102. Rudy Package Manager module
    createPkgModule();

    // 103. Rudy Web Framework module
    createWebModule();

    // 104. Language Server Protocol module
    createLspModule();

    // 105. SSL & Native TLS module
    createSslModule();

    // 106. Cloudflare Workers & Serverless Edge module
    createEdgeModule();
}

void registerBuiltins(void) {
    registerBuiltinCore();
    registerStandardModules();
}

void initBuiltins(void) {
    registerBuiltins();
}
