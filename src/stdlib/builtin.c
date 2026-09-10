#include "rudy/builtin_internal.h"
#include "rudy/ai_autoheal_engine.h"

#include "rudy/gpu.h"
#include "rudy/jit.h"
#include "rudy/nn.h"
#include "rudy/gguf.h"
#include "rudy/ai_gguf_converter.h"
#include "rudy/ai_rmdl_to_gguf.h"
#include "rudy/mobile.h"
#include "rudy/mobile_toolchain.h"
#include "rudy/webgpu.h"
#include "rudy/torch.h"
#include "rudy/psutil.h"
#include "rudy/http_server.h"
#include "rudy/protobuf.h"
#include "rudy/grpc.h"
#include "rudy/vectordb.h"
#include "rudy/onnx_engine.h"
#include "rudy/hermes_bridge.h"
#include "rudy/hot_reload.h"
#include "rudy/lua_bridge.h"
#include "rudy/python_bridge.h"
#include "rudy/rust_bridge.h"
#include "rudy/zig_bridge.h"
#include "rudy/ruby_bridge.h"
#include "rudy/lisp_bridge.h"
#include "rudy/julia_bridge.h"
#include "rudy/go_bridge.h"
#include "rudy/transpile_bridges.h"
#include "rudy/r_bridge.h"
#include "rudy/prolog_bridge.h"
#include "rudy/csharp_bridge.h"
#include "rudy/php_bridge.h"
#include "rudy/elixir_bridge.h"
#include "rudy/haskell_bridge.h"
#include "rudy/clojure_bridge.h"
#include "rudy/graph_bridges.h"
#include "rudy/cuda_bridge.h"
#include "rudy/shell_bridge.h"
#include "rudy/database.h"
#include "rudy/pkg_manager.h"
#include "rudy/web_framework.h"
#include "rudy/lsp_server.h"
#include "rudy/llm_pipeline.h"
#include "rudy/edge_worker.h"
#include "rudy/test_framework.h"
#include "rudy/react_engine.h"
#include "rudy/semantic_ast_embed.h"
#include "rudy/e2e_runner.h"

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
