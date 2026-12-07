cmake_minimum_required(VERSION 3.10)
project(rudy C CXX)
# Rudy Programming Language (RudyLang)
# Developed by Rudy Hermawan <hrudy715@gmail.com>

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED OFF)

# H-2: Allow CI to enable -Werror via -DRUDY_WERROR=ON without breaking local builds.
option(RUDY_WERROR "Treat all compiler warnings as errors (used by CI)" OFF)

if(MSVC)
    add_compile_options(/W4 /D_CRT_SECURE_NO_WARNINGS /openmp)
    add_compile_options("$<$<CONFIG:Release>:/Ox;/Ot;/Oi;/Oy;/GL;/GS-;/arch:AVX2;/fp:fast>")
    add_link_options("$<$<CONFIG:Release>:/LTCG;/OPT:REF;/OPT:ICF>")
    if(RUDY_WERROR)
        add_compile_options(/WX)
    endif()
else()
    # Strictness debt status (first documented 2026-10-23, PAID IN FULL):
    # all six original warning classes are fixed at the source (129 sites:
    # dead locals, tautological array-name checks, single-line if-chains,
    # CUDA/OpenMP/AVX2-gated locals, unchecked fread/system returns, dead or
    # superseded statics) and every global -Wno-* suppression is gone:
    # unused-variable, unused-but-set-variable, misleading-indentation,
    # address, unused-result, unused-function - all verified warning-free
    # under -Wall -Wextra at -O3.
    # The single retained unwired static (executeWasmBytecode, the WASM
    # execution core awaiting a designed wasm.call() API) is annotated
    # __attribute__((unused)) at its definition instead of a global flag.
    # NOTE: -fsyntax-only enumeration is NOT a valid warning oracle -
    # unused-function/unused-result only fire during real compilation at
    # -O1+ (lesson from CI run 39936827832).
    # -pedantic is dropped: it only ever fired on intentional POSIX dlsym
    # object<->function-pointer casts and long embedded test scripts, both
    # deliberate patterns that MSVC never flagged.
    add_compile_options(-Wall -Wextra -Wno-unused-parameter)
    # -ffast-math is deliberately NOT used: it implies -ffinite-math-only,
    # which makes isnan()/NaN self-comparisons constant-fold to false and
    # breaks the language runtime's NaN semantics (getNumberArg, NaN checks).
    # MSVC /fp:fast does not take that liberty with the C library, so only
    # GCC/Clang need this guard.
    # Portable x86-64 baseline: ISA-specific kernels must opt in locally
    # and dispatch only after runtime CPU feature detection.
    add_compile_options("$<$<CONFIG:Release>:-O3;-flto;-fomit-frame-pointer>")

    # The MSVC build runs the AI kernels with /openmp; match that on GCC/Clang
    # when the toolchain provides OpenMP. Without it (e.g. macOS without libomp)
    # fall back to the single-threaded path silently instead of erroring on
    # unknown pragmas.
    find_package(OpenMP QUIET)
    if(OpenMP_C_FOUND)
        add_compile_options(${OpenMP_C_FLAGS})
        add_link_options(${OpenMP_C_FLAGS})
    else()
        add_compile_options(-Wno-unknown-pragmas)
    endif()
    add_link_options("$<$<CONFIG:Release>:-flto>")
    if(RUDY_WERROR)
        add_compile_options(-Werror)
    endif()
endif()

include_directories(include third_party/llama.cpp/include third_party/llama.cpp/ggml/include third_party/onnxruntime/include third_party/webgpu/include)

# Unicode normalization is a Rudy compiler/runtime dependency, not a QuickJS
# feature. Keep it available even in minimal RUDY_QUICKJS=OFF builds.
if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/quickjs/libunicode.c")
    add_library(rudy_unicode STATIC third_party/quickjs/libunicode.c)
    target_include_directories(rudy_unicode PRIVATE third_party/quickjs)
    if(MSVC)
        target_compile_options(rudy_unicode PRIVATE /w)
    else()
        target_compile_options(rudy_unicode PRIVATE -Wno-error -Wno-unused-parameter)
    endif()
endif()

# QuickJS-NG — modern ECMAScript engine (vendored in third_party/quickjs/).
option(RUDY_QUICKJS "Build with QuickJS-NG (modern JavaScript engine)" ON)
if(RUDY_QUICKJS AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/quickjs/quickjs.c")
    # SYSTEM: vendored headers must not contribute warnings to Rudy's /W4 /WX
    # build (e.g. libunicode.h C4244 under -Werror on MSVC).
    include_directories(SYSTEM third_party/quickjs)
    set(QUICKJS_SOURCES
        third_party/quickjs/quickjs.c
        third_party/quickjs/quickjs-libc.c
        third_party/quickjs/libregexp.c
        third_party/quickjs/dtoa.c)
    add_library(quickjs STATIC ${QUICKJS_SOURCES})
    if(TARGET rudy_unicode)
        target_link_libraries(quickjs PUBLIC rudy_unicode)
    endif()
    target_compile_definitions(quickjs PRIVATE
        _CRT_SECURE_NO_WARNINGS
        _CRT_SECURE_NO_DEPRECATE
        QUICKJS_NG_BUILD
        _GNU_SOURCE
        CONFIG_VERSION="0.8.0")
    if(WIN32)
        target_compile_definitions(quickjs PRIVATE
            WIN32_LEAN_AND_MEAN
            _WIN32_WINNT=0x0601)
    endif()
    if(MSVC)
        target_compile_options(quickjs PRIVATE
            /std:c11
            /experimental:c11atomics
            /w /wd4018 /wd4061 /wd4100 /wd4101 /wd4102 /wd4189 /wd4200 /wd4242 /wd4244 /wd4245 /wd4267 /wd4388 /wd4389 /wd4456 /wd4457 /wd4710 /wd4711 /wd4820 /wd4996 /wd5045)
    else()
        # Third-party sources are exempt from first-party -pedantic/-Werror
        # policy (the GCC/Clang counterpart of the MSVC /w suppression above);
        # quickjs.c JS_FreeCString* use "return void_expr;" in void functions,
        # which GCC -Werror=pedantic rejects.
        target_compile_options(quickjs PRIVATE
            -Wno-unused-parameter -Wno-unused-but-set-variable
            -Wno-unused-variable -Wno-sign-compare
            -Wno-missing-field-initializers -Wno-implicit-fallthrough
            -Wno-stringop-truncation -Wno-stringop-overread
            -Wno-pedantic -Wno-error)
    endif()
    message(STATUS "QuickJS-NG: enabled (vendored source)")
else()
    message(WARNING "QuickJS-NG: disabled (RUDY_QUICKJS=OFF or third_party/quickjs/quickjs.c not found)")
endif()

# Optional in-tree llama.cpp build from third_party/llama.cpp
option(RUDY_BUILD_LLAMA_CPP "Build bundled llama.cpp from third_party/llama.cpp" OFF)
if(RUDY_BUILD_LLAMA_CPP AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(STATUS "llama.cpp: enabled in-tree build from third_party/llama.cpp")
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Do not build llama.cpp examples" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Do not build llama.cpp tests" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Do not build llama.cpp server" FORCE)
    set(GGML_BACKEND_DL OFF CACHE BOOL "Disable dynamic backend loading" FORCE)
    add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)
    include_directories(third_party/llama.cpp/include third_party/llama.cpp/ggml/include)
else()
    if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/include")
        include_directories(third_party/llama.cpp/include third_party/llama.cpp/ggml/include)
    endif()
endif()

# Core interpreter source files. Used by every executable that needs the VM.
# Layout mirrors src/<domain>/: core, frontend, runtime, stdlib, ai,
# web, polyglot, enterprise, tooling. Headers stay flat in include/rudy/.
set(RUDY_CORE_SOURCES
    # core: values, objects, memory/GC, tables, chunks, diagnostics
    src/core/bigint.c
    src/core/chunk.c
    src/core/dynlib.c
    src/core/memory.c
    src/core/tempfile.c
    src/core/value.c
    src/core/table.c
    src/core/object.c
    src/core/object_core.c
    src/core/object_tensor.c
    src/core/object_print.c
    src/core/diagnostic.c
    src/core/exceptions.c
    src/core/psutil.c
    src/core/sha256.c
    # frontend: lexer + Pratt compiler
    src/frontend/lexer.c
    src/frontend/compiler.c
    src/frontend/compiler_core.c
    src/frontend/compiler_expr.c
    src/frontend/compiler_rules.c
    src/frontend/compiler_decl.c
    src/frontend/compiler_stmt.c
    src/frontend/compiler_stmt_import.c
    src/frontend/compiler_stmt_control.c
    src/frontend/compiler_collections.c
    src/frontend/compiler_unpack.c
    src/frontend/compiler_patterns.c
    src/frontend/compiler_compare.c
    # runtime: VM dispatch, JIT, GPU/SIMD, hot reload
    src/runtime/vm.c
    src/runtime/vm_core.c
    src/runtime/vm_call.c
    src/runtime/vm_ops_arith.c
    src/runtime/vm_ops_collections.c
    src/runtime/vm_ops_oop.c
    src/runtime/vm_ops_import.c
    src/runtime/jit.c
    src/runtime/jit_opt.c
    src/runtime/gpu.c
    src/runtime/simd_vector.c
    src/runtime/hot_reload.c
    # stdlib: builtins, methods, database/ORM
    src/stdlib/builtin.c
    src/stdlib/builtin_core.c
    src/stdlib/builtin_math.c
    src/stdlib/builtin_json.c
    src/stdlib/builtin_os_sys.c
    src/stdlib/builtin_tensor_gpu.c
    src/stdlib/builtin_net.c
    src/stdlib/builtin_ffi.c
    src/stdlib/builtin_crypto.c
    src/stdlib/builtin_sqlite.c
    src/stdlib/sqlite_native.c
    src/stdlib/builtin_text.c
    src/stdlib/builtin_re.c
    src/stdlib/builtin_argparse.c
    src/stdlib/builtin_concurrency.c
    src/stdlib/builtin_bridges.c
    src/stdlib/builtin_polyglot.c
    src/stdlib/builtin_stdlib_sys.c
    src/stdlib/builtin_stdlib_simd.c
    src/stdlib/builtin_stdlib_simd_neural.c
    src/stdlib/builtin_stdlib_quant.c
    src/stdlib/builtin_stdlib_bitlora.c
    src/stdlib/builtin_stdlib_dataset.c
    src/stdlib/builtin_stdlib_io.c
    src/stdlib/builtin_stdlib_data.c
    src/stdlib/builtin_stdlib_heapq.c
    src/stdlib/builtin_stdlib_itertools.c
    src/stdlib/builtin_stdlib_formats.c
    src/stdlib/builtin_stdlib_ext.c
    src/stdlib/builtin_url.c
    src/stdlib/builtin_glob.c
    src/stdlib/builtin_reflect.c
    src/stdlib/builtin_methods.c
    src/stdlib/builtin_methods_str.c
    src/stdlib/builtin_methods_bytes.c
    src/stdlib/builtin_methods_memoryview.c
    src/stdlib/builtin_methods_list.c
    src/stdlib/builtin_methods_dict.c
    src/stdlib/builtin_methods_tensor.c
    src/stdlib/builtin_methods_io_db.c
    src/stdlib/builtin_methods_concurrency.c
    src/stdlib/builtin_methods_extra.c
    src/stdlib/builtin_traceback.c
    src/stdlib/builtin_enterprise.c
    src/stdlib/database.c
    src/stdlib/db_wire.c
    src/stdlib/orm.c
    src/stdlib/orm_migrations.c
    # ai: torch/nn/autograd, GGUF/llama, RMDL, ONNX, vector DB
    src/ai/ai_advanced_arch.c
    src/ai/ai_deepseek_arch.c
    src/ai/ai_dendritic_arch.c
    src/ai/ai_dendritic_transformer.c
    src/ai/ai_dendritic_lora.c
    src/ai/ai_dendritic_plasticity.c
    src/ai/ai_dendritic_asm.c
    src/ai/ai_autoheal_engine.c
    src/ai/ai_rsi_engine.c
    src/ai/ai_rsi_dpo.c
    src/ai/ai_rsi_merge.c
    src/ai/ai_rsi_dashboard.c
    src/ai/ai_bpe.c
    src/ai/ai_device.c
    src/ai/ai_frontier_arch.c
    src/ai/ai_fullstack_trainer.c
    src/ai/ai_generation.c
    src/ai/ai_gguf_converter.c
    src/ai/ai_gguf_metadata.c
    src/ai/ai_mlx_converter.c
    src/ai/ai_mlx_dequant.c
    src/ai/ai_lora_svd.c
    src/ai/ai_lora_train.c
    src/ai/ai_model_asm.c
    src/ai/ai_model_cli.c
    src/ai/ai_gguf_cli.c
    src/ai/ai_model_format.c
    src/ai/ai_pure_engine.c
    src/ai/ai_quant_stream.c
    src/ai/rudy_tier_budget.c
    src/ai/rudy_tensor_residency.c
    src/ai/rudy_tensor_transfer.c
    src/ai/rudy_tensor_file_adapter.c
    src/ai/rudy_tensor_mmap_adapter.c
    src/ai/rudy_tensor_worker_pool.c
    src/ai/rudy_tensor_cuda_adapter.c
    src/ai/rudy_tensor_cuda_backend.c
    src/ai/rudy_gguf_tensor_inventory.c
    src/ai/native/tensor.c
    src/ai/native/model.c
    src/ai/native/tokenizer.c
    src/ai/native/cpu/scalar.c
    src/ai/native/cpu/lfm3_qk.c
    src/ai/native/cpu/lfm3_qk_avx2.c
    src/ai/native/cpu/lfm3_qk_neon.c
    src/ai/native/cpu/lfm3_matvec.c
    src/ai/native/bitnet.c
    src/ai/native/generation.c
    src/ai/native/lfm3.c
    src/ai/native/lfm3_shortconv.c
    src/ai/native/lfm3_attention.c
    src/ai/native/lfm3_kv_fp16.c
    src/ai/native/lfm3_attention_model.c
    src/ai/native/lfm3_ffn.c
    src/ai/native/lfm3_forward.c
    src/ai/native/lfm3_sampling.c
    src/ai/native/lfm3_generate.c
    src/ai/native/lfm3_chat.c
    # Portable mmBERT reference kernels (pure C11, no Rust/CUDA dependency).
    src/ai/native/mmbert_sdpa_reference.c
    src/ai/native/mmbert_sdpa_batch.c
    src/ai/rudy_llama_prefetch_planner.c
    src/ai/rudy_llama_layer_cache.c
    src/ai/rudy_llama_layer_scheduler.c
    src/ai/rudy_llama_scheduler_bridge.c
    src/ai/ai_retrain_distill.c
    src/ai/ai_rmdl_block_quant.c
    src/ai/ai_rmdl_engine.c
    src/ai/ai_rmdl_kvcache.c
    src/ai/ai_rmdl_prune.c
    src/ai/ai_rmdl_lowrank.c
    src/ai/ai_rmdl_cli_gen.c
    src/ai/ai_rmdl_gemv.c
    src/ai/ai_rmdl_gemv_subbyte.c
    src/ai/ai_rmdl_topic_index.c
    src/ai/ai_router_train.c
    src/ai/ai_rmdl_lora.c
    src/ai/ai_rmdl_mmap.c
    src/ai/ai_rmdl_to_gguf.c
    src/ai/ai_rmdl_to_safetensors.c
    src/ai/ai_rmdl_to_mlx.c
    src/ai/ai_rmdl_vocab.c
    src/ai/ai_serving.c
    src/ai/ai_multimodal.c
    src/ai/ai_ssm.c
    src/ai/ai_distributed.c
    src/ai/ai_safety.c
    src/ai/ai_trainer.c
    src/ai/ai_training.c
    src/ai/autograd.c
    src/ai/autograd_ops.c
    src/ai/autograd_engine.c
    src/ai/cuda_autograd.c
    src/ai/nn.c
    src/ai/nn_extra.c
    src/ai/gguf.c
    src/ai/gguf_pure_inference.c
    src/ai/gguf_dequant.c
    src/ai/llama_engine.c
    src/ai/llama_inference.c
    src/ai/torch.c
    src/ai/torch_ops.c
    src/ai/torch_tensor_ops.c
    src/ai/onnx_engine.c
    src/ai/onnx_import.c
    src/ai/llm_pipeline.c
    src/ai/vectordb.c
    src/ai/semantic_ast_embed.c
    # web: HTTP server, web framework, React/JSX, protobuf/gRPC
    src/web/web_framework.c
    src/web/web_features.c
    src/web/web_handlers.c
    src/web/web_backend.c
    src/web/web_async.c
    src/web/http_server.c
    src/web/http_thread_pool.c
    src/web/http_poller.c
    src/web/react_engine.c
    src/web/react_hydration.c
    src/web/react_native.c
    src/web/react_reconciler.c
    src/web/react_server_actions.c
    src/web/jsx_parser.c
    src/web/protobuf.c
    src/web/grpc.c
    # polyglot: JS/TS engines, WASM, GPU bridges, language bridges
    src/polyglot/js_engine.c
    src/polyglot/v8_engine.c
    src/polyglot/quickjs_bridge.c
    src/polyglot/quickjs_bridge_core.c
    src/polyglot/quickjs_bridge_eval.c
    src/polyglot/quickjs_bridge_node.c
    src/polyglot/node_compat.c
    src/polyglot/jsx_transform.c
    src/polyglot/bun_bridge.c
    src/polyglot/hermes_bridge.c
    src/polyglot/wasm_engine.c
    src/polyglot/wasm_runtime.c
    src/polyglot/webgpu_native.c
    src/polyglot/webgpu.c
    src/polyglot/lua_bridge.c
    src/polyglot/python_bridge.c
    src/polyglot/python_bridge_ops.c
    src/polyglot/python_bridge_call.c
    src/polyglot/rust_bridge.c
    src/polyglot/zig_bridge.c
    src/polyglot/ruby_bridge.c
    src/polyglot/lisp_bridge.c
    src/polyglot/julia_bridge.c
    src/polyglot/go_bridge.c
    src/polyglot/transpile_bridges.c
    src/polyglot/r_bridge.c
    src/polyglot/prolog_bridge.c
    src/polyglot/csharp_bridge.c
    src/polyglot/php_bridge.c
    src/polyglot/elixir_bridge.c
    src/polyglot/haskell_bridge.c
    src/polyglot/clojure_bridge.c
    src/polyglot/graph_bridges.c
    src/polyglot/cuda_bridge.c
    src/polyglot/shell_bridge.c
    # enterprise: telemetry, security, queues, edge workers
    src/enterprise/enterprise_telemetry.c
    src/enterprise/enterprise_security.c
    src/enterprise/enterprise_queue.c
    src/enterprise/enterprise_resilience.c
    src/enterprise/enterprise_cache.c
    src/enterprise/edge_worker.c
    src/enterprise/edge_services.c
    # tooling: CLI, REPL, LSP, packages, audit, mobile embedders
    src/tooling/cli.c
    src/tooling/cli_init.c
    src/tooling/format.c
    src/tooling/repl.c
    src/tooling/lsp_server.c
    src/tooling/dap_server.c # P3-3 (Task 36)
    src/tooling/pkg_manager.c
    src/tooling/pkg_registry.c
    src/tooling/doctor.c
    src/tooling/skills_cli.c
    src/tooling/test_framework.c
    src/tooling/e2e_runner.c
    src/tooling/audit_engine.c
    src/tooling/audit_html_report.c
    src/tooling/audit_auto_heal.c
    src/tooling/mobile.c
    src/tooling/mobile_toolchain.c
    src/tooling/flutter_engine.c
)

# In minimal Linux builds the QuickJS bridge needs an explicit disabled
# implementation; its normal sources include quickjs.h and link QuickJS APIs.
if(NOT TARGET quickjs)
    list(REMOVE_ITEM RUDY_CORE_SOURCES
        src/polyglot/quickjs_bridge.c
        src/polyglot/quickjs_bridge_core.c
        src/polyglot/quickjs_bridge_eval.c
        src/polyglot/quickjs_bridge_node.c)
    list(APPEND RUDY_CORE_SOURCES src/polyglot/quickjs_disabled.c)
endif()

# Main CLI executable.
add_executable(rudy ${RUDY_CORE_SOURCES} src/tooling/main.c)

# Ship the optional wgpu-native runtime beside the binaries when it is vendored.
if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/webgpu/lib/wgpu_native.dll")
    add_custom_command(TARGET rudy POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_SOURCE_DIR}/third_party/webgpu/lib/wgpu_native.dll"
                "$<TARGET_FILE_DIR:rudy>/wgpu_native.dll")
endif()

# Core unit test runner (covers lexer/compiler/VM/GC/JIT/builtins).
add_executable(rudy_test
    ${RUDY_CORE_SOURCES}
    tests/test_runner.c
    tests/db_mock_server.c
    tests/test_suite_eval_exec.c
    tests/test_suite_bytes.c
    tests/test_suite_complex.c
    tests/test_suite_1.c
    tests/test_suite_2.c
    tests/test_suite_3.c
    tests/test_suite_4.c
    tests/test_suite_5.c
    tests/test_suite_6.c
    tests/test_suite_7.c
    tests/test_suite_8.c
    tests/test_suite_web_ws_db.c
    tests/test_doctor.c
    tests/test_suite_syntax_ext.c
    tests/test_suite_trace_jit.c
    tests/test_suite_oop_and_dx.c
    tests/test_suite_kwargs_and_params.c
    tests/test_suite_diagnostic.c
    tests/test_suite_error_handling.c
    tests/test_suite_ai_training.c
    tests/test_suite_model_export.c
    tests/test_suite_advanced_ai_arch.c
    tests/test_suite_frontier_ai_arch.c
    tests/test_suite_ai_production.c
    tests/test_suite_react_engine.c
    tests/test_suite_fullstack_react_complete.c
    tests/test_suite_fullstack_react_advanced.c
    tests/test_suite_fullstack_react_extreme.c
    tests/test_suite_fullstack_react_ultimate.c
    tests/test_suite_ai_autoheal_framework.c
    tests/test_suite_ai_e2e_semantic.c
    tests/test_suite_model_assembly.c
    tests/test_suite_rmdl_lora_q3.c
    tests/test_suite_ai_topic_index.c
    tests/test_suite_distill_retrain.c
    tests/test_suite_ai_bpe_merges.c
    tests/test_suite_cuda_neural_autograd.c
    tests/test_suite_deepseek_native_arch.c
    tests/test_suite_language_core_features.c
    tests/test_suite_language_protocols_and_itertools.c
    tests/test_suite_cli_init_runtime.c
    tests/test_suite_real_python_syntax.c
    tests/test_suite_ai_rmdl_mmap.c
    tests/test_suite_rmdl_noexec.c # P4-3 (Task 38)
    tests/test_suite_ai_rsi_framework.c
    tests/test_suite_dendritic_arch.c
    tests/test_suite_dendritic_ecosystem.c
    tests/test_suite_gguf_dendritic.c
    tests/test_suite_model_compression.c
    tests/test_suite_pkg_registry.c # Task 49: registry honesty + roundtrip
    tests/test_suite_vm_registry_lifecycle.c # Task 51: cross-VM static registry lifetime
    tests/test_suite_native_inference.c
    tests/test_native_bitnet_generation.c
    tests/test_suite_native_lfm3.c
    tests/test_suite_native_lfm3_tokenizer.c
    tests/test_suite_native_lfm3_shortconv.c
    tests/test_suite_native_lfm3_forward.c
    tests/test_suite_native_lfm3_sampling.c
    tests/test_suite_native_lfm3_generate.c
    tests/test_suite_native_lfm3_chat.c
    tests/test_suite_native_lfm3_official_trace.c
    tests/test_suite_security_p0.c # security P0 regressions (Workstream A)
    tests/test_version_sync.c)

if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86")
    # Only AVX2 helper TU uses AVX2: runtime dispatch retains scalar safety.
    set_source_files_properties(src/ai/native/cpu/lfm3_qk_avx2.c
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
if(WIN32)
    target_link_libraries(rudy ws2_32 winhttp)
    target_link_libraries(rudy_test ws2_32 winhttp)
else()
    target_link_libraries(rudy m pthread dl)
    target_link_libraries(rudy_test m pthread dl)
endif()

if(TARGET quickjs)
    target_link_libraries(rudy quickjs)
    target_link_libraries(rudy_test quickjs)
endif()
if(TARGET rudy_unicode)
    target_link_libraries(rudy rudy_unicode)
    target_link_libraries(rudy_test rudy_unicode)
endif()

if(TARGET llama)
    target_link_libraries(rudy llama ggml)
    target_link_libraries(rudy_test llama ggml)
endif()

# H-1: Cross-platform test binaries.
# assert() is the test oracle (279 call sites in tests/), and src/ has zero
# assert() calls of its own, so strip the NDEBUG that CMAKE_*_FLAGS_RELEASE
# injects project-wide. A broken test found live: swapped handle_request args
# returned 404 yet passed 219/219 on Windows Release with NDEBUG.
string(REPLACE "/DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
string(REPLACE "/DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "/DNDEBUG" "" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")
string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELWITHDEBINFO "${CMAKE_C_FLAGS_RELWITHDEBINFO}")

# Each test links only against the platform layer it needs, NOT the full interpreter,
# so they remain focused regression tests for the OS abstraction boundary.
if(WIN32)
    add_executable(rudy_test_socket_win tests/platform/test_socket_windows.c)
    target_link_libraries(rudy_test_socket_win ws2_32)
    target_compile_definitions(rudy_test_socket_win PRIVATE _WIN32_WINNT=0x0601)
else()
    add_executable(rudy_test_socket_posix tests/platform/test_socket_posix.c)
endif()

add_executable(rudy_test_threads tests/platform/test_threads.c)
if(WIN32)
    target_compile_definitions(rudy_test_threads PRIVATE _WIN32_WINNT=0x0601)
else()
    target_link_libraries(rudy_test_threads pthread)
endif()

# Test fixtures intentionally leave the optional tail of a few structs implicit
# (for example RUDyLFM3ChatTurn's extended tool-call fields, which were added
# after those arrays were written). C zero-initializes omitted members, so this
# is a style warning, not a defect; keep it out of the -Werror test build only.
if(NOT MSVC)
    target_compile_options(rudy_test PRIVATE -Wno-missing-field-initializers)
endif()

# H-3: Optional benchmark binaries.
option(RUDY_BUILD_BENCH "Build benchmark programs" OFF)
if(RUDY_BUILD_BENCH)
    add_executable(rudy_bench_runner ${RUDY_CORE_SOURCES} benchmarks/bench_runner.c)
    if(WIN32)
        target_link_libraries(rudy_bench_runner ws2_32 winhttp)
    else()
        target_link_libraries(rudy_bench_runner m pthread dl)
    endif()
    if(TARGET quickjs)
        target_link_libraries(rudy_bench_runner quickjs)
    endif()
    if(TARGET rudy_unicode)
        target_link_libraries(rudy_bench_runner rudy_unicode)
    endif()
endif()

# Native mmBERT tool projects (reference SDPA kernels, CUDA reference and the
# Rust-backed text pipeline). Their sources live under src/ai/native/ and
# src/cuda/; each project under tools/ai/ wires the pieces it needs. The default
# build never requires nvcc, cargo or model files:
#
#   cmake -B build -DRUDY_BUILD_MMBERT_TOOLS=ON     # CPU reference tests (+ CUDA with the option below)
#   cmake -B build -DRUDY_BUILD_MMBERT_TOOLS=ON -DRUDY_BUILD_MMBERT_CUDA=ON
#   cmake -B build -DRUDY_BUILD_MMBERT_PIPELINE=ON \
#         -DTOKEN_BIN=<cargo release dir with rudy_mmbert_tokenizer.dll.lib> \
#         -DMODEL_BIN=<cargo release dir with rudy_mmbert_safetensors.dll.lib> \
#         -DTOKENIZER_JSON=<tokenizer.json> -DMODEL_SAFETENSORS=<model.safetensors>
#
# The portable C11 kernels (mmbert_sdpa_reference.c, mmbert_sdpa_batch.c) are
# always compiled into rudy/rudy_test and do not need this option.
option(RUDY_BUILD_MMBERT_TOOLS "Build the native mmBERT CPU reference tool projects" OFF)
option(RUDY_BUILD_MMBERT_CUDA "Also build the mmBERT CUDA reference project (needs a generator with a CUDA toolset)" OFF)
option(RUDY_BUILD_MMBERT_PIPELINE "Build the Rust-backed mmBERT text pipeline tool (needs pinned cdylibs + model assets)" OFF)
if(RUDY_BUILD_MMBERT_TOOLS)
    # The tool projects register their reference tests with add_test(); CTest only
    # sees them when the top-level directory enables testing too.
    enable_testing()
    foreach(mmbert_tool rml10_sdpa_reference rml11_sdpa_batch)
        add_subdirectory("tools/ai/${mmbert_tool}" "${CMAKE_BINARY_DIR}/mmbert/${mmbert_tool}")
    endforeach()
    # The parent's MSVC Release flags include /fp:fast (+ /GL). The reference
    # kernels rely on IEEE semantics for their -INFINITY causal-mask handling and
    # isfinite() checks, and /fp:fast makes the optimizer assume those cases
    # cannot happen (the forward pass then rejects a valid masked input). Pin the
    # imported tool targets back to precise FP; the runtime targets keep the
    # project-wide Release profile.
    if(MSVC)
        foreach(mmbert_target rudy_mmbert_sdpa_reference rml10_sdpa_reference_test
                              rudy_mmbert_sdpa_batch rml11_sdpa_batch_test)
            if(TARGET ${mmbert_target})
                target_compile_options(${mmbert_target} PRIVATE /fp:precise)
            endif()
        endforeach()
    endif()
    if(RUDY_BUILD_MMBERT_CUDA)
        # check_language() probes without aborting the configure when the
        # generator has no CUDA toolset (e.g. VS without the CUDA component).
        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            add_subdirectory("tools/ai/rml11_cuda_sdpa" "${CMAKE_BINARY_DIR}/mmbert/rml11_cuda_sdpa")
            # Experimental FP32 SDPA shared library (same toolkit requirement).
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ai/rml15_cuda_sdpa/CMakeLists.txt")
                add_subdirectory("tools/ai/rml15_cuda_sdpa" "${CMAKE_BINARY_DIR}/mmbert/rml15_cuda_sdpa")
            endif()
        else()
            message(WARNING "RUDY_BUILD_MMBERT_CUDA=ON but this generator has no CUDA compiler/toolset; "
                            "skipping the CUDA reference projects. Build the kernels with build_cuda.bat, "
                            "or configure with -G Ninja and nvcc on PATH.")
        endif()
    else()
        message(STATUS "mmBERT CUDA reference project not requested (set -DRUDY_BUILD_MMBERT_CUDA=ON); "
                       "the kernels are still shipped in src/cuda/rudy_mmbert_sdpa.cu and build_cuda.bat compiles them into rudy_cuda.dll")
    endif()
endif()
if(RUDY_BUILD_MMBERT_PIPELINE)
    if(NOT RUDY_BUILD_MMBERT_TOOLS)
        message(WARNING "RUDY_BUILD_MMBERT_PIPELINE=ON also needs RUDY_BUILD_MMBERT_TOOLS=ON; enabling the CPU tools")
    endif()
    # Tokenizer ABI probe and the end-to-end text-inference driver both need the
    # pinned Rust cdylibs and model assets passed as cache variables; the
    # sub-projects fail closed with a clear message when they are missing.
    foreach(mmbert_asset_tool rml10_tokenizer_ffi rml12_native_text_infer rml12_native_pipeline)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ai/${mmbert_asset_tool}/CMakeLists.txt")
            add_subdirectory("tools/ai/${mmbert_asset_tool}" "${CMAKE_BINARY_DIR}/mmbert/${mmbert_asset_tool}")
        else()
            message(WARNING "mmBERT tool project '${mmbert_asset_tool}' is missing; skipping")
        endif()
    endforeach()
endif()

# Single Source of Truth: keep README.md and CHANGELOG.md in sync
# with RUDY_VERSION in include/rudy/common.h. The full rudy_test
# binary also calls testVersionSync(), so the heavy build implicitly
# covers this. The `version-check` target exists for a fast standalone
# guard that does not need the full interpreter sources (it only
# depends on the version macro), so the `make version-check` loop
# is sub-second.
#
# See tools/sync-version.sh / .ps1 for the manual escape hatch.
add_executable(rudy_version_check
    tests/test_version_sync.c
    tests/test_version_sync_runner.c)

# Installation rules
install(TARGETS rudy DESTINATION bin)

# Copy the optional wgpu-native runtime beside the test binary as well.
if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/webgpu/lib/wgpu_native.dll")
    add_custom_command(TARGET rudy_test POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_SOURCE_DIR}/third_party/webgpu/lib/wgpu_native.dll"
                "$<TARGET_FILE_DIR:rudy_test>/wgpu_native.dll")
endif()
