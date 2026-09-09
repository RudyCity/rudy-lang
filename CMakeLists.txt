cmake_minimum_required(VERSION 3.10)
project(rudy C CXX)
# Rudy Programming Language (RudyLang)
# Developed by Rudy Hermawan <82188919+RudyCity@users.noreply.github.com>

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
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -pedantic)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|i[3-6]86)")
        add_compile_options("$<$<CONFIG:Release>:-O3;-flto;-fomit-frame-pointer;-mavx2;-mfma;-ffast-math>")
    else()
        add_compile_options("$<$<CONFIG:Release>:-O3;-flto;-fomit-frame-pointer;-ffast-math>")
    endif()
    add_link_options("$<$<CONFIG:Release>:-flto>")
    if(RUDY_WERROR)
        add_compile_options(-Werror)
    endif()
endif()

include_directories(include third_party/llama.cpp/include third_party/llama.cpp/ggml/include)

# QuickJS-NG — modern ECMAScript engine (vendored in third_party/quickjs/).
option(RUDY_QUICKJS "Build with QuickJS-NG (modern JavaScript engine)" ON)
if(RUDY_QUICKJS AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/quickjs/quickjs.c")
    include_directories(third_party/quickjs)
    set(QUICKJS_SOURCES
        third_party/quickjs/quickjs.c
        third_party/quickjs/quickjs-libc.c
        third_party/quickjs/libregexp.c
        third_party/quickjs/libunicode.c
        third_party/quickjs/dtoa.c)
    add_library(quickjs STATIC ${QUICKJS_SOURCES})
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
        target_compile_options(quickjs PRIVATE
            -Wno-unused-parameter -Wno-unused-but-set-variable
            -Wno-unused-variable -Wno-sign-compare
            -Wno-missing-field-initializers -Wno-implicit-fallthrough
            -Wno-stringop-truncation -Wno-stringop-overread)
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
set(RUDY_CORE_SOURCES
    src/chunk.c
    src/memory.c
    src/value.c
    src/table.c
    src/object.c
    src/object_core.c
    src/object_tensor.c
    src/object_print.c
    src/lexer.c
    src/diagnostic.c
    src/compiler.c
    src/compiler_core.c
    src/compiler_expr.c
    src/compiler_rules.c
    src/compiler_decl.c
    src/compiler_stmt.c
    src/compiler_stmt_import.c
    src/compiler_stmt_control.c
    src/compiler_collections.c
    src/compiler_unpack.c
    src/compiler_patterns.c
    src/compiler_compare.c
    src/vm.c
    src/vm_core.c
    src/vm_call.c
    src/vm_ops_arith.c
    src/vm_ops_collections.c
    src/vm_ops_oop.c
    src/vm_ops_import.c
    src/jit.c
    src/gpu.c
    src/builtin.c
    src/builtin_core.c
    src/builtin_math.c
    src/builtin_json.c
    src/builtin_os_sys.c
    src/builtin_tensor_gpu.c
    src/builtin_net.c
    src/builtin_ffi.c
    src/builtin_crypto.c
    src/builtin_sqlite.c
    src/builtin_text.c
    src/builtin_re.c
    src/builtin_argparse.c
    src/builtin_concurrency.c
    src/builtin_bridges.c
    src/builtin_polyglot.c
    src/builtin_stdlib_sys.c
    src/builtin_stdlib_simd.c
    src/builtin_stdlib_simd_neural.c
    src/builtin_stdlib_quant.c
    src/builtin_stdlib_dataset.c
    src/builtin_stdlib_io.c
    src/builtin_stdlib_data.c
    src/builtin_stdlib_ext.c
    src/builtin_url.c
    src/builtin_glob.c
    src/builtin_reflect.c
    src/builtin_methods.c
    src/builtin_methods_str.c
    src/builtin_methods_list.c
    src/builtin_methods_dict.c
    src/builtin_methods_tensor.c
    src/builtin_methods_io_db.c
    src/builtin_methods_concurrency.c
    src/builtin_methods_extra.c
    src/cli.c
    src/format.c
    src/repl.c
    src/js_engine.c
    src/v8_engine.c
    src/quickjs_bridge.c
    src/quickjs_bridge_core.c
    src/quickjs_bridge_node.c
    src/quickjs_bridge_eval.c
    src/node_compat.c
    src/flutter_engine.c
    src/bun_bridge.c
    src/wasm_engine.c
    src/orm.c
    src/autograd.c
    src/autograd_ops.c
    src/autograd_engine.c
    src/nn.c
    src/gguf.c
    src/gguf_pure_inference.c
    src/llama_engine.c
    src/llama_inference.c
    src/mobile.c
    src/webgpu.c
    src/torch.c
    src/torch_ops.c
    src/torch_tensor_ops.c
    src/ai_device.c
    src/ai_training.c
    src/ai_trainer.c
    src/ai_model_format.c
    src/ai_model_cli.c
    src/ai_model_asm.c
    src/nn_extra.c
    src/ai_advanced_arch.c
    src/ai_frontier_arch.c
    src/ai_generation.c
    src/ai_pure_engine.c
    src/ai_rmdl_engine.c
    src/ai_rmdl_block_quant.c
    src/ai_rmdl_gemv.c
    src/ai_rmdl_vocab.c
    src/ai_rmdl_lora.c
    src/ai_lora_svd.c
    src/ai_lora_train.c
    src/ai_serving.c
    src/ai_gguf_converter.c
    src/gguf_dequant.c
    src/ai_quant_stream.c
    src/ai_rmdl_to_gguf.c
    src/ai_retrain_distill.c
    src/psutil.c
    src/react_native.c
    src/http_server.c
    src/http_thread_pool.c
    src/http_poller.c
    src/protobuf.c
    src/grpc.c
    src/vectordb.c
    src/onnx_engine.c
    src/hermes_bridge.c
    src/hot_reload.c
    src/lua_bridge.c
    src/python_bridge.c
    src/python_bridge_ops.c
    src/rust_bridge.c
    src/zig_bridge.c
    src/ruby_bridge.c
    src/lisp_bridge.c
    src/julia_bridge.c
    src/go_bridge.c
    src/transpile_bridges.c
    src/r_bridge.c
    src/prolog_bridge.c
    src/csharp_bridge.c
    src/php_bridge.c
    src/elixir_bridge.c
    src/haskell_bridge.c
    src/clojure_bridge.c
    src/graph_bridges.c
    src/cuda_bridge.c
    src/shell_bridge.c
    src/database.c
    src/llm_pipeline.c
    src/pkg_manager.c
    src/pkg_registry.c
    src/web_framework.c
    src/web_features.c
    src/web_handlers.c
    src/web_async.c
    src/orm_migrations.c
    src/mobile_toolchain.c
    src/edge_worker.c
    src/edge_services.c
    src/simd_vector.c
    src/jit_opt.c
    src/lsp_server.c
    src/enterprise_telemetry.c
    src/enterprise_security.c
    src/enterprise_queue.c
    src/enterprise_resilience.c
    src/enterprise_cache.c
    src/builtin_enterprise.c
    src/skills_cli.c
    src/doctor.c
    src/test_framework.c
    src/exceptions.c
    src/builtin_traceback.c
    src/react_engine.c
    src/jsx_parser.c
    src/audit_engine.c
    src/audit_html_report.c
    src/react_hydration.c
    src/react_server_actions.c
    src/react_reconciler.c
    src/audit_auto_heal.c
    src/ai_fullstack_trainer.c
    src/ai_autoheal_engine.c
    src/semantic_ast_embed.c
    src/e2e_runner.c
)

# Main CLI executable.
add_executable(rudy ${RUDY_CORE_SOURCES} src/main.c)

# Core unit test runner (covers lexer/compiler/VM/GC/JIT/builtins).
add_executable(rudy_test
    ${RUDY_CORE_SOURCES}
    tests/test_runner.c
    tests/test_suite_1.c
    tests/test_suite_2.c
    tests/test_suite_3.c
    tests/test_suite_4.c
    tests/test_suite_5.c
    tests/test_suite_6.c
    tests/test_suite_7.c
    tests/test_suite_8.c
    tests/test_doctor.c
    tests/test_suite_syntax_ext.c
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
    tests/test_version_sync.c)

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

if(TARGET llama)
    target_link_libraries(rudy llama ggml)
    target_link_libraries(rudy_test llama ggml)
endif()

# H-1: Cross-platform test binaries.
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

