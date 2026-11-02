cmake_minimum_required(VERSION 3.20)
project(RudyLFM3QKReferenceTest LANGUAGES C)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
string(REPLACE "/DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
add_executable(rudy_lfm3_qk_test
    "${ROOT}/src/ai/native/cpu/lfm3_qk.c"
    "${ROOT}/src/ai/native/cpu/lfm3_qk_avx2.c"
    "${ROOT}/tests/test_suite_native_lfm3_qk.c"
)
target_include_directories(rudy_lfm3_qk_test PRIVATE "${ROOT}/include")
set_property(TARGET rudy_lfm3_qk_test PROPERTY C_STANDARD 11)
if(MSVC)
    target_compile_options(rudy_lfm3_qk_test PRIVATE /W4)
endif()
add_executable(rudy_lfm3_qk_bench
    "${ROOT}/src/ai/native/cpu/lfm3_qk.c"
    "${ROOT}/src/ai/native/cpu/lfm3_qk_avx2.c"
    "${ROOT}/tools/ai/lfm3_qk_benchmark.c")
target_include_directories(rudy_lfm3_qk_bench PRIVATE "${ROOT}/include" "${ROOT}/tests")
set_property(TARGET rudy_lfm3_qk_bench PROPERTY C_STANDARD 11)
if(MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86")
    set_source_files_properties("${ROOT}/src/ai/native/cpu/lfm3_qk_avx2.c"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
enable_testing()
add_test(NAME rudy_lfm3_qk_real_oracle COMMAND rudy_lfm3_qk_test)
