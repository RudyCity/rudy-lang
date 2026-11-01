cmake_minimum_required(VERSION 3.20)
project(RudyLFM3AttentionOracle LANGUAGES C)
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
string(REPLACE "/DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
add_executable(rudy_lfm3_attention_test
 "${ROOT}/src/ai/native/lfm3_attention.c"
 "${ROOT}/tests/test_suite_native_lfm3_attention_core.c"
)
target_include_directories(rudy_lfm3_attention_test PRIVATE "${ROOT}/include")
set_property(TARGET rudy_lfm3_attention_test PROPERTY C_STANDARD 11)
if(MSVC)
 target_compile_options(rudy_lfm3_attention_test PRIVATE /W4)
else()
 target_link_libraries(rudy_lfm3_attention_test PRIVATE m)
endif()
enable_testing()
add_test(NAME lfm3_attention_reference COMMAND rudy_lfm3_attention_test)
