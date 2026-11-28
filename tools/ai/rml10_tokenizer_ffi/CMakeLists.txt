cmake_minimum_required(VERSION 3.16)
project(rudy_mmbert_tokenizer_c_abi C)
enable_testing()

set(RUDY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." CACHE PATH "Rudy root")
set(RUDY_RUST_DIR "${RUDY_ROOT}/build/rml10-mmbert/cargo/debug" CACHE PATH "Cargo debug build output")
set(TOKENIZER_JSON "" CACHE FILEPATH "Pinned tokenizer.json fixture (never copied/modified)")

if(NOT EXISTS "${RUDY_RUST_DIR}/rudy_mmbert_tokenizer.dll.lib")
    message(FATAL_ERROR "Build Rust native cdylib with cargo --offline before C ABI test")
endif()
if(NOT EXISTS "${TOKENIZER_JSON}")
    message(FATAL_ERROR "Provide -DTOKENIZER_JSON=<verified-local-tokenizer-json>")
endif()

add_executable(rml10_mmbert_c_abi_test ../../../tests/rml10_mmbert_c_abi_test.c)
target_include_directories(rml10_mmbert_c_abi_test PRIVATE ../../../include)
target_link_libraries(rml10_mmbert_c_abi_test PRIVATE "${RUDY_RUST_DIR}/rudy_mmbert_tokenizer.dll.lib")
add_custom_command(TARGET rml10_mmbert_c_abi_test POST_BUILD
 COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${RUDY_RUST_DIR}/rudy_mmbert_tokenizer.dll"
    "$<TARGET_FILE_DIR:rml10_mmbert_c_abi_test>"
)
add_test(NAME rml10_mmbert_c_abi
  COMMAND rml10_mmbert_c_abi_test "${TOKENIZER_JSON}")
