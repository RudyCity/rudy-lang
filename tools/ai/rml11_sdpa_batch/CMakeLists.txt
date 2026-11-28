cmake_minimum_required(VERSION 3.16)
project(rudy_mmbert_sdpa_batched C)
enable_testing()
add_library(rudy_mmbert_sdpa_batch STATIC
 ../../../src/ai/native/mmbert_sdpa_reference.c
 ../../../src/ai/native/mmbert_sdpa_batch.c)
target_include_directories(rudy_mmbert_sdpa_batch PUBLIC ../../../include)
set_target_properties(rudy_mmbert_sdpa_batch PROPERTIES C_STANDARD 11)
add_executable(rml11_sdpa_batch_test ../../../tests/rml11_sdpa_batch_test.c)
target_link_libraries(rml11_sdpa_batch_test PRIVATE rudy_mmbert_sdpa_batch)
if(NOT MSVC)
 target_link_libraries(rml11_sdpa_batch_test PRIVATE m)
endif()
add_test(NAME rml11_sdpa_batch_f64 COMMAND rml11_sdpa_batch_test)
