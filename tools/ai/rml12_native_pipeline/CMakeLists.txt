cmake_minimum_required(VERSION 3.16)
project(rudy_mmbert_native_pipeline C)
enable_testing()
set(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(TOKEN_BIN "${ROOT}/build/rml10-mmbert/cargo/release" CACHE PATH "Rust tokenizer cdylib")
set(MODEL_BIN "${ROOT}/build/rml12-mmbert/cargo/release" CACHE PATH "Rust model cdylib")
set(TOKENIZER_JSON "" CACHE FILEPATH "Read-only original tokenizer.json")
set(MODEL_SAFETENSORS "" CACHE FILEPATH "Read-only original model.safetensors")
foreach(p "${TOKEN_BIN}/rudy_mmbert_tokenizer.dll.lib"
          "${MODEL_BIN}/rudy_mmbert_safetensors.dll.lib"
          "${TOKENIZER_JSON}" "${MODEL_SAFETENSORS}")
 if(NOT EXISTS "${p}")
  message(FATAL_ERROR "Missing pinned native test asset: ${p}")
 endif()
endforeach()
add_library(rudy_mmbert_native_pipeline STATIC ../../../src/ai/native/mmbert_pipeline.c)
target_include_directories(rudy_mmbert_native_pipeline PUBLIC ../../../include)
target_link_libraries(rudy_mmbert_native_pipeline PUBLIC
 "${TOKEN_BIN}/rudy_mmbert_tokenizer.dll.lib"
 "${MODEL_BIN}/rudy_mmbert_safetensors.dll.lib")
add_executable(rml12_text_pipeline_test ../../../tests/rml12_text_pipeline_test.c)
target_link_libraries(rml12_text_pipeline_test PRIVATE rudy_mmbert_native_pipeline)
foreach(dll "${TOKEN_BIN}/rudy_mmbert_tokenizer.dll" "${MODEL_BIN}/rudy_mmbert_safetensors.dll")
 add_custom_command(TARGET rml12_text_pipeline_test POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:rml12_text_pipeline_test>")
endforeach()
add_test(NAME rml12_native_text_to_11_heads COMMAND
 rml12_text_pipeline_test "${TOKENIZER_JSON}" "${MODEL_SAFETENSORS}")
add_executable(rml12_native_stream_driver ../../../tests/rml12_native_stream_driver.c)
target_link_libraries(rml12_native_stream_driver PRIVATE rudy_mmbert_native_pipeline)
foreach(dll "${TOKEN_BIN}/rudy_mmbert_tokenizer.dll" "${MODEL_BIN}/rudy_mmbert_safetensors.dll")
 add_custom_command(TARGET rml12_native_stream_driver POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:rml12_native_stream_driver>")
endforeach()
