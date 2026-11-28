cmake_minimum_required(VERSION 3.16)
project(rudy_mmbert_text_inference_ffi C)
enable_testing()
set(RUDY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." CACHE PATH "Rudy project root")
set(TOKENIZER_LIBDIR "${RUDY_ROOT}/build/rml10-mmbert/cargo/debug" CACHE PATH "Rust tokenizer ABI")
set(MODEL_LIBDIR "${RUDY_ROOT}/build/rml12-mmbert/cargo/release" CACHE PATH "Rust encoder ABI")
set(TOKENIZER_JSON "" CACHE FILEPATH "Original pinned tokenizer fixture")
set(MODEL_SAFETENSORS "" CACHE FILEPATH "Original pinned model fixture")
if(NOT EXISTS "${TOKENIZER_JSON}" OR NOT EXISTS "${MODEL_SAFETENSORS}")
 message(FATAL_ERROR "Supply original -DTOKENIZER_JSON and -DMODEL_SAFETENSORS")
endif()
if(NOT EXISTS "${TOKENIZER_LIBDIR}/rudy_mmbert_tokenizer.dll.lib" OR NOT EXISTS "${MODEL_LIBDIR}/rudy_mmbert_safetensors.dll.lib")
 message(FATAL_ERROR "Build the native Rust ABI shared libraries before compiling this isolated test")
endif()
add_executable(rml12_native_text_infer ../../../tests/rml12_native_text_infer.c)
target_include_directories(rml12_native_text_infer PRIVATE ../../../include)
target_link_libraries(rml12_native_text_infer PRIVATE
 "${TOKENIZER_LIBDIR}/rudy_mmbert_tokenizer.dll.lib"
 "${MODEL_LIBDIR}/rudy_mmbert_safetensors.dll.lib")
add_custom_command(TARGET rml12_native_text_infer POST_BUILD
 COMMAND ${CMAKE_COMMAND} -E copy_if_different
 "${TOKENIZER_LIBDIR}/rudy_mmbert_tokenizer.dll" "$<TARGET_FILE_DIR:rml12_native_text_infer>"
 COMMAND ${CMAKE_COMMAND} -E copy_if_different
 "${MODEL_LIBDIR}/rudy_mmbert_safetensors.dll" "$<TARGET_FILE_DIR:rml12_native_text_infer>"
)
add_test(NAME rml12_full_native_text_to_logits
 COMMAND rml12_native_text_infer "${TOKENIZER_JSON}" "${MODEL_SAFETENSORS}")
