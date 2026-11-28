cmake_minimum_required(VERSION 3.20)
project(rudy_e33f_quality_runner C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT DEFINED RUDY_ROOT)
  get_filename_component(RUDY_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
endif()
include_directories("${RUDY_ROOT}/include" "${RUDY_ROOT}/src/ai/native")
set(S
  "${RUDY_ROOT}/src/ai/rudy_tensor_mmap_adapter.c"
  "${RUDY_ROOT}/src/ai/native/model.c"
  "${RUDY_ROOT}/src/ai/native/tensor.c"
  "${RUDY_ROOT}/src/ai/native/tokenizer.c"
  "${RUDY_ROOT}/src/ai/native/lfm3.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_shortconv.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_attention.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_kv_fp16.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_attention_model.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_ffn.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_forward.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_sampling.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_generate.c"
  "${RUDY_ROOT}/src/ai/native/lfm3_chat.c"
  "${RUDY_ROOT}/src/ai/native/cpu/scalar.c"
  "${RUDY_ROOT}/src/ai/native/cpu/lfm3_qk.c"
  "${RUDY_ROOT}/src/ai/native/cpu/lfm3_qk_avx2.c"
  "${RUDY_ROOT}/src/ai/native/cpu/lfm3_qk_neon.c"
  "${RUDY_ROOT}/src/ai/native/cpu/lfm3_matvec.c"
)
add_executable(rudy_e33f_quality_runner "${CMAKE_CURRENT_LIST_DIR}/quality_runner.c" ${S})
if(MSVC)
  target_compile_options(rudy_e33f_quality_runner PRIVATE /O2 /W4 /D_CRT_SECURE_NO_WARNINGS /arch:AVX2)
else()
  target_compile_options(rudy_e33f_quality_runner PRIVATE -O3 -Wall -Wextra)
  target_link_libraries(rudy_e33f_quality_runner PRIVATE m pthread)
endif()
