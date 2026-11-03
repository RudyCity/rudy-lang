cmake_minimum_required(VERSION 3.22)
project(rudy_mmbert_sdpa_fp32_experimental LANGUAGES CUDA)
add_library(rudy_mmbert_sdpa_fp32 SHARED ../../../src/cuda/rudy_mmbert_sdpa_f32.cu)
set_target_properties(rudy_mmbert_sdpa_fp32 PROPERTIES CUDA_STANDARD 17)

# Disabled by default; never ship a production DLL with deliberate failure switches.
option(RUDY_MMBERT_TEST_FAULT_INJECTION "Enable local fault-injection test hook only" OFF)
if(RUDY_MMBERT_TEST_FAULT_INJECTION)
  target_compile_definitions(rudy_mmbert_sdpa_fp32 PRIVATE RUDY_MMBERT_TEST_FAULT_INJECTION=1)
endif()
