cmake_minimum_required(VERSION 3.22)
project(rudy_mmbert_cuda_reference LANGUAGES C CUDA)
enable_testing()
find_package(CUDAToolkit REQUIRED)
add_library(rudy_mmbert_cpu_ref STATIC
 ../../../src/ai/native/mmbert_sdpa_reference.c
 ../../../src/ai/native/mmbert_sdpa_batch.c)
target_include_directories(rudy_mmbert_cpu_ref PUBLIC ../../../include)
add_library(rudy_mmbert_cuda_ref STATIC ../../../src/cuda/rudy_mmbert_sdpa.cu)
target_include_directories(rudy_mmbert_cuda_ref PUBLIC ../../../include)
set_target_properties(rudy_mmbert_cuda_ref PROPERTIES CUDA_STANDARD 17)
add_executable(rml11_mmbert_cuda_test ../../../tests/rml11_mmbert_cuda_test.cu)
target_include_directories(rml11_mmbert_cuda_test PRIVATE ../../../include)
target_link_libraries(rml11_mmbert_cuda_test PRIVATE
 rudy_mmbert_cpu_ref rudy_mmbert_cuda_ref CUDA::cudart)
set_target_properties(rml11_mmbert_cuda_test PROPERTIES CUDA_STANDARD 17)
add_test(NAME rml11_mmbert_cuda_qkv_f64 COMMAND rml11_mmbert_cuda_test)

# Isolated process-GPU OOM admission + recovery diagnostic; not M5 training proof.
add_executable(rml11_mmbert_cuda_oom_recovery_test
 ../../../tests/rml11_mmbert_cuda_oom_recovery_test.cu)
target_link_libraries(rml11_mmbert_cuda_oom_recovery_test PRIVATE CUDA::cudart)
set_target_properties(rml11_mmbert_cuda_oom_recovery_test PROPERTIES CUDA_STANDARD 17)
add_test(NAME rml11_mmbert_cuda_budget_recovery
 COMMAND rml11_mmbert_cuda_oom_recovery_test)
