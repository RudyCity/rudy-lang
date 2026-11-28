@echo off
setlocal
set "RUDY_ROOT=%~dp0..\..\.."
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cmake -S tools/ai/rml11_cuda_sdpa -B build/rml11-mmbert/cuda-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=86
if errorlevel 1 exit /b 2
cmake --build build/rml11-mmbert/cuda-ninja
if errorlevel 1 exit /b 3
ctest --test-dir build/rml11-mmbert/cuda-ninja --output-on-failure
if errorlevel 1 exit /b 4
exit /b 0
