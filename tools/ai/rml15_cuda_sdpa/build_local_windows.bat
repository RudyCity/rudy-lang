@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cmake -S tools/ai/rml15_cuda_sdpa -B build/rml15-mmbert/cuda-msvc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=86
if errorlevel 1 exit /b 2
cmake --build build/rml15-mmbert/cuda-msvc -j 4
if errorlevel 1 exit /b 3
exit /b 0
