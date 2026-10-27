@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cmake -S third_party/llama.cpp -B build/llama-edge-cuda-ninja -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_CUDA_GRAPHS=OFF
if errorlevel 1 exit /b 1
cmake --build build/llama-edge-cuda-ninja --target llama --parallel 4
exit /b %ERRORLEVEL%
