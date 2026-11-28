@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "build\Release" mkdir "build\Release"
echo Compiling rudy_cuda.dll with NVCC CUDA 12.6...
nvcc -shared -O3 --use_fast_math -Xptxas -O3,-v -arch=sm_86 -std=c++17 src\cuda\rudy_cuda.cu src\cuda\rudy_cuda_ext.cu src\cuda\rudy_cuda_rmdl.cu src\cuda\rudy_mmbert_sdpa.cu -o build\Release\rudy_cuda.dll
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] rudy_cuda.dll successfully compiled!
    if defined LOCALAPPDATA (
        if not exist "%LOCALAPPDATA%\rudy\bin" mkdir "%LOCALAPPDATA%\rudy\bin"
        copy /Y build\Release\rudy_cuda.dll "%LOCALAPPDATA%\rudy\bin\rudy_cuda.dll"
    )
    copy /Y build\Release\rudy_cuda.dll "%LOCALAPPDATA%\Programs\rudy\rudy_cuda.dll"
    copy /Y build\Release\rudy_cuda.dll "%USERPROFILE%\.local\bin\rudy_cuda.dll"
    copy /Y build\Release\rudy_cuda.dll "%USERPROFILE%\bin\rudy_cuda.dll"
) else (
    echo [ERROR] CUDA Compilation failed!
)

echo Building rudy.exe with CMake...
cmake --build build --config Release
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] rudy.exe successfully built!
    copy /Y build\Release\rudy.exe "%LOCALAPPDATA%\Programs\rudy\rudy.exe"
    copy /Y build\Release\rudy.exe "%USERPROFILE%\.local\bin\rudy.exe"
    copy /Y build\Release\rudy.exe "%USERPROFILE%\bin\rudy.exe"
)


