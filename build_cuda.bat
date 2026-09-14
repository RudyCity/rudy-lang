@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "build\Release" mkdir "build\Release"
echo Compiling rudy_cuda.dll with NVCC CUDA 12.6...
nvcc -shared -O3 -arch=sm_86 src\cuda\rudy_cuda.cu src\cuda\rudy_cuda_ext.cu src\cuda\rudy_cuda_rmdl.cu -o build\Release\rudy_cuda.dll
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] rudy_cuda.dll successfully compiled!
    if defined LOCALAPPDATA (
        if not exist "%LOCALAPPDATA%\rudy\bin" mkdir "%LOCALAPPDATA%\rudy\bin"
        copy /Y build\Release\rudy_cuda.dll "%LOCALAPPDATA%\rudy\bin\rudy_cuda.dll"
    )
) else (
    echo [ERROR] CUDA Compilation failed!
)

echo Building rudy.exe with CMake...
cmake --build build --config Release
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] rudy.exe successfully built!
    copy /Y build\Release\rudy.exe a user-local bin\rudy.exe
)

