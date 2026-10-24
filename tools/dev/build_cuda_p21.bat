@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0..\.."
nvcc -shared -O3 --use_fast_math -arch=sm_86 src\cuda\rudy_cuda.cu src\cuda\rudy_cuda_ext.cu src\cuda\rudy_cuda_rmdl.cu -o build\Release\rudy_cuda.dll
exit /b %ERRORLEVEL%
