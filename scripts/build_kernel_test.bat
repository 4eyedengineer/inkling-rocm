@echo off
rem Builds and runs the standalone fused-attention kernel test (needs the RX 7900 XTX).
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
set "OUT=%INKLING_ROOT%\build-kernel-test"
if not exist "%OUT%" mkdir "%OUT%"
clang++ -x hip --offload-arch=gfx1100 -O3 -std=c++17 "--rocm-path=%ROCM%" "--rocm-device-lib-path=%ROCM%\lib\llvm\amdgcn\bitcode" ^
  -I "%~dp0..\kernels" "%~dp0..\tests\relpos_fa_test.cpp" -o "%OUT%\relpos_fa_test.exe" -L "%ROCM%\lib" -lamdhip64 || exit /b 1
"%OUT%\relpos_fa_test.exe" %*
