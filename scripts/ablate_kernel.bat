@echo off
rem Builds the kernel test with an ablation (INKREL_ABL=0..3) and runs the 2048 x 32768 benchmark.
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
set "OUT=%INKLING_ROOT%\build-kernel-test"
if not exist "%OUT%" mkdir "%OUT%"
clang++ -x hip --offload-arch=gfx1100 -O3 -std=c++17 -DINKREL_ABL=%1 "--rocm-path=%ROCM%" "--rocm-device-lib-path=%ROCM%\lib\llvm\amdgcn\bitcode" ^
  -I "%~dp0..\kernels" "%~dp0..\tests\relpos_fa_test.cpp" -o "%OUT%\relpos_fa_abl%1.exe" -L "%ROCM%\lib" -lamdhip64 2>nul || exit /b 1
"%OUT%\relpos_fa_abl%1.exe" bench 2048 32768 8 | findstr bench
