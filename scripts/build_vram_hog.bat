@echo off
rem Builds the VRAM hog used to test how the engine reacts to another process taking video memory.
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
set "OUT=%INKLING_ROOT%\build-card-bench"
if not exist "%OUT%" mkdir "%OUT%"
clang++ -x hip --offload-arch=gfx1100 -O2 -std=c++17 "--rocm-path=%ROCM%" "--rocm-device-lib-path=%ROCM%\lib\llvm\amdgcn\bitcode" -Wno-unused-result ^
  "%~dp0..\tests\vram_hog.cpp" -o "%OUT%\vram_hog.exe" -L "%ROCM%\lib" -lamdhip64 || exit /b 1
echo built %OUT%\vram_hog.exe
