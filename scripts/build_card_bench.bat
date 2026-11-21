@echo off
rem Builds and runs the standalone card benchmark (bandwidth, WMMA, hipBLAS GEMM, launch cost). Needs the RX 7900 XTX.
rem   build_card_bench.bat [bw] [wmma] [gemm] [launch]
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
set "OUT=%INKLING_ROOT%\build-card-bench"
if not exist "%OUT%" mkdir "%OUT%"
clang++ -x hip --offload-arch=gfx1100 -O3 -std=c++17 "--rocm-path=%ROCM%" "--rocm-device-lib-path=%ROCM%\lib\llvm\amdgcn\bitcode" -Wno-unused-result -Wno-deprecated-declarations ^
  "%~dp0..\tests\card_bench.cpp" -o "%OUT%\card_bench.exe" -L "%ROCM%\lib" -lamdhip64 -lhipblas -lrocblas || exit /b 1
"%OUT%\card_bench.exe" %*
