@echo off
rem Builds llama.cpp (branch inkling-1m-rocm) with the HIP backend for gfx1100 into <root>\build-hip.
rem   build_llama.bat            incremental build
rem   build_llama.bat clean      reconfigure from scratch
setlocal enabledelayedexpansion
call "%~dp0env_rocm.bat" || exit /b 1
set "SRC=%INKLING_ROOT%\ext\llama.cpp"
set "BUILD=%INKLING_ROOT%\build-hip"
if /i "%1"=="clean" if exist "%BUILD%" rmdir /s /q "%BUILD%"
if not exist "%BUILD%\build.ninja" (
  cmake -G Ninja -S "%SRC%" -B "%BUILD%" -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=OFF "-DAMDGPU_TARGETS=gfx1100" "-DGPU_TARGETS=gfx1100" ^
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON ^
    "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" ^
    "-DCMAKE_PREFIX_PATH=%ROCM_F%" "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" ^
    "-DCMAKE_CXX_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%BITCODE%" || exit /b 1
)
cmake --build "%BUILD%" --target llama-server llama-cli llama-completion llama-bench llama-batched-bench llama-perplexity llama-tokenize || exit /b 1
echo build ok: %BUILD%\bin
