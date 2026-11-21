@echo off
rem Builds Strata's strata-ink2 (Inkling-2-Mini engine) for gfx1100 with ROCm clang, outside Strata's full CMake tree.
rem   build_ink2.bat [extra clang flags]       -> <root>\build-ink2\strata-ink2.exe
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
set "SRC=%INKLING_ROOT%\strata-ink2\engine"
set "OUT=%INKLING_ROOT%\build-ink2"
if not exist "%OUT%" mkdir "%OUT%"
set "SHIM=%SRC%\include\strata\hip_compat"
set "COMMON=-x hip --offload-arch=gfx1100 -O3 -std=c++20 --rocm-path=%ROCM% --rocm-device-lib-path=%ROCM%\lib\llvm\amdgcn\bitcode -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_HIP_ARCHS=\"gfx1100\" -include %SHIM%\cuda_runtime.h -I %SHIM% -I %SRC%\include -I %SRC%\src -fno-gpu-rdc -fgpu-default-stream=per-thread -Wno-unused-command-line-argument -Wno-deprecated-declarations"
echo [1/3] compile ink2_engine.cu
clang++ %COMMON% %* -c "%SRC%\src\inkling2\ink2_engine.cu" -o "%OUT%\ink2_engine.o" 2> "%OUT%\compile.log"
if errorlevel 1 (echo COMPILE FAILED, see %OUT%\compile.log & exit /b 1)
echo [2/3] compile core/device.cu (WDDM-aware free VRAM: DXGI budget)
clang++ %COMMON% -c "%SRC%\src\core\device.cu" -o "%OUT%\device.o" 2> "%OUT%\compile_device.log"
if errorlevel 1 (echo COMPILE FAILED, see %OUT%\compile_device.log & exit /b 1)
echo [3/3] link
clang++ "%OUT%\ink2_engine.o" "%OUT%\device.o" -o "%OUT%\strata-ink2.exe" -L "%ROCM%\lib" -lamdhip64 -lhipblas -lrocblas -ldxgi 2> "%OUT%\link.log"
if errorlevel 1 (echo LINK FAILED, see %OUT%\link.log & exit /b 1)
echo built %OUT%\strata-ink2.exe
