@echo off
rem Sets up the isolated TheRock ROCm toolchain + MSVC environment (no admin rights, no system changes).
rem   call env_rocm.bat           -> HIP_PATH, ROCM, ROCM_F, BITCODE, PATH, VS environment (vcvars64)
if not defined INKLING_ROOT set "INKLING_ROOT=%~dp0..\.."
for %%I in ("%INKLING_ROOT%") do set "INKLING_ROOT=%%~fI"
set "ROCM_VENV=%INKLING_ROOT%\.rocm-win"
if not exist "%ROCM_VENV%\Scripts\rocm-sdk.exe" (echo ROCm venv missing: run scripts\install_rocm.bat & exit /b 1)
"%ROCM_VENV%\Scripts\rocm-sdk.exe" init >nul 2>&1
for /f "delims=" %%R in ('"%ROCM_VENV%\Scripts\rocm-sdk.exe" path --root') do set "ROCM=%%R"
if not exist "%ROCM%\lib\llvm\bin\clang++.exe" (echo no compiler in "%ROCM%" & exit /b 1)
set "ROCM_F=%ROCM:\=/%"
set "BITCODE=%ROCM_F%/lib/llvm/amdgcn/bitcode"
rem Visual Studio 2022 (linker, C runtime, Windows SDK). Build Tools may live under "Program Files (x86)".
set "VS="
for %%B in ("C:\Program Files\Microsoft Visual Studio\2022" "C:\Program Files (x86)\Microsoft Visual Studio\2022") do (
  for %%E in (Community Professional Enterprise BuildTools) do (
    if not defined VS if exist "%%~B\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VS=%%~B\%%E"
  )
)
if not defined VS (echo Visual Studio 2022 C++ build tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM_VENV%\Scripts;%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
exit /b 0
