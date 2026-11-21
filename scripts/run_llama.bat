@echo off
rem run_llama.bat <exe> [args...]   runs a binary from build-hip\bin with the isolated ROCm runtime on PATH
call "%~dp0env_rocm.bat" || exit /b 1
for /f "tokens=1,* delims= " %%a in ("%*") do (set "EXE=%%a" & set "ARGS=%%b")
"%INKLING_ROOT%\build-hip\bin\%EXE%" %ARGS%
