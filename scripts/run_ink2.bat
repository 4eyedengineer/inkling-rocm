@echo off
rem One-shot engine run for measurements.
rem   run_ink2.bat <ids_file> <ctx> <chunk> <n_gen> <reserve_mib> [extra engine flags]   (env vars such as INK2_PROF=1 pass through)
rem Example: set INK2_PROF=1 && run_ink2.bat logs\ids_16384.txt 17000 2048 32 1500
setlocal
call "%~dp0env_rocm.bat" || exit /b 1
if not defined INK2_EXE set "INK2_EXE=%INKLING_ROOT%\build-ink2\strata-ink2.exe"
if not defined INK2_KV set "INK2_KV=i8r"
set "IDS=%~1"
set "CTX=%~2"
set "CHUNK=%~3"
set "NGEN=%~4"
set "RES=%~5"
shift & shift & shift & shift & shift
"%INK2_EXE%" --model "%INKLING_ROOT%\models\inkling-q8kxl-official-layout" --tokens-file "%INKLING_ROOT%\%IDS%" --ctx %CTX% --chunk %CHUNK% --tc 1 --kv %INK2_KV% --n %NGEN% --vram-reserve-mib %RES% %1 %2 %3 %4 %5 %6 %7 %8 %9
