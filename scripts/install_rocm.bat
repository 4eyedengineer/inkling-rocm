@echo off
rem Creates the isolated ROCm venv (about 7 GB). Python 3.12, TheRock stable 10.2.0, gfx1100 device code only.
if not defined INKLING_ROOT set "INKLING_ROOT=%~dp0..\.."
for %%I in ("%INKLING_ROOT%") do set "INKLING_ROOT=%%~fI"
set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PY%" set "PY=py -3.12"
if not exist "%INKLING_ROOT%\.rocm-win\Scripts\python.exe" %PY% -m venv "%INKLING_ROOT%\.rocm-win" || exit /b 1
"%INKLING_ROOT%\.rocm-win\Scripts\python.exe" -m pip install --disable-pip-version-check --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx1100]==10.2.0" || exit /b 1
"%INKLING_ROOT%\.rocm-win\Scripts\python.exe" -m pip install --disable-pip-version-check ninja || exit /b 1
"%INKLING_ROOT%\.rocm-win\Scripts\rocm-sdk.exe" init || exit /b 1
"%INKLING_ROOT%\.rocm-win\Scripts\rocm-sdk.exe" test
