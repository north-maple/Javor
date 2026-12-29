@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Sweeper RL - Environment Setup

set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" goto checkver

echo [1/3] Creating .venv with bundled Python 3.12 runtime ...
if exist "runtime\python312\python.exe" (
  "runtime\python312\python.exe" -m venv .venv
) else (
  py -3.12 -m venv .venv >nul 2>nul
  if not exist "%VPY%" python -m venv .venv
)
if not exist "%VPY%" (
  echo [ERROR] Cannot create .venv.
  echo         Extract the complete package ^(runtime\python312 must exist^)
  echo         or install 64-bit Python 3.12 and retry.
  exit /b 1
)

:checkver
"%VPY%" -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)"
if errorlevel 1 (
  echo [ERROR] .venv exists but is not Python 3.12.
  echo         Delete the .venv folder and run setup_env.bat again.
  exit /b 1
)

echo [2/3] Installing dependencies offline from _wheels ...
"%VPY%" -c "import pip" >nul 2>nul
if errorlevel 1 (
  "%VPY%" -m ensurepip --upgrade >nul 2>nul
)
"%VPY%" -c "import pip" >nul 2>nul
if not errorlevel 1 goto use_module_pip

rem pip is unavailable (e.g. ensurepip blocked): use the pip wheel directly.
set "ZIPPIP="
for %%W in ("runtime\python312\Lib\ensurepip\_bundled\pip-*.whl") do set "ZIPPIP=%%~fW"
if not defined ZIPPIP goto no_pip
echo       Using pip directly from its bundled wheel ...
"%VPY%" "%ZIPPIP%\pip" install --disable-pip-version-check --no-index --find-links _wheels -r requirements.txt
if errorlevel 1 goto install_failed
goto after_install

:use_module_pip
"%VPY%" -m pip install --disable-pip-version-check --no-index --find-links _wheels -r requirements.txt
if errorlevel 1 goto install_failed

:after_install
echo [3/3] Checking imports ...
"%VPY%" -c "import gymnasium,numpy,pygame,stable_baselines3,torch; print('OK gymnasium',gymnasium.__version__,'numpy',numpy.__version__,'pygame',pygame.__version__,'sb3',stable_baselines3.__version__,'torch',torch.__version__)"
if errorlevel 1 exit /b 1
echo.
echo Setup finished. Double-click run.bat to start.
exit /b 0

:no_pip
echo [ERROR] pip is unavailable and the bundled pip wheel was not found.
echo         Extract the complete package and retry.
exit /b 1

:install_failed
echo [ERROR] Dependency install failed. Make sure the whole folder was extracted.
exit /b 1
