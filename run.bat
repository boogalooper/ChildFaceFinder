@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo [Child Face Finder] Starting...
set "CFF_START_FOLDER="
if "%~1"=="" goto :program_folder
set "CFF_START_FOLDER=%~f1\."

:program_folder
cd /d "%~dp0"
if errorlevel 1 goto :bad_folder
title Child Face Finder launcher
echo [1/2] Checking private CPython 3.11.16 environment...
if not exist "venv\Scripts\python.exe" goto :not_installed
if not exist "venv\Scripts\pythonw.exe" goto :not_installed
if not exist "setup\repair_venv.ps1" goto :not_installed
if not exist "app\app.py" goto :missing_app
if not exist "app\launch.py" goto :missing_app

set "POWERSHELL_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if defined PROCESSOR_ARCHITEW6432 if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "POWERSHELL_EXE=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%POWERSHELL_EXE%" set "POWERSHELL_EXE=powershell.exe"

"%POWERSHELL_EXE%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%CD%\setup\repair_venv.ps1"
if errorlevel 1 goto :broken

echo [2/2] Opening Child Face Finder...
if not defined CFF_START_FOLDER goto :no_argument
start "Child Face Finder" "%CD%\venv\Scripts\pythonw.exe" "%CD%\app\launch.py" "%CFF_START_FOLDER%"
if errorlevel 1 goto :launch_failed
exit /b 0

:no_argument
start "Child Face Finder" "%CD%\venv\Scripts\pythonw.exe" "%CD%\app\launch.py"
if errorlevel 1 goto :launch_failed
exit /b 0

:launch_failed
echo Child Face Finder could not be started.
echo Try setup\run_console.bat for diagnostics.
pause
exit /b 1

:not_installed
echo.
echo Private Python environment is not ready in this program folder.
echo Run install.bat in this same folder if the environment is missing.
echo Installer log: "%CD%\childfacefinder_install.log"
pause
exit /b 1

:broken
echo.
echo The private Python environment could not be checked or repaired.
echo See the error above. Installer log: "%CD%\childfacefinder_install.log"
pause
exit /b 1

:missing_app
echo.
echo Application files are missing. Extract the update into the program folder.
pause
exit /b 1

:bad_folder
echo Could not open the program folder.
pause
exit /b 1
