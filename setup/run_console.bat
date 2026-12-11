@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo [Child Face Finder] Console mode starting...
set "CFF_START_FOLDER="
if "%~1"=="" goto :program_folder
set "CFF_START_FOLDER=%~f1\."

:program_folder
cd /d "%~dp0.."
if errorlevel 1 goto :bad_folder
title Child Face Finder console launcher
echo [1/2] Checking private CPython 3.11.16 environment...
if not exist "venv\Scripts\python.exe" goto :not_installed
if not exist "setup\repair_venv.ps1" goto :not_installed
if not exist "app\app.py" goto :missing_app

set "POWERSHELL_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if defined PROCESSOR_ARCHITEW6432 if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "POWERSHELL_EXE=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%POWERSHELL_EXE%" set "POWERSHELL_EXE=powershell.exe"

"%POWERSHELL_EXE%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%CD%\setup\repair_venv.ps1"
if errorlevel 1 goto :broken

echo [2/2] Starting application with console diagnostics...
if not defined CFF_START_FOLDER goto :no_argument
"venv\Scripts\python.exe" -X faulthandler "app\app.py" "%CFF_START_FOLDER%"
set "RC=%ERRORLEVEL%"
goto :finished

:no_argument
"venv\Scripts\python.exe" -X faulthandler "app\app.py"
set "RC=%ERRORLEVEL%"

:finished
echo.
echo Application exit code: %RC%
pause
exit /b %RC%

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
