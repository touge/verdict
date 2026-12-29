@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

title verdict-audio
cd /d "%~dp0"

rem -----------------------------------------------------------------
rem verdict (Audio QC Backend) Windows Launcher (aligned with KamlPro)
rem
rem Usage:
rem   launcher.bat                       -> default 0.0.0.0:8765
rem   launcher.bat 8766                  -> shortcut for port 8766
rem   launcher.bat --port 8766           -> specify port
rem   launcher.bat --host 127.0.0.1      -> specify host (--listen / -ip)
rem   launcher.bat --host 127.0.0.1 --port 8766
rem   launcher.bat --no-pause            -> never pause on exit (for KamlPro)
rem -----------------------------------------------------------------
set "HOST=0.0.0.0"
set "PORT=8765"
set "NO_PAUSE=false"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto detect_env

set "ARG=%~1"
if not "!ARG:~0,1!"=="-" (
    set "PORT=%~1"
    shift
    goto parse_args
)

if /i "%~1"=="--port" (
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="-port" (
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="-p" (
    set "PORT=%~2"
    shift
    shift
    goto parse_args
)

if /i "%~1"=="--host" (
    set "HOST=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="-host" (
    set "HOST=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="-ip" (
    set "HOST=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--listen" (
    set "NEXT_ARG=%~2"
    if "!NEXT_ARG!"=="" (
        set "HOST=0.0.0.0"
        shift
    ) else if "!NEXT_ARG:~0,1!"=="-" (
        set "HOST=0.0.0.0"
        shift
    ) else (
        set "HOST=%~2"
        shift
        shift
    )
    goto parse_args
)
if /i "%~1"=="-listen" (
    set "NEXT_ARG=%~2"
    if "!NEXT_ARG!"=="" (
        set "HOST=0.0.0.0"
        shift
    ) else if "!NEXT_ARG:~0,1!"=="-" (
        set "HOST=0.0.0.0"
        shift
    ) else (
        set "HOST=%~2"
        shift
        shift
    )
    goto parse_args
)

if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=true"
    shift
    goto parse_args
)

set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto parse_args

:detect_env
echo ==========================================================
echo   verdict (Audio QC Backend) Startup Script
echo ==========================================================
echo [INFO] Working directory: %CD%

rem Python env priority: local python3.11 -> python3.* -> .venv -> venv -> conda -> system python
set "PYTHON_EXE="

if exist "%~dp0python3.11\python.exe" (
    set "PYTHON_EXE=%~dp0python3.11\python.exe"
    set "PATH=%~dp0python3.11;%~dp0python3.11\Scripts;%~dp0python3.11\Library\bin;!PATH!"
    echo [INFO] Found local env: %~dp0python3.11
    goto python_found
)

for /d %%D in ("%~dp0python3.*") do (
    if exist "%%D\python.exe" (
        set "PYTHON_EXE=%%D\python.exe"
        set "PATH=%%D;%%D\Scripts;%%D\Library\bin;!PATH!"
        echo [INFO] Found local env: %%D
        goto python_found
    )
)

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
    set "PATH=%~dp0.venv\Scripts;!PATH!"
    echo [INFO] Found .venv: %~dp0.venv
    goto python_found
)

if exist "%~dp0.venv\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\python.exe"
    set "PATH=%~dp0.venv;%~dp0.venv\Scripts;%~dp0.venv\Library\bin;!PATH!"
    echo [INFO] Found .venv: %~dp0.venv
    goto python_found
)

if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
    set "PATH=%~dp0venv\Scripts;!PATH!"
    echo [INFO] Found venv: %~dp0venv
    goto python_found
)

where conda >nul 2>&1
if %ERRORLEVEL% equ 0 (
    for %%E in (verdict kalm) do (
        call conda activate %%E >nul 2>&1
        if !ERRORLEVEL! equ 0 (
            set "PYTHON_EXE=python"
            echo [INFO] Activated conda env: %%E
            goto python_found
        )
    )
)

where python >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "PYTHON_EXE=python"
    echo [INFO] Using system python
    goto python_found
)

echo [ERROR] No usable Python environment found!
set "EXIT_CODE=1"
goto final_exit

:python_found
set "PYTHONUNBUFFERED=1"
set "PYTHONUTF8=1"

echo [INFO] Python: !PYTHON_EXE!
for /f "delims=" %%V in ('"!PYTHON_EXE!" --version 2^>^&1') do echo [INFO] %%V

"!PYTHON_EXE!" -c "import fastapi, uvicorn, yaml, numpy" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Missing core packages [fastapi, uvicorn, pyyaml, numpy].
    echo [HINT] Run: "!PYTHON_EXE!" -m pip install -r requirements.txt
    set "EXIT_CODE=1"
    goto final_exit
)

echo.
echo [Launcher] Starting verdict-audio on !HOST!:!PORT! ...
echo [Command] "!PYTHON_EXE!" -m uvicorn src.main:app --host !HOST! --port !PORT!!EXTRA_ARGS!
echo.

"!PYTHON_EXE!" -m uvicorn src.main:app --host !HOST! --port !PORT!!EXTRA_ARGS!
set "EXIT_CODE=%ERRORLEVEL%"

:final_exit
echo.
echo ==========================================================
echo   verdict-audio stopped (Exit Code: %EXIT_CODE%)
echo ==========================================================
if "%NO_PAUSE%"=="false" (
    if %EXIT_CODE% neq 0 (
        echo.
        pause
    )
)

endlocal
exit /b %EXIT_CODE%
