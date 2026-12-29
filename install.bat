@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

title verdict-audio installer
cd /d "%~dp0"

rem -----------------------------------------------------------------
rem verdict (Audio QC Backend) Windows Automated Installer
rem
rem Tested baseline:
rem   Windows + RTX 4090 + Python 3.11 + torch 2.11.0+cu128
rem   transformers 5.27.1 + gptqmodel 7.1.0 + tokenicer 0.0.13
rem   setuptools<82 + triton-windows 3.6.x + qwen-asr (--no-deps)
rem
rem Usage:
rem   install.bat                                 -> full GPU install (cu128)
rem   install.bat --cpu-only                      -> Stage 0/1 CPU MVP only
rem   install.bat --cuda cu126                    -> choose PyTorch CUDA wheel
rem   install.bat --mirror https://mirrors.aliyun.com/pypi/simple/
rem   install.bat --proxy http://127.0.0.1:10077  -> for GitHub clone (pypcre)
rem   install.bat --env-dir python3.11            -> custom conda prefix dir
rem   install.bat --skip-pynini                   -> skip conda-forge pynini
rem   install.bat --no-pause                      -> never pause on exit
rem -----------------------------------------------------------------
set "CUDA_TAG=cu128"
set "CPU_ONLY=false"
set "SKIP_PYNINI=false"
set "NO_PAUSE=false"
set "ENV_DIR=%~dp0python3.11"
set "PIP_MIRROR="
set "PROXY_URL="
set "PIP_EXTRA="

:parse_args
if "%~1"=="" goto start_install

if /i "%~1"=="--help" goto show_help
if /i "%~1"=="-h" goto show_help

if /i "%~1"=="--cpu-only" (
    set "CPU_ONLY=true"
    shift
    goto parse_args
)
if /i "%~1"=="--skip-pynini" (
    set "SKIP_PYNINI=true"
    shift
    goto parse_args
)
if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=true"
    shift
    goto parse_args
)
if /i "%~1"=="--cuda" (
    set "CUDA_TAG=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--env-dir" (
    set "ENV_DIR=%~f2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--mirror" (
    set "PIP_MIRROR=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--proxy" (
    set "PROXY_URL=%~2"
    shift
    shift
    goto parse_args
)

echo [WARN] Unknown option ignored: %~1
shift
goto parse_args

:show_help
echo Usage: install.bat [options]
echo   --cpu-only              Install core CPU packages only (Stage 0/1)
echo   --cuda ^<cu124^|cu126^|cu128^>  PyTorch CUDA wheel tag (default: cu128)
echo   --env-dir ^<path^>        Target env directory (default: .\python3.11)
echo   --mirror ^<url^>          Optional PyPI mirror URL
echo   --proxy ^<url^>           Optional HTTP/HTTPS proxy for GitHub builds
echo   --skip-pynini           Skip conda-forge pynini install
echo   --no-pause              Exit without pausing
endlocal
exit /b 0

:start_install
echo ==========================================================
echo   verdict (Audio QC Backend) - Windows Installer
echo ==========================================================
echo [INFO] Project dir : %CD%
echo [INFO] Env dir     : !ENV_DIR!
echo [INFO] Mode        : CPU_ONLY=!CPU_ONLY! CUDA=!CUDA_TAG!

if not "!PIP_MIRROR!"=="" (
    set "PIP_EXTRA=-i !PIP_MIRROR!"
    echo [INFO] PyPI mirror : !PIP_MIRROR!
)
if not "!PROXY_URL!"=="" (
    set "HTTP_PROXY=!PROXY_URL!"
    set "HTTPS_PROXY=!PROXY_URL!"
    set "NO_PROXY=mirrors.aliyun.com,pypi.tuna.tsinghua.edu.cn,127.0.0.1,localhost"
    echo [INFO] Proxy       : !PROXY_URL!
)

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"

rem --- Step 1: Detect or create Python 3.11 environment ---
set "PYTHON_EXE="
set "HAS_CONDA=false"
where conda >nul 2>&1
if %ERRORLEVEL% equ 0 set "HAS_CONDA=true"

if exist "!ENV_DIR!\python.exe" (
    set "PYTHON_EXE=!ENV_DIR!\python.exe"
    echo [STEP 1/7] Reusing existing env: !ENV_DIR!
) else if exist "!ENV_DIR!\Scripts\python.exe" (
    set "PYTHON_EXE=!ENV_DIR!\Scripts\python.exe"
    echo [STEP 1/7] Reusing existing venv: !ENV_DIR!
) else (
    if "!HAS_CONDA!"=="false" (
        echo [ERROR] conda not found and "!ENV_DIR!\python.exe" does not exist.
        echo [HINT] Install Miniconda/Anaconda or create a Python 3.11 env first.
        set "EXIT_CODE=1"
        goto final_exit
    )
    echo [STEP 1/7] Creating conda Python 3.11 env at: !ENV_DIR!
    call conda create -p "!ENV_DIR!" python=3.11 -y
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to create conda env.
        set "EXIT_CODE=1"
        goto final_exit
    )
    set "PYTHON_EXE=!ENV_DIR!\python.exe"
)

set "PATH=!ENV_DIR!;!ENV_DIR!\Scripts;!ENV_DIR!\Library\bin;!PATH!"
for /f "delims=" %%V in ('"!PYTHON_EXE!" --version 2^>^&1') do echo [INFO] %%V

rem --- Step 2: Core CPU packages ---
echo.
echo [STEP 2/7] Installing core CPU requirements...
"!PYTHON_EXE!" -m pip install !PIP_EXTRA! -r requirements.txt
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install requirements.txt
    set "EXIT_CODE=1"
    goto final_exit
)

if /i "!CPU_ONLY!"=="true" (
    echo.
    echo [INFO] --cpu-only set, skipping GPU/model dependencies.
    goto verify_env
)

rem --- Step 3: pynini via conda-forge ---
echo.
if /i "!SKIP_PYNINI!"=="true" (
    echo [STEP 3/7] Skipping pynini [--skip-pynini].
) else if "!HAS_CONDA!"=="true" (
    if exist "!ENV_DIR!\conda-meta" (
        echo [STEP 3/7] Installing pynini from conda-forge...
        call conda install -p "!ENV_DIR!" -c conda-forge pynini -y
        if !ERRORLEVEL! neq 0 (
            echo [WARN] conda pynini install failed; WeTextProcessing may need manual setup.
        )
    ) else (
        echo [WARN] Env is not a conda env; skipping conda-forge pynini.
    )
) else (
    echo [WARN] conda not found; pynini on Windows requires conda-forge.
)

rem --- Step 4: PyTorch with CUDA ---
echo.
echo [STEP 4/7] Checking / installing CUDA PyTorch (!CUDA_TAG!)...
"!PYTHON_EXE!" -c "import torch, sys; sys.exit(0 if (torch.cuda.is_available() and getattr(torch.version, 'cuda', None)) else 1)" >nul 2>&1
if !ERRORLEVEL! equ 0 (
    for /f "delims=" %%T in ('"!PYTHON_EXE!" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"') do echo [INFO] Keeping existing CUDA PyTorch: %%T
) else (
    "!PYTHON_EXE!" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/!CUDA_TAG!
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to install torch/torchaudio from !CUDA_TAG! index.
        set "EXIT_CODE=1"
        goto final_exit
    )
)

rem Ensure torchvision matches CUDA torch (--no-deps avoids replacing torch)
"!PYTHON_EXE!" -c "import torchvision" >nul 2>&1
if !ERRORLEVEL! neq 0 (
    echo [INFO] Installing torchvision --no-deps from !CUDA_TAG!...
    "!PYTHON_EXE!" -m pip install torchvision --index-url https://download.pytorch.org/whl/!CUDA_TAG! --no-deps
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to install torchvision.
        set "EXIT_CODE=1"
        goto final_exit
    )
)

rem --- Step 5: Main ML & audio dependencies ---
echo.
echo [STEP 5/7] Installing transformers, funasr, modelscope, audio utils...
"!PYTHON_EXE!" -m pip install !PIP_EXTRA! "transformers>=4.51.0" "accelerate>=0.34.0" "funasr>=1.1.0" "modelscope>=1.18.0" "soundfile>=0.12.1" "librosa>=0.10.2" "qwen-omni-utils>=0.0.8" "WeTextProcessing>=1.0.3" "pypinyin>=0.51.0"
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install core ML/audio packages.
    set "EXIT_CODE=1"
    goto final_exit
)

rem qwen-asr MUST use --no-deps to prevent downgrading transformers 5.x to 4.57.6
echo [INFO] Installing qwen-asr (--no-deps to keep transformers 5.x)...
"!PYTHON_EXE!" -m pip install !PIP_EXTRA! --no-deps "qwen-asr>=0.0.6"
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install qwen-asr.
    set "EXIT_CODE=1"
    goto final_exit
)

rem --- Step 6: AWQ stack for Windows + transformers 5.x ---
echo.
echo [STEP 6/7] Installing AWQ stack (pypcre, gptqmodel==7.1.0, tokenicer==0.0.13, triton-windows)...
rem Explicit generator avoids GBK vswhere decode error on Chinese Windows
set "CMAKE_GENERATOR=Visual Studio 17 2022"
"!PYTHON_EXE!" -c "import pypcre" >nul 2>&1
if !ERRORLEVEL! neq 0 (
    "!PYTHON_EXE!" -m pip install !PIP_EXTRA! --no-build-isolation "pypcre>=0.3.2"
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to build pypcre.
        echo [HINT] Ensure VS 2022 Build Tools C++/CMake are installed; retry with --proxy http://127.0.0.1:PORT if GitHub clone timed out.
        set "EXIT_CODE=1"
        goto final_exit
    )
)

"!PYTHON_EXE!" -m pip install !PIP_EXTRA! --no-build-isolation "gptqmodel==7.1.0"
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install gptqmodel==7.1.0.
    set "EXIT_CODE=1"
    goto final_exit
)

"!PYTHON_EXE!" -m pip install !PIP_EXTRA! --no-build-isolation "tokenicer==0.0.13" "setuptools<82"
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install tokenicer==0.0.13 / setuptools^<82.
    set "EXIT_CODE=1"
    goto final_exit
)

"!PYTHON_EXE!" -m pip install !PIP_EXTRA! "triton-windows>=3.6,<3.7"
if !ERRORLEVEL! neq 0 (
    echo [ERROR] Failed to install triton-windows.
    set "EXIT_CODE=1"
    goto final_exit
)

:verify_env
echo.
echo [STEP 7/7] Verifying installed environment...
if /i "!CPU_ONLY!"=="true" (
    "!PYTHON_EXE!" -c "import fastapi, uvicorn, yaml, numpy, pydantic; print('OK core:', fastapi.__version__, numpy.__version__)"
) else (
    "!PYTHON_EXE!" -c "import fastapi, uvicorn, yaml, numpy, torch, torchvision, transformers, funasr, qwen_asr, gptqmodel, tokenicer, triton, pypinyin; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('transformers:', transformers.__version__, 'gptqmodel:', gptqmodel.__version__, 'triton:', triton.__version__); assert torch.cuda.is_available(), 'CUDA is NOT available (torch may have been overwritten by CPU build)!'"
)
set "EXIT_CODE=%ERRORLEVEL%"

:final_exit
echo.
echo ==========================================================
if !EXIT_CODE! equ 0 (
    echo   Installation complete! Next: download models via models\README.md
    echo   and start server with: launcher.bat
) else (
    echo   Installation failed. Exit Code: !EXIT_CODE!
)
echo ==========================================================
if /i "!NO_PAUSE!"=="false" (
    if !EXIT_CODE! neq 0 pause
)
endlocal
exit /b %EXIT_CODE%
