@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

rem One-click native Windows launcher for bitAI GPU miners and validators.
rem Installs a local venv, prefers CUDA PyTorch when nvidia-smi is present,
rem persists the wallet SURI, then starts miner.py against public mainnet RPC.

set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"
set "MINER_DIR=%REPO_ROOT%\miner-client"
set "VENV_DIR=%MINER_DIR%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "REQ_FILE=%MINER_DIR%\requirements.txt"
set "REQ_HASH_FILE=%VENV_DIR%\.req_hash"
set "WALLET_FILE=%MINER_DIR%\.wallet.env"
set "VALIDATOR_FILE=%MINER_DIR%\.validator.env"
set "PUBLIC_URL=wss://rpc.bitaichain.org"
set "CUDA_INDEX=https://download.pytorch.org/whl/cu124"
set "ROLE=both"
set "WALLET_PATH=%WALLET_FILE%"
set "PYTHON_EXE="
set "HAS_NVIDIA=0"
set "CHECK_ONLY=0"

if /I "%~1"=="--check" set "CHECK_ONLY=1"
if /I "%~1"=="/check" set "CHECK_ONLY=1"

echo.
echo  bitAI Windows launcher
echo  Native GPU miner / validator  ·  %PUBLIC_URL%
echo.

call :require_python
if errorlevel 1 goto :fail
call :require_git
if errorlevel 1 goto :fail

if "%CHECK_ONLY%"=="1" (
  echo Preflight OK: Python 3.10+ and Git are available.
  exit /b 0
)

call :auto_update
call :ensure_venv
if errorlevel 1 goto :fail
call :requirements_unchanged
if not errorlevel 1 (
  echo requirements.txt unchanged; skipping pip install.
) else (
  call :install_torch_and_requirements
  if errorlevel 1 goto :fail
  call :write_req_hash
  if errorlevel 1 goto :fail
)
call :choose_role
if errorlevel 1 goto :fail
call :ensure_wallet
if errorlevel 1 goto :fail
call :launch_miner
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo Launcher stopped. Fix the issue above, then double-click start-windows.bat again.
if not "%CHECK_ONLY%"=="1" pause
exit /b 1

:require_python
set "PYTHON_EXE="
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
  if not errorlevel 1 set "PYTHON_EXE=py -3"
)
if not defined PYTHON_EXE (
  where python >nul 2>&1
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=python"
  )
)
if not defined PYTHON_EXE (
  where python3 >nul 2>&1
  if not errorlevel 1 (
    python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON_EXE=python3"
  )
)
if not defined PYTHON_EXE (
  echo Python 3.10 or newer was not found.
  echo Install 64-bit Python from:
  echo   https://www.python.org/downloads/windows/
  echo During setup, enable "Add python.exe to PATH" and "Install py launcher".
  echo Then reopen this window and run start-windows.bat again.
  exit /b 1
)
echo Python  %PYTHON_EXE%
exit /b 0

:require_git
where git >nul 2>&1
if not errorlevel 1 (
  echo Git     found
  exit /b 0
)
if exist "%ProgramFiles%\Git\cmd\git.exe" set "PATH=%ProgramFiles%\Git\cmd;%PATH%"
if exist "%ProgramFiles(x86)%\Git\cmd\git.exe" set "PATH=%ProgramFiles(x86)%\Git\cmd;%PATH%"
where git >nul 2>&1
if errorlevel 1 (
  echo Git was not found.
  echo Install Git for Windows from:
  echo   https://git-scm.com/download/win
  echo Then reopen this window and run start-windows.bat again.
  exit /b 1
)
echo Git     found
exit /b 0

:auto_update
echo.
echo Checking for updates with git pull --ff-only origin main ...
git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
  echo This folder is not a Git checkout. Continuing with the local files.
  exit /b 0
)
git pull --ff-only origin main
if errorlevel 1 (
  echo Could not fast-forward from origin/main. Continuing with the local files.
  echo This is expected when you are offline or have local modifications.
)
exit /b 0

:ensure_venv
if exist "%VENV_PY%" (
  echo Venv    %VENV_DIR%
  exit /b 0
)
echo Creating virtual environment: %VENV_DIR%
%PYTHON_EXE% -m venv "%VENV_DIR%"
if errorlevel 1 (
  echo Could not create miner-client\.venv. Reinstall Python 3.10+ with venv support.
  exit /b 1
)
if not exist "%VENV_PY%" (
  echo Virtual environment was created, but %VENV_PY% is missing.
  exit /b 1
)
exit /b 0

:detect_nvidia
set "HAS_NVIDIA=0"
where nvidia-smi >nul 2>&1
if not errorlevel 1 set "HAS_NVIDIA=1"
if "%HAS_NVIDIA%"=="0" if exist "%SystemRoot%\System32\nvidia-smi.exe" set "HAS_NVIDIA=1"
if "%HAS_NVIDIA%"=="0" if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "HAS_NVIDIA=1"
if "%HAS_NVIDIA%"=="1" (
  nvidia-smi >nul 2>&1
  if errorlevel 1 set "HAS_NVIDIA=0"
)
exit /b 0

:cuda_torch_ready
"%VENV_PY%" -c "import torch,sys; cuda=getattr(torch.version,'cuda',None); sys.exit(0 if cuda and torch.cuda.is_available() else 1)" >nul 2>&1
exit /b %ERRORLEVEL%

:install_cuda_torch
echo NVIDIA GPU detected. Installing CUDA-enabled PyTorch from:
echo   %CUDA_INDEX%
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
  echo Could not upgrade pip inside miner-client\.venv.
  exit /b 1
)
"%VENV_PY%" -m pip install torch --index-url %CUDA_INDEX%
if errorlevel 1 (
  echo CUDA PyTorch install failed. Check your NVIDIA driver and internet connection.
  echo The launcher will not fall back to a silent CPU-only install on an NVIDIA GPU.
  exit /b 1
)
exit /b 0

:requirements_sha256
set "CURRENT_HASH="
for /f "usebackq delims=" %%H in (`"%VENV_PY%" -c "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "%REQ_FILE%"`) do set "CURRENT_HASH=%%H"
if not defined CURRENT_HASH exit /b 1
exit /b 0

:requirements_unchanged
if not exist "%VENV_PY%" exit /b 1
if not exist "%REQ_FILE%" exit /b 1
if not exist "%REQ_HASH_FILE%" exit /b 1
"%VENV_PY%" -c "from pathlib import Path; import hashlib, sys; req=Path(sys.argv[1]); stored=Path(sys.argv[2]); current=hashlib.sha256(req.read_bytes()).hexdigest(); sys.exit(0 if stored.is_file() and stored.read_text(encoding='utf-8').strip()==current else 1)" "%REQ_FILE%" "%REQ_HASH_FILE%"
exit /b %ERRORLEVEL%

:write_req_hash
call :requirements_sha256
if errorlevel 1 (
  echo Could not hash miner-client\requirements.txt
  exit /b 1
)
"%VENV_PY%" -c "from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2] + '\n', encoding='utf-8')" "%REQ_HASH_FILE%" "%CURRENT_HASH%"
if errorlevel 1 (
  echo Could not write %REQ_HASH_FILE%
  exit /b 1
)
exit /b 0

:install_torch_and_requirements
call :detect_nvidia
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
  echo Could not upgrade pip inside miner-client\.venv.
  exit /b 1
)

if "%HAS_NVIDIA%"=="1" (
  call :cuda_torch_ready
  if errorlevel 1 (
    call :install_cuda_torch
    if errorlevel 1 exit /b 1
  ) else (
    echo CUDA    PyTorch already available
  )
) else (
  echo GPU     nvidia-smi not detected; using the default PyTorch build
)

if not exist "%REQ_FILE%" (
  echo Missing %REQ_FILE%
  exit /b 1
)
echo Installing miner-client requirements ...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 (
  echo pip install -r miner-client\requirements.txt failed.
  exit /b 1
)

rem requirements.txt can pull a newer CPU wheel from PyPI. Re-assert CUDA on NVIDIA hosts.
if "%HAS_NVIDIA%"=="1" (
  call :cuda_torch_ready
  if errorlevel 1 (
    echo Restoring CUDA PyTorch after requirements install ...
    call :install_cuda_torch
    if errorlevel 1 exit /b 1
    call :cuda_torch_ready
    if errorlevel 1 (
      echo CUDA PyTorch is still unavailable. Update the NVIDIA driver, then rerun start-windows.bat.
      exit /b 1
    )
  )
  echo CUDA    torch.cuda.is_available = true
)
exit /b 0

:choose_role
echo.
echo Choose role:
echo   1: Miner
echo   2: Validator
echo   3: Both Miner + Validator
set "ROLE_CHOICE="
set /p "ROLE_CHOICE=Choice [3]: "
if "%ROLE_CHOICE%"=="" set "ROLE_CHOICE=3"
if "%ROLE_CHOICE%"=="1" set "ROLE=miner"
if "%ROLE_CHOICE%"=="2" set "ROLE=validator"
if "%ROLE_CHOICE%"=="3" set "ROLE=both"
if /I "%ROLE_CHOICE%"=="miner" set "ROLE=miner"
if /I "%ROLE_CHOICE%"=="validator" set "ROLE=validator"
if /I "%ROLE_CHOICE%"=="both" set "ROLE=both"
if /I not "%ROLE%"=="miner" if /I not "%ROLE%"=="validator" if /I not "%ROLE%"=="both" (
  echo Unknown role. Using both Miner + Validator.
  set "ROLE=both"
)
if /I "%ROLE%"=="validator" (
  set "WALLET_PATH=%VALIDATOR_FILE%"
) else (
  set "WALLET_PATH=%WALLET_FILE%"
)
echo Role    %ROLE%
exit /b 0

:wallet_file_ready
set "CHECK_WALLET=%~1"
if not exist "%CHECK_WALLET%" exit /b 1
"%VENV_PY%" -c "from pathlib import Path; import sys; p=Path(sys.argv[1]); t=p.read_text(encoding='utf-8') if p.is_file() else ''; sys.exit(0 if 'BITAI_SURI=' in t or 'SURI=' in t else 1)" "%CHECK_WALLET%"
exit /b %ERRORLEVEL%

:write_wallet_suri
set "TARGET_WALLET=%~1"
set "PASTED_SURI=%~2"
"%VENV_PY%" -c "from pathlib import Path; import sys; p=Path(sys.argv[1]); s=sys.argv[2].strip().strip('\"');
p.write_text('# bitAI miner wallet. Keep this file private. Never commit it to Git.\nBITAI_SURI=\"'+s.replace('\"','')+'\"\n', encoding='utf-8')" "%TARGET_WALLET%" "%PASTED_SURI%"
if errorlevel 1 (
  echo Could not write %TARGET_WALLET%
  exit /b 1
)
exit /b 0

:ensure_wallet
echo.
if /I "%ROLE%"=="validator" (
  call :wallet_file_ready "%VALIDATOR_FILE%"
  if not errorlevel 1 (
    echo Wallet  reusing %VALIDATOR_FILE%
    set "WALLET_PATH=%VALIDATOR_FILE%"
    exit /b 0
  )
  call :wallet_file_ready "%WALLET_FILE%"
  if not errorlevel 1 (
    echo A miner wallet already exists at miner-client\.wallet.env
    set "REUSE_MINER="
    set /p "REUSE_MINER=Reuse that wallet for validation? [Y/n]: "
    if /I not "!REUSE_MINER!"=="n" (
      copy /Y "%WALLET_FILE%" "%VALIDATOR_FILE%" >nul
      set "WALLET_PATH=%VALIDATOR_FILE%"
      echo Wallet  copied to %VALIDATOR_FILE%
      exit /b 0
    )
  )
) else (
  call :wallet_file_ready "%WALLET_FILE%"
  if not errorlevel 1 (
    echo Wallet  reusing %WALLET_FILE%
    set "WALLET_PATH=%WALLET_FILE%"
    exit /b 0
  )
)

echo No saved wallet found for this role.
echo Paste a 12-word recovery phrase, URI, or 0x seed, or press Enter to generate a new wallet.
set "PASTED_SURI="
set /p "PASTED_SURI=SURI: "
if not "!PASTED_SURI!"=="" (
  call :write_wallet_suri "!WALLET_PATH!" "!PASTED_SURI!"
  if errorlevel 1 exit /b 1
  echo Wallet  saved to !WALLET_PATH!
  exit /b 0
)

echo Generating a new wallet. Write the 12-word recovery phrase down offline, then type START.
set "BITAI_WALLET_FILE=!WALLET_PATH!"
pushd "%MINER_DIR%"
"%VENV_PY%" miner.py --ensure-wallet
set "ENSURE_RC=!ERRORLEVEL!"
popd
if not "!ENSURE_RC!"=="0" (
  echo Wallet setup failed.
  exit /b 1
)
exit /b 0

:launch_miner
echo.
echo Starting miner.py --role %ROLE% --url %PUBLIC_URL%
echo Wallet file: %WALLET_PATH%
echo.
set "BITAI_WALLET_FILE=%WALLET_PATH%"
set "BITAI_URL=%PUBLIC_URL%"
set "BITAI_ROLE=%ROLE%"
pushd "%MINER_DIR%"
"%VENV_PY%" miner.py --url %PUBLIC_URL% --role %ROLE%
set "MINER_RC=!ERRORLEVEL!"
popd
if not "%MINER_RC%"=="0" (
  echo miner.py exited with code %MINER_RC%.
  exit /b 1
)
exit /b 0
