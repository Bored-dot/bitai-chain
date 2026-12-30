@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

rem One-click native Windows launcher for bitAI GPU miners and validators.
rem Installs a local venv, prefers CUDA PyTorch when nvidia-smi is present,
rem persists the wallet SURI, then starts miner.py. Option [2] Full Node
rem starts bitai-node with full sync against the live EU public bootnode.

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
set "LOCAL_URL=ws://127.0.0.1:9944"
set "RPC_URL=%PUBLIC_URL%"
set "BOOTNODE=/dns4/boot1.bitaichain.org/tcp/30333/ws/p2p/12D3KooWSEiQYheHxeFKzSCYPtJaWRYDEMPDPg6T33TtxJJ774D9"
set "CUDA_INDEX=https://download.pytorch.org/whl/cu124"
set "ROLE=both"
set "INTENSITY=auto"
if defined BITAI_INTENSITY set "INTENSITY=%BITAI_INTENSITY%"
set "WALLET_PATH=%WALLET_FILE%"
set "PYTHON_EXE="
set "HAS_NVIDIA=0"
set "CHECK_ONLY=0"
set "FULL_NODE_MODE=0"
set "BLOCK_PRODUCER_MODE=0"
set "NODE_BIN="
set "NODE_CACHE_DIR=%USERPROFILE%\.cache\bitai-node"
set "NODE_DATA_DIR=%USERPROFILE%\.local\share\bitai-node"
set "NODE_LOG=%NODE_CACHE_DIR%\node.log"
set "NODE_ERR_LOG=%NODE_CACHE_DIR%\node.err.log"
set "NODE_PID_FILE=%NODE_CACHE_DIR%\node.pid"
set "NODE_WAIT_SECONDS=180"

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
call :check_dataset_deps
call :choose_connection
if errorlevel 1 goto :fail
call :choose_role
if errorlevel 1 goto :fail
call :choose_intensity
if errorlevel 1 goto :fail
call :ensure_wallet
if errorlevel 1 goto :fail
if "%FULL_NODE_MODE%"=="1" (
  call :ensure_local_node
  if errorlevel 1 goto :fail
)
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

:check_dataset_deps
if not exist "%VENV_PY%" exit /b 0
"%VENV_PY%" -c "import pyarrow" >nul 2>&1
if errorlevel 1 (
  echo pyarrow is missing. Apache Parquet datasets need miner-client\requirements.txt. Installing pyarrow.
  "%VENV_PY%" -m pip install -q "pyarrow>=15.0.0"
  "%VENV_PY%" -c "import pyarrow" >nul 2>&1
  if errorlevel 1 (
    echo pyarrow is still missing. Apache Parquet datasets need miner-client\requirements.txt.
    echo Install with: miner-client\.venv\Scripts\python.exe -m pip install -r miner-client\requirements.txt
    echo Baseline mining can continue; paid .parquet rounds need this package.
  ) else (
    echo pyarrow is installed.
  )
) else (
  echo pyarrow is installed.
)
"%VENV_PY%" -c "import transformers" >nul 2>&1
if errorlevel 1 (
  echo transformers is missing. LoRA .safetensors adapters need miner-client\requirements.txt. Installing transformers.
  "%VENV_PY%" -m pip install -q "transformers>=4.40.0"
  "%VENV_PY%" -c "import transformers" >nul 2>&1
  if errorlevel 1 (
    echo transformers is still missing. LoRA .safetensors adapters need miner-client\requirements.txt.
    echo Install with: miner-client\.venv\Scripts\python.exe -m pip install -r miner-client\requirements.txt
    echo Baseline mining can continue; LoRA rounds need this package.
  ) else (
    echo transformers is installed.
  )
) else (
  echo transformers is installed.
)
exit /b 0

:choose_connection
echo.
echo Connection mode:
echo   [1] Fast Start (Recommended — Connect to Public Mainnet RPC)
echo       Uses the public wss:// endpoint immediately (zero chain sync wait).
echo   [2] Full Node (Decentralized P2P Node)
echo       Starts bitai-node locally with --sync full against the EU bootnode
echo       and mines against %LOCAL_URL%.
echo   [3] Full Node + Block Producer
echo       Starts the local node with --validator and --rpc-methods unsafe,
echo       waits until isSyncing is false, then registers as a block producer.
set "MODE_CHOICE="
set /p "MODE_CHOICE=Choice [1]: "
if "%MODE_CHOICE%"=="" set "MODE_CHOICE=1"
if "%MODE_CHOICE%"=="1" (
  set "FULL_NODE_MODE=0"
  set "BLOCK_PRODUCER_MODE=0"
  set "RPC_URL=%PUBLIC_URL%"
)
if "%MODE_CHOICE%"=="2" (
  set "FULL_NODE_MODE=1"
  set "BLOCK_PRODUCER_MODE=0"
  set "RPC_URL=%LOCAL_URL%"
)
if "%MODE_CHOICE%"=="3" (
  set "FULL_NODE_MODE=1"
  set "BLOCK_PRODUCER_MODE=1"
  set "RPC_URL=%LOCAL_URL%"
)
if /I "%MODE_CHOICE%"=="full" (
  set "FULL_NODE_MODE=1"
  set "BLOCK_PRODUCER_MODE=0"
  set "RPC_URL=%LOCAL_URL%"
)
if /I "%MODE_CHOICE%"=="producer" (
  set "FULL_NODE_MODE=1"
  set "BLOCK_PRODUCER_MODE=1"
  set "RPC_URL=%LOCAL_URL%"
)
if /I "%MODE_CHOICE%"=="fast" (
  set "FULL_NODE_MODE=0"
  set "BLOCK_PRODUCER_MODE=0"
  set "RPC_URL=%PUBLIC_URL%"
)
if not "%MODE_CHOICE%"=="1" if not "%MODE_CHOICE%"=="2" if not "%MODE_CHOICE%"=="3" if /I not "%MODE_CHOICE%"=="full" if /I not "%MODE_CHOICE%"=="producer" if /I not "%MODE_CHOICE%"=="fast" (
  echo Unknown choice '%MODE_CHOICE%'. Using Fast Start.
  set "FULL_NODE_MODE=0"
  set "BLOCK_PRODUCER_MODE=0"
  set "RPC_URL=%PUBLIC_URL%"
)
if "%BLOCK_PRODUCER_MODE%"=="1" (
  echo Mode    Full Node + Block Producer
) else if "%FULL_NODE_MODE%"=="1" (
  echo Mode    Full Node
) else (
  echo Mode    Fast Start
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

:choose_intensity
if defined BITAI_INTENSITY (
  echo GPU     intensity %INTENSITY%
  exit /b 0
)
echo.
echo GPU intensity mode (training math stays identical in every mode):
echo   1: light   quieter GPU, longer inter-step sleeps
echo   2: medium  balanced sleeps
echo   3: high    full speed, no extra sleeps
echo   4: auto    thermal/power closed loop (default)
set "INTENSITY_CHOICE="
set /p "INTENSITY_CHOICE=Choice [4]: "
if "%INTENSITY_CHOICE%"=="" set "INTENSITY_CHOICE=4"
set "INTENSITY=auto"
if "%INTENSITY_CHOICE%"=="1" set "INTENSITY=light"
if "%INTENSITY_CHOICE%"=="2" set "INTENSITY=medium"
if "%INTENSITY_CHOICE%"=="3" set "INTENSITY=high"
if "%INTENSITY_CHOICE%"=="4" set "INTENSITY=auto"
if /I "%INTENSITY_CHOICE%"=="light" set "INTENSITY=light"
if /I "%INTENSITY_CHOICE%"=="medium" set "INTENSITY=medium"
if /I "%INTENSITY_CHOICE%"=="high" set "INTENSITY=high"
if /I "%INTENSITY_CHOICE%"=="auto" set "INTENSITY=auto"
if /I not "%INTENSITY_CHOICE%"=="1" if /I not "%INTENSITY_CHOICE%"=="2" if /I not "%INTENSITY_CHOICE%"=="3" if /I not "%INTENSITY_CHOICE%"=="4" if /I not "%INTENSITY_CHOICE%"=="light" if /I not "%INTENSITY_CHOICE%"=="medium" if /I not "%INTENSITY_CHOICE%"=="high" if /I not "%INTENSITY_CHOICE%"=="auto" (
  echo Unknown intensity '%INTENSITY_CHOICE%'. Using auto.
  set "INTENSITY=auto"
)
echo GPU     intensity %INTENSITY%
exit /b 0

:wallet_file_ready
set "CHECK_WALLET=%~1"
if not exist "%CHECK_WALLET%" exit /b 1
"%VENV_PY%" -c "from pathlib import Path; import sys; p=Path(sys.argv[1]); t=p.read_text(encoding='utf-8') if p.is_file() else ''; sys.exit(0 if 'BITAI_SURI=' in t or 'SURI=' in t else 1)" "%CHECK_WALLET%"
exit /b %ERRORLEVEL%

:write_wallet_suri
set "TARGET_WALLET=%~1"
set "BITAI_PASTED_SURI=%~2"
"%VENV_PY%" -c "from pathlib import Path; import os, sys; p=Path(sys.argv[1]); s=os.environ.get('BITAI_PASTED_SURI','').strip().strip('\"');
p.write_text('# bitAI miner wallet. Keep this file private. Never commit it to Git.\nBITAI_SURI=\"'+s.replace('\"','')+'\"\n', encoding='utf-8')" "%TARGET_WALLET%"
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

:rpc_reachable
"%VENV_PY%" -c "import socket,sys; s=socket.socket(); s.settimeout(1.5); rc=s.connect_ex(('127.0.0.1',9944)); s.close(); sys.exit(0 if rc==0 else 1)"
exit /b %ERRORLEVEL%

:find_node_binary
set "NODE_BIN="
if exist "%REPO_ROOT%\target\release\bitai-node.exe" set "NODE_BIN=%REPO_ROOT%\target\release\bitai-node.exe"
if not defined NODE_BIN if exist "%REPO_ROOT%\target\release\solochain-template-node.exe" set "NODE_BIN=%REPO_ROOT%\target\release\solochain-template-node.exe"
if defined NODE_BIN exit /b 0
exit /b 1

:node_pid_running
if not exist "%NODE_PID_FILE%" exit /b 1
set "NODE_PID="
set /p "NODE_PID="<"%NODE_PID_FILE%"
if not defined NODE_PID exit /b 1
powershell -NoProfile -Command "if (Get-Process -Id $env:NODE_PID -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
exit /b %ERRORLEVEL%

:ensure_local_node
echo.
call :rpc_reachable
if not errorlevel 1 (
  echo Local node is reachable at %LOCAL_URL%
  if "%BLOCK_PRODUCER_MODE%"=="1" (
    "%VENV_PY%" -c "import json,sys,urllib.request; req=urllib.request.Request('http://127.0.0.1:9944', data=json.dumps({'id':1,'jsonrpc':'2.0','method':'author_hasSessionKeys','params':['0x'+'00'*64]}).encode(), headers={'Content-Type':'application/json'});
try:
    payload=json.loads(urllib.request.urlopen(req, timeout=5).read().decode())
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(payload, dict) and 'result' in payload else 1)"
    if errorlevel 1 (
      echo Option 3 needs a local validator node with --validator and --rpc-methods unsafe.
      echo Stop the existing node on 127.0.0.1:9944, then rerun and choose [3].
      exit /b 1
    )
  )
  exit /b 0
)
call :node_pid_running
if not errorlevel 1 (
  echo Waiting for the local bitAI node to open %LOCAL_URL%
  set "WAITED=0"
  goto :wait_for_rpc
)
call :find_node_binary
if errorlevel 1 (
  where cargo >nul 2>&1
  if errorlevel 1 (
    echo Full Node needs a local bitai-node.exe binary.
    echo Build it from the repository root with:
    echo   cargo build --release
    echo Then rerun start-windows.bat and choose [2] Full Node.
    echo Fast Start [1] does not need a local node.
    exit /b 1
  )
  echo Building bitai-node from source with cargo build --release ...
  pushd "%REPO_ROOT%"
  cargo build --release
  set "BUILD_RC=!ERRORLEVEL!"
  popd
  if not "!BUILD_RC!"=="0" (
    echo cargo build --release failed.
    exit /b 1
  )
  call :find_node_binary
  if errorlevel 1 (
    echo cargo build --release finished, but bitai-node.exe was not found.
    exit /b 1
  )
)
if not exist "%NODE_CACHE_DIR%" mkdir "%NODE_CACHE_DIR%"
if not exist "%NODE_DATA_DIR%" mkdir "%NODE_DATA_DIR%"
echo Starting local bitAI node in the background
echo Node binary  %NODE_BIN%
echo Chain        --chain mainnet
echo Base path    %NODE_DATA_DIR%
echo P2P port     30333
echo RPC port     9944
echo Sync         --sync full
echo Bootnode     %BOOTNODE%
echo Peers        --in-peers 50 --out-peers 50
if "%BLOCK_PRODUCER_MODE%"=="1" echo Role         --validator --rpc-methods unsafe
echo Node log     %NODE_LOG%
if "%BLOCK_PRODUCER_MODE%"=="1" (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath $env:NODE_BIN -ArgumentList @('--base-path',$env:NODE_DATA_DIR,'--chain','mainnet','--validator','--port','30333','--rpc-port','9944','--rpc-methods','unsafe','--sync','full','--bootnodes',$env:BOOTNODE,'--in-peers','50','--out-peers','50') -RedirectStandardOutput $env:NODE_LOG -RedirectStandardError $env:NODE_ERR_LOG -WindowStyle Hidden -PassThru | ForEach-Object { $_.Id } | Set-Content -Encoding ascii $env:NODE_PID_FILE"
  rem Unsafe RPC stays on the default loopback bind. Do not add --rpc-external.
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath $env:NODE_BIN -ArgumentList @('--base-path',$env:NODE_DATA_DIR,'--chain','mainnet','--port','30333','--rpc-port','9944','--sync','full','--bootnodes',$env:BOOTNODE,'--in-peers','50','--out-peers','50') -RedirectStandardOutput $env:NODE_LOG -RedirectStandardError $env:NODE_ERR_LOG -WindowStyle Hidden -PassThru | ForEach-Object { $_.Id } | Set-Content -Encoding ascii $env:NODE_PID_FILE"
)
if errorlevel 1 (
  echo Could not start the local bitAI node.
  exit /b 1
)
set "WAITED=0"
:wait_for_rpc
call :rpc_reachable
if not errorlevel 1 (
  echo Local node is reachable at %LOCAL_URL%
  exit /b 0
)
call :node_pid_running
if errorlevel 1 (
  if exist "%NODE_PID_FILE%" (
    echo The local bitAI node exited before RPC became ready.
    if exist "%NODE_LOG%" (
      echo Last node log lines:
      powershell -NoProfile -Command "Get-Content -Path $env:NODE_LOG -Tail 40"
    )
    if exist "%NODE_ERR_LOG%" powershell -NoProfile -Command "Get-Content -Path $env:NODE_ERR_LOG -Tail 40"
    exit /b 1
  )
)
if !WAITED! GEQ %NODE_WAIT_SECONDS% (
  echo Timed out waiting for the local node at %LOCAL_URL%
  if exist "%NODE_LOG%" (
    echo Last node log lines:
    powershell -NoProfile -Command "Get-Content -Path $env:NODE_LOG -Tail 40"
  )
  if exist "%NODE_ERR_LOG%" powershell -NoProfile -Command "Get-Content -Path $env:NODE_ERR_LOG -Tail 40"
  exit /b 1
)
timeout /t 1 /nobreak >nul
set /a WAITED+=1
goto :wait_for_rpc

:launch_miner
echo.
echo Starting miner.py --role %ROLE% --url %RPC_URL% --intensity %INTENSITY%
echo Wallet file: %WALLET_PATH%
echo.
set "BITAI_WALLET_FILE=%WALLET_PATH%"
set "BITAI_URL=%RPC_URL%"
set "BITAI_ROLE=%ROLE%"
set "BITAI_INTENSITY=%INTENSITY%"
pushd "%MINER_DIR%"
if "%BLOCK_PRODUCER_MODE%"=="1" (
  "%VENV_PY%" miner.py --url %RPC_URL% --role %ROLE% --intensity %INTENSITY% --register-block-producer
) else (
  "%VENV_PY%" miner.py --url %RPC_URL% --role %ROLE% --intensity %INTENSITY%
)
set "MINER_RC=!ERRORLEVEL!"
popd
if not "%MINER_RC%"=="0" (
  echo miner.py exited with code %MINER_RC%.
  exit /b 1
)
exit /b 0
