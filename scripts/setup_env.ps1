<#
.SYNOPSIS
    Sets up Python 3.11 virtual environment with CUDA PyTorch and project dependencies.
#>
$ErrorActionPreference = "Stop"

Write-Host "[1/4] Creating Python 3.11 virtual environment in .venv..." -ForegroundColor Cyan
py -3.11 -m venv .venv

Write-Host "[2/4] Upgrading pip..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "[3/4] Installing project requirements..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "[4/4] Installing PyTorch with CUDA 12.4 (overriding CPU wheel)..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --force-reinstall --no-deps

Write-Host "`nVerifying CUDA availability:" -ForegroundColor Green
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
