@echo off
rem Needs Python 3.10+ (py launcher). CUDA 13 build of PyTorch: Blackwell (RTX 50xx) needs CUDA 12.8 or newer.
py -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
echo Done. Launch with run.bat
