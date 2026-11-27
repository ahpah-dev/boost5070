@echo off
rem Optional: PyTorch benchmark tool (python -m boost5070.app). CUDA 13 build; Blackwell needs CUDA 12.8+.
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 || exit /b 1
.venv\Scripts\python -m pip install customtkinter transformers || exit /b 1
