@echo off
rem Chat app needs Python 3.10+ (py launcher) and an NVIDIA GPU. The inference engine is downloaded inside the app.
py -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
echo Done. Launch with run.bat
