@echo off
REM TruthLens AI demo - double-click or run .\run_demo.bat  (Windows)
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating Python environment...
  python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Python 3.10+ is required: https://www.python.org/downloads/
  pause
  exit /b 1
)
.venv\Scripts\python.exe -c "import numpy, torch, gradio, sentence_transformers, faiss, rank_bm25" 2>nul
if errorlevel 1 (
  echo Installing packages - first run takes about 10-15 minutes, do not close this window...
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  .venv\Scripts\python.exe -m pip install -r requirements-demo.txt
)
.venv\Scripts\python.exe -c "import easyocr" 2>nul
if errorlevel 1 (
  echo Installing OCR for screenshots - one time, about 2 minutes...
  .venv\Scripts\python.exe -m pip install easyocr
)
set TRUTHLENS_DATA=%cd%
set PYTHONUTF8=1
.venv\Scripts\python.exe app\app.py --config configs\demo.yaml
pause
