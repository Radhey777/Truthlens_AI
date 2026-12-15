#!/usr/bin/env bash
# TruthLens AI demo (macOS / Linux). First run installs packages (~10 min).
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv && source .venv/bin/activate
  pip install --upgrade pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements-demo.txt
else
  source .venv/bin/activate
fi
export TRUTHLENS_DATA="$(pwd)"
python app/app.py --config configs/demo.yaml
