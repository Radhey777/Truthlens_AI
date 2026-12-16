"""Hugging Face Spaces entry point for TruthLens AI.

Spaces runs `python space_app.py` with no arguments, so this sets the demo config
and the data folder, then starts app/app.py exactly as run_demo.sh would.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TRUTHLENS_DATA", str(ROOT))
os.environ.setdefault("GRADIO_SERVER_NAME", "0.0.0.0")

# The XLM-R weights live in Git LFS (~1.1 GB). Fetch them on first start instead of
# uploading them to the Space.
WEIGHTS = ROOT / "models" / "text_verifier" / "model.safetensors"
WEIGHTS_URL = ("https://media.githubusercontent.com/media/Radhey777/Truthlens_AI/"
               "main/models/text_verifier/model.safetensors")
if not WEIGHTS.exists() or WEIGHTS.stat().st_size < 1_000_000:
    import shutil
    import urllib.request

    print("Downloading claim-verifier weights (~1.1 GB)...")
    tmp = WEIGHTS.with_suffix(".part")
    with urllib.request.urlopen(WEIGHTS_URL) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(WEIGHTS)
sys.argv = [str(ROOT / "app" / "app.py"), "--config", "configs/demo.yaml", "--no-browser"]
runpy.run_path(sys.argv[0], run_name="__main__")
