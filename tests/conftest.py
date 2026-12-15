import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:9")  # guaranteed-unavailable port: tests exercise fallbacks
os.environ.pop("GOOGLE_FACTCHECK_API_KEY", None)
