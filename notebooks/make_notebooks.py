"""Generate the per-phase Colab notebooks (python notebooks/make_notebooks.py)."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {"cells": out, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


SETUP = r'''
# --- Common setup: Drive, repo, deps, secrets (re-run at the top of every session) ---
from google.colab import drive
drive.mount('/content/drive')
import os, sys
os.environ['TRUTHLENS_DATA'] = '/content/drive/MyDrive/truthlens'      # all data/checkpoints persist here
REPO = '/content/drive/MyDrive/truthlens/code/truthlens'                # upload/unzip the repo here once
os.makedirs(os.environ['TRUTHLENS_DATA'], exist_ok=True)
%cd {REPO}
!pip -q install -r requirements-colab.txt
sys.path.insert(0, REPO)
# Secrets (Colab sidebar -> key icon). Never paste keys into cells.
from google.colab import userdata
for k in ['GOOGLE_FACTCHECK_API_KEY', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'ICB_ZIP_PASSWORD']:
    try:
        os.environ[k] = userdata.get(k)
    except Exception:
        print('secret not set:', k)
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''

OLLAMA = r'''
# --- Ollama (open-source LLM/VLM, local) ---
!curl -fsSL https://ollama.com/install.sh | sh
import subprocess, time
os.environ['OLLAMA_MODELS'] = '/content/drive/MyDrive/truthlens/ollama_models'   # cache weights on Drive
os.environ['OLLAMA_KEEP_ALIVE'] = '30m'
subprocess.Popen(['ollama', 'serve'], stdout=open('/content/ollama.log', 'w'), stderr=subprocess.STDOUT, env=os.environ)
time.sleep(5)
!ollama pull qwen2.5:7b-instruct-q4_K_M
!ollama pull qwen2.5vl:7b
from truthlens import llm; print('ollama up:', llm.is_available())
'''

NOTEBOOKS = {
    "01_setup_data.ipynb": [
        ("markdown", "# Phase 1 — Setup and data\nDownloads public datasets, checks access-controlled ones, writes data cards."),
        ("code", SETUP),
        ("code", "!python scripts/download_data.py xfact\n!python scripts/download_data.py 5pils --annotations_only\n!python scripts/download_data.py icb   # no-op until ICB_ZIP_PASSWORD is set"),
        ("markdown", "Place Celeb-DF v2 / SDFVD / Chameleon manually under `$TRUTHLENS_DATA/raw/...` once access is granted (see `check` output)."),
        ("code", "!python scripts/download_data.py check\n!python scripts/data_cards.py\n!ls results/data_cards"),
        ("code", "!python -m pytest -q tests"),
    ],
    "02_text_rag.ipynb": [
        ("markdown", "# Phase 2 — Text + RAG\nRetrieval metrics (BM25 / dense / hybrid), claim verifier fine-tuning (XLM-R), KB build."),
        ("code", SETUP),
        ("code", "!python scripts/run_retrieval_eval.py --config configs/retrieval_xfact.yaml\n# when IndicClaimBuster is available:\n# !python scripts/run_retrieval_eval.py --dataset icb"),
        ("markdown", "Verifier: ~28K X-FACT train pairs at max_len 384 is ~1.5 h/epoch on a T4 with fp16. "
                     "Training checkpoints every epoch to Drive; if Colab disconnects just re-run the cell (it resumes). "
                     "For a shorter session set `max_train: 8000` in the config."),
        ("code", "!python scripts/train_text_verifier.py --config configs/text_verifier.yaml"),
        ("code", "!python scripts/build_kb.py --out indexes/kb_main"),
        ("code", "import json; print(json.dumps(json.load(open('results/metrics/text_verifier_xfact.json'))['splits']['test']['per_language'], indent=1))"),
    ],
    "03_aigen.ipynb": [
        ("markdown", "# Phase 3 — AI-generated image detector\nFrozen CLIP ViT-L/14 + trained head (main) and ResNet-50 (baseline).\n\n"
                     "**Data**: GenImage generators are 40–110 GB each, so we download a balanced *sample* file-by-file "
                     "(`sample_genimage.py`, ~8 GB for 24K train images). Alternative: run this notebook as a **Kaggle Notebook** "
                     "with the `vtphatt2/genimage-stable-diffusion-v1-4` dataset attached and set "
                     "`TRUTHLENS_DATA` so that `raw/genimage/stable_diffusion_v_1_4` points to `/kaggle/input/...` (symlink)."),
        ("code", SETUP),
        ("code", "!python scripts/sample_genimage.py --generator stable_diffusion_v_1_4 --split train --n_per_class 13000\n"
                 "!python scripts/sample_genimage.py --generator stable_diffusion_v_1_4 --split val --n_per_class 3000\n"
                 "# cross-generator test sets from the GenImage validation dataset\n"
                 "!python scripts/sample_genimage.py --generator Midjourney --source validation --split val --n_per_class 3000\n"
                 "!python scripts/sample_genimage.py --generator ADM --source validation --split val --n_per_class 3000"),
        ("code", "!python scripts/data_cards.py"),
        ("code", "!python scripts/train_aigen.py features   # resumable; ~25 min on T4 for 24K+ images\n!python scripts/train_aigen.py probe"),
        ("code", "!python scripts/train_aigen.py resnet"),
    ],
    "04_ooc_5pils.ipynb": [
        ("markdown", "# Phase 4 — Out-of-context / temporal context (core contribution)\n"
                     "Downloads 5Pils images (repo script) and RIS evidence text, starts Ollama, runs RAG vs no-RAG."),
        ("code", SETUP),
        ("code", "!python scripts/download_data.py 5pils           # images; slow + polite (sleep between requests)\n"
                 "!python scripts/download_data.py 5pils_evidence  # evidence page text + dates (resumable)"),
        ("code", OLLAMA),
        ("markdown", "Quick check on 50 images first (`max_items: 50`), then the full temporal test split (501 images)."),
        ("code", "!python scripts/run_ooc_5pils.py --config configs/ooc_5pils.yaml"),
    ],
    "05_video.ipynb": [
        ("markdown", "# Phase 5 — Deepfake video\nCeleb-DF v2 if present, else SDFVD. Video-level split."),
        ("code", SETUP),
        ("code", "!pip -q install facenet-pytorch --no-deps   # MTCNN without downgrading torch"),
        ("code", "!python scripts/train_video.py --config configs/video.yaml"),
    ],
    "06_fusion_explain.ipynb": [
        ("markdown", "# Phase 6 — Fusion, explanation, combined evaluation, ablations"),
        ("code", SETUP),
        ("code", OLLAMA),
        ("code", "!python scripts/run_fusion_eval.py --config configs/fusion.yaml"),
        ("code", "from truthlens.pipeline import TruthLens\np = TruthLens.from_config('configs/pipeline.yaml')\n"
                 "r = p.verify('Photo shows Air India flight AI 315 from Hong Kong on fire after landing in New Delhi', post_date='2025-07-23')\n"
                 "print(r.verdict, r.confidence); print(r.explanation); [print(i, e.source, e.date, e.url) for i, e in enumerate(r.evidence[:5])]"),
        ("code", "r = p.verify('यह फोटो 2025 की दिल्ली बाढ़ की है', explain_lang='hi'); print(r.verdict, r.explanation)"),
    ],
    "07_demo.ipynb": [
        ("markdown", "# Phase 7 — Gradio demo"),
        ("code", SETUP),
        ("code", OLLAMA),
        ("code", "!python app/app.py --share"),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        (HERE / name).write_text(json.dumps(nb(cells), indent=1), encoding="utf-8")
        print("wrote", name)
