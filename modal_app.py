"""Deploy the TruthLens demo (Gradio, CPU) on Modal.

    pip install modal && modal token new
    modal deploy modal_app.py

The image bakes in every model the demo uses (XLM-R verifier weights from Git LFS,
multilingual-E5, the NLI reader, EasyOCR), so a cold start only has to load them.
Optional: `modal secret create truthlens GOOGLE_FACTCHECK_API_KEY=...` and add it below.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE = "/root/truthlens"
WEIGHTS_URL = ("https://media.githubusercontent.com/media/Radhey777/Truthlens_AI/"
               "main/models/text_verifier/model.safetensors")


def _load_app():
    """Import app/app.py as a module with the demo config."""
    import importlib.util
    import os
    import sys

    os.environ.setdefault("TRUTHLENS_DATA", REMOTE)
    sys.path[:0] = [REMOTE, f"{REMOTE}/app"]
    spec = importlib.util.spec_from_file_location("tl_app", f"{REMOTE}/app/app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CONFIG = Path(REMOTE) / "configs" / "demo.yaml"
    return mod


def _build_dense():
    """indexes/kb_demo/dense.npy is not in git (*.npy is ignored), and without it the app cannot
    match claims to stored fact-checks. Rebuild the multilingual-E5 embeddings from docs.pkl."""
    import os
    import pickle
    import sys

    os.environ.setdefault("TRUTHLENS_DATA", REMOTE)
    sys.path.insert(0, REMOTE)
    from truthlens.retrieval.index import HybridRetriever

    kb = Path(REMOTE) / "indexes" / "kb_demo"
    with open(kb / "docs.pkl", "rb") as f:
        docs = pickle.load(f)
    # Apply the current text of the hand-written demo fact-checks (data/demo_kb.jsonl) to the stored index.
    import json

    fixed = {r["id"]: r["text"] for r in map(json.loads, open(Path(REMOTE) / "data" / "demo_kb.jsonl"))}
    for d in docs:
        if d.doc_id in fixed:
            d.text = fixed[d.doc_id]
    print("Updated demo entries:", sum(d.doc_id in fixed for d in docs))
    HybridRetriever(dense_model="intfloat/multilingual-e5-small").build(docs).save(kb)
    print(f"Built dense index for {len(docs)} fact-checks")


def _warm():
    """Load every model once (same steps as app.py's __main__), so downloads land in the image."""
    tl = _load_app()
    pp = tl.pipe()
    pp._nli()
    if pp.retriever is not None and pp.retriever.dense is not None:
        pp.retriever.dense.encode(["warm up"], "query")
    if pp.verifier is not None:
        pp.verifier.verify("warm up", ["warm up"])
    if pp._nli() is not None:
        pp._nli().score("warm up", ["warm up"])
    if pp.cfg.get("ocr"):
        from truthlens.image.ocr import reader

        reader()
    print("Modules not loaded:", list(pp.warnings_init) or "none")
    return tl


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "gradio==6.33.1", "fastapi", "numpy>=1.26", "pandas>=2.1", "scikit-learn>=1.4", "pyyaml>=6.0",
        "requests>=2.31", "regex>=2024.1", "ftfy>=6.1", "emoji>=2.10", "langid>=1.1.6", "rank-bm25>=0.2.2",
        "faiss-cpu>=1.8", "transformers>=4.44", "sentence-transformers>=3.0", "sentencepiece", "protobuf",
        "pillow>=10.0", "opencv-python-headless>=4.9", "open_clip_torch>=2.24", "ddgs>=9.0",
        "matplotlib>=3.8", "easyocr>=1.7",
    )
    .add_local_dir(ROOT / "app", f"{REMOTE}/app", copy=True)
    .add_local_dir(ROOT / "truthlens", f"{REMOTE}/truthlens", copy=True, ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "configs", f"{REMOTE}/configs", copy=True)
    .add_local_dir(ROOT / "indexes", f"{REMOTE}/indexes", copy=True)
    .add_local_dir(ROOT / "data", f"{REMOTE}/data", copy=True)
    .add_local_dir(ROOT / "models", f"{REMOTE}/models", copy=True, ignore=["**/model.safetensors"])
    .run_commands(f"curl -fL --retry 3 -o {REMOTE}/models/text_verifier/model.safetensors {WEIGHTS_URL}")
    .env({"TRUTHLENS_DATA": REMOTE})
    .run_function(_build_dense, cpu=8, memory=8192, timeout=1800)
    .run_function(_warm)
)

app = modal.App("truthlens-ai", image=image)


@app.function(cpu=4, memory=8192, timeout=600, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def ui():
    import gradio as gr
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app

    tl = _warm()
    theme = gr.themes.Base(primary_hue="red", neutral_hue="neutral")
    return mount_gradio_app(FastAPI(), tl.build(), path="/", css=tl.CSS, head=tl.HEAD, theme=theme)
