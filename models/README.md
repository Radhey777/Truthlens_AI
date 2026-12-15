# models/ — put trained model files here

| File / folder | What it enables | How to get it |
|---|---|---|
| `text_verifier/` (folder with `config.json`, `model.safetensors`, tokenizer files) | Claim verifier (XLM-R): fake/real for claims that have no matching fact-check | Kaggle: run the text notebook, download `text_verifier_model.zip`, unzip here so this folder contains `config.json` |
| `aigen_head.pt` | AI-generated photo detection | `python scripts/train_aigen.py features && python scripts/train_aigen.py probe`, then copy `checkpoints/aigen/clip_mlp_sdv14.pt` here as `aigen_head.pt` |
| `video_deepfake.pt` | Deepfake video detection | `python scripts/train_video.py`, then copy `checkpoints/video/best.pt` here as `video_deepfake.pt` |

Restart the demo after adding a file. The app lists missing modules in "Context & diagnostics" → `warnings`.
