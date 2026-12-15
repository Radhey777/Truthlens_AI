#!/usr/bin/env bash
# Deploy the TruthLens demo to a Hugging Face Space (free CPU hardware is enough).
#   1. pip install -U huggingface_hub  (or: brew install hf)   and   hf auth login
#   2. ./scripts/deploy_hf_space.sh <hf-username>/truthlens-ai
# The XLM-R weights (~1.1 GB, Git LFS) are not uploaded: space_app.py downloads them on first start.
set -euo pipefail
cd "$(dirname "$0")/.."
SPACE="${1:?usage: $0 <hf-username>/<space-name>}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
# Only what the demo needs at runtime.
cp -R app truthlens configs models indexes data space_app.py "$STAGE"/
cp deploy/huggingface/README.md deploy/huggingface/requirements.txt "$STAGE"/

hf repos create "$SPACE" --type space --sdk gradio --exist-ok
hf upload "$SPACE" "$STAGE" . --type space --exclude "**/__pycache__/**" --exclude "models/text_verifier/model.safetensors" \
  --commit-message "Deploy TruthLens demo"
echo "Space: https://huggingface.co/spaces/$SPACE"
