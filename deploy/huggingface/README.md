---
title: TruthLens AI
emoji: 🔎
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.1
python_version: "3.11"
app_file: space_app.py
pinned: false
short_description: Multilingual fact-checking for claims, images and video
---

# TruthLens AI

Multilingual (English / Hindi / Hinglish) misinformation checker. Paste a claim or upload a
news screenshot: TruthLens retrieves matching fact-checks (BM25 + multilingual-E5), reads live
web evidence, and gives a verdict with sources and an explanation.

Source code: https://github.com/Radhey777/Truthlens_AI

Optional Space secret: `GOOGLE_FACTCHECK_API_KEY` enables the Google Fact Check API.
