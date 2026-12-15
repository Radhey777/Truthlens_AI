# TruthLens AI — Results and status

Every number in this file was produced by code in this repository and is stored as JSON in `results/metrics/`. The run log (config, environment, metrics) is in `results/runs/runs.jsonl`. Nothing here is estimated or copied from other papers. Where a phase has not been run yet, its cell says **not run** and names the command that produces it.

**Where these runs happened:** the TruthLens dev sandbox (CPU only, 2 cores, no GPU, no Ollama), on 2026-10-29. Results that need a GPU or the local LLM come from the Colab notebooks and are still to be produced.

## Phase status

| Phase | Built | Run | Result status |
|---|---|---|---|
| 1 Setup & data | download scripts, data cards, data loaders | ✅ X-FACT, 5Pils annotations + evidence text | data cards in `results/data_cards/` |
| 2 Text + RAG | language ID, normalisation, LLM/rule context extraction, hybrid retriever, XLM-R verifier, Fact Check API client | ✅ retrieval (CPU), ✅ TF-IDF baseline (CPU), ✅ XLM-R verifier (Kaggle T4) | **X-FACT fallback: re-run on IndicClaimBuster** |
| 3 AI-image detector | CLIP ViT-L/14 probe, ResNet-50, robustness, EXIF/C2PA | ✅ CLIP probe, quick setting (Kaggle T4, 8K train) | ResNet-50 baseline + full 24K setting not run |
| 4 OOC / temporal (core) | caption → evidence → LLM original context → mismatch; no-RAG baseline | ✅ LLM-free temporal baseline (CPU); ⏳ full LLM/VLM run needs Ollama + 5Pils images (`04_ooc_5pils.ipynb`) | partial |
| 5 Video deepfake | face crops, EfficientNet-B0, video-level split, aggregation | pipeline smoke-tested on synthetic clips only (numbers discarded) | ⏳ `05_video.ipynb`; Celeb-DF pending, SDFVD fallback |
| 6 Fusion + explanation | rules, calibrated LR/MLP + abstention, ablations, grounded explainer | unit-tested | ⏳ needs outputs of phases 2–5 |
| 7 Demo + docs | Gradio app, README, paper text drafts | ✅ | demo cases pending team approval |

## Phase 1: data (from `results/data_cards/`)

- **X-FACT** (with English): 31,373 train / 2,535 dev / 3,826 test / 2,138 OOD / 3,381 zero-shot claims in 13 languages. After the 3-way mapping: 28,440 train and 3,738 test claims. Test label shares: REFUTES 66.4%, SUPPORTS 30.8%, NEI 2.8%.
  - Fact-check-domain snippets: 14.8% of train snippets and 24.4% of test snippets. Leakage risk.
  - **Hindi in X-FACT has no true or mostly-true claims in any split**, so every Hindi claim maps to REFUTES. Hindi per-language verification scores on X-FACT are therefore not informative. Tamil is the only Indic language in X-FACT with SUPPORTS examples.
  - No Hinglish data in X-FACT. Bengali appears only in the zero-shot split.
- **5Pils**: 1,008 / 167 / 501 images, split by time.
  - Fact-check dates: train 2019-01-19 → 2022-05-31; test 2022-09-21 → 2023-12-28.
  - Test set: 373 out-of-context, 96 manipulated, 29 fake, 3 true.
  - OOC detection pairs (claimed vs true context): 568/568 train, 101/101 val, 297/297 test.
- **5Pils evidence text** (`download_data.py 5pils_evidence`):
  - Text extracted for 4,781 of 6,841 reverse-image-search URLs (69.9%). 4,701 of those have a publication date.
  - Failures: 403 ×674, 404 ×393, 429 ×173, proxy/connection errors ×294.
  - After the leakage filter (no fact-check domains, no fact-check article, nothing dated after the fact-check), **only 277 of 501 test images (55%) keep at least one evidence page**, with a mean of 2.78 pages per image.
- **GenImage**: the Kaggle mirror stores individual files, so a balanced sample can be downloaded file by file. The full SD v1.4 subset is 96.6 GB.
  - The validation dataset holds 6,000 AI + 6,000 real images per generator (8,000 + 8,000 for SD v1.5).
  - Download speed seen here: about 300 images in 18 s.
- **IndicClaimBuster, Celeb-DF v2, Chameleon**: not available (access pending). SDFVD is not present in this environment.

## Phase 2: retrieval (proxy task on X-FACT test)

X-FACT has no gold evidence. This is the **snippet re-identification** proxy:

- Pool: the 17,786 de-duplicated snippets of the test split.
- Query: the claim.
- Gold: the snippets the search engine returned for that claim.

The proxy favours lexical overlap, so it is an easy task and an upper bound on real evidence retrieval. **Replace this table with IndicClaimBuster gold-evidence numbers** (`run_retrieval_eval.py --dataset icb`) when the data arrives. File: `results/metrics/retrieval_xfact_test.json`.

| Pool | System | Hit@1 | Hit@10 | Recall@10 | Recall@100 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|---|
| all snippets (3,824 q) | BM25 | 0.967 | 0.983 | 0.842 | 0.906 | 0.973 | 0.865 |
| | dense mE5-small | 0.942 | 0.972 | 0.753 | 0.862 | 0.953 | 0.786 |
| | hybrid (RRF) | 0.962 | 0.979 | 0.837 | **0.919** | 0.968 | 0.858 |
| fact-check snippets removed (3,817 q, 13,289 docs) | BM25 | 0.902 | 0.942 | 0.821 | 0.889 | 0.916 | 0.827 |
| | dense mE5-small | 0.823 | 0.906 | 0.731 | 0.846 | 0.854 | 0.735 |
| | hybrid (RRF) | 0.887 | 0.937 | 0.819 | **0.903** | 0.906 | 0.820 |

Hindi subset (170 queries, full pool): Recall@10 BM25 0.878, dense 0.838, hybrid **0.890**. MRR is 0.974 / 0.973 / 0.974.

Main observations:

- BM25 is the strongest single retriever at the top of the ranking.
- Hybrid RRF gives the best Recall@100, which matters for re-ranking and LLM context, and the best Hindi Recall@10.
- Removing fact-check snippets lowers MRR by 6–10 points. Much of the "easy" evidence is the fact-check article itself.
- Results were obtained after fixing a tokenizer bug: Python's `re` `\w` drops Devanagari vowel signs, which had split Hindi words into consonants.

## Phase 2: claim verification (CPU baseline, X-FACT fallback)

Char 2–4-gram TF-IDF + logistic regression (C tuned on dev). Input: claim + metadata (claimant | site | date), with or without evidence snippets. Fact-check-domain snippets are removed. 3-way labels, so these numbers are **not comparable to the 7-way macro-F1 in the X-FACT paper**. File: `results/metrics/text_tfidf_baseline_xfact.json`.

| Model | Test acc | Test macro-F1 | OOD acc | OOD macro-F1 | Zero-shot acc | Zero-shot macro-F1 |
|---|---|---|---|---|---|---|
| majority class (REFUTES) | 0.664 | 0.266 | 0.795 | 0.295 | 0.799 | 0.296 |
| TF-IDF, claim + metadata | 0.671 | 0.523 | 0.766 | 0.414 | 0.741 | 0.323 |
| TF-IDF, claim + metadata + evidence | 0.695 | **0.530** | 0.750 | **0.428** | 0.677 | **0.347** |

Per-class F1 on the test set (with evidence): SUPPORTS 0.582, REFUTES 0.784, NEI 0.225.

Per-language test macro-F1 for the Indic languages:

- Tamil: 0.419 (n = 221).
- Hindi: 0.333 at accuracy 1.000 (n = 170). This is trivial because every Hindi claim is REFUTES, as noted in Phase 1.

On OOD and zero-shot data, accuracy stays near the majority baseline. Generalisation to unseen sites and languages is the weak point, and the XLM-R verifier has to beat this baseline.

### XLM-R claim verifier (Kaggle T4, 2026-10-30)

Fine-tuned xlm-roberta-base: 2 epochs, max_length 256, same inputs and leakage control as the baseline. Training plus evaluation took 18.9 min. Files: `results/metrics/text_verifier_xfact.json` (full output of the Kaggle run) and confusion matrices `results/figures/cm_text_xfact_{test,ood,zeroshot}.png`.

| Model | Test acc | Test macro-F1 | OOD acc | OOD macro-F1 | Zero-shot acc | Zero-shot macro-F1 |
|---|---|---|---|---|---|---|
| majority class | 0.664 | 0.266 | 0.795 | 0.295 | 0.799 | 0.296 |
| TF-IDF, claim + metadata + evidence | **0.695** | **0.530** | 0.750 | 0.428 | 0.677 | 0.347 |
| **XLM-R base (ours)** | 0.650 | 0.503 | **0.769** | **0.442** | 0.658 | **0.384** |

- **In-domain**, the character TF-IDF baseline is still slightly better (macro-F1 0.530 vs 0.503). It can exploit site- and claimant-specific surface cues in the metadata.
- **On unseen fact-check sites (OOD) and unseen languages (zero-shot)**, XLM-R generalises better: macro-F1 +1.4 and +3.7 points over TF-IDF. Zero-shot includes Bengali, Gujarati, Marathi and Punjabi.
- **Per-language (test):** Tamil 0.423 (TF-IDF 0.419), Indonesian 0.462, Portuguese 0.451. Hindi 0.333 is a single-class artefact of X-FACT (all Hindi claims are REFUTES), as are Gujarati, Marathi, Punjabi and Sinhala at 0.333 in zero-shot.
- **Per-class F1 (test):** SUPPORTS 0.576, REFUTES 0.744, NEI 0.190. One-vs-rest macro AUC: test 0.805, OOD 0.666, zero-shot 0.723. NEI stays hard for both models because it is only about 3% of the data.
- **Caveats:** a short schedule (2 epochs, 256 tokens) chosen for the compute budget, and a single seed. The full setting (3 epochs, 384 tokens) and IndicClaimBuster are still to run.

### Demo model: no metadata + English held-out test (Kaggle T4, 2026-10-30)

The demo cannot see the fact-checker's site or the claimant, so it uses a second XLM-R model trained **without metadata**. 10% of the English (PolitiFact) claims (971) were held out as an English test set, because X-FACT's official test set has no English claims. Files: `results/metrics/text_verifier_xfact_demo.json`, figures `results/figures/cm_text_xfact_demo_*.png`.

| Test set | n | Accuracy | Macro-F1 | Notes |
|---|---|---|---|---|
| X-FACT test (13 languages) | 3,738 | 0.642 | 0.501 | almost identical to the metadata model (0.503) |
| OOD (new sites) | 2,127 | 0.751 | 0.430 | |
| Zero-shot (new languages) | 3,327 | 0.628 | 0.376 | |
| **English (PolitiFact held-out)** | 971 | **0.624** | **0.624** (2-class) | F1 SUPPORTS 0.627, REFUTES 0.621; majority accuracy 0.600 |

- Removing metadata costs almost nothing (test macro-F1 0.501 vs 0.503). The model's decisions come from the claim and evidence text, not from knowing which site published the fact-check.
- English test has only true/false classes, so the 3-class macro-F1 printed by the script (0.416) counts an empty NEI class. The 2-class value (0.624) is the correct one to report. Accuracy is only 2.4 points above always predicting "false". PolitiFact claims are hard for evidence-snippet verification, and this is stated as a limitation.

## Phase 3: AI-generated image detector (Kaggle T4, 2026-11-01, quick setting)

Frozen CLIP ViT-L/14 (OpenAI weights, open_clip) + trained head, UnivFD-style. Notebook cells: `notebooks/kaggle_image_cells.py`; file: `results/metrics/aigen_probe.json`.
Data: GenImage (CC BY-NC-SA 4.0). Train: 4,000 AI + 4,000 real from Stable Diffusion v1.4 *train*. Validation: 500 + 500 from the unused part of the same folder (used for early stopping and temperature scaling). Test: 1,000 + 1,000 per generator from the official GenImage *val* split.
JPEG de-biasing is on: every image, train and test, is re-encoded to JPEG q96 before CLIP, so the head cannot use "real = JPEG, AI = PNG".

| Test set (2,000 images each) | Linear probe acc / F1 / AUC | MLP-512 head acc / F1 / AUC |
|---|---|---|
| **SD v1.4 (in-generator)** | 0.923 / 0.927 / 0.980 | **0.958 / 0.958 / 0.992** |
| Midjourney (cross) | 0.810 / 0.799 / 0.900 | 0.824 / 0.803 / 0.924 |
| GLIDE (cross) | 0.750 / 0.714 / 0.843 | 0.750 / 0.693 / 0.883 |
| ADM (cross) | 0.586 / 0.409 / 0.664 | 0.569 / 0.312 / 0.689 |
| BigGAN (cross) | 0.509 / 0.207 / 0.586 | 0.543 / 0.263 / 0.725 |

Robustness on SD v1.4 (MLP-512 head): JPEG q75 0.924 acc / 0.990 AUC; WhatsApp-like (long side ≤1600 px + JPEG q75) 0.924 / 0.990, identical to JPEG q75 because GenImage images are already smaller than 1,600 px; resize to 50% 0.861 / 0.961.

- In-generator detection is strong (AUC 0.99) and survives JPEG and WhatsApp-style compression with ~3 points accuracy loss. Halving the resolution costs ~10 points.
- Cross-generator transfer works for other diffusion models with a similar look (Midjourney, GLIDE) but drops close to chance for ADM and the GAN (BigGAN). The F1 drop shows most of their fakes are called "real". This is the known generalisation gap of single-generator training and is reported as a limitation. Training on several generators is the next step.
- The MLP head (used in the demo, `models/aigen_head.pt`) is better than the linear probe on every test set by AUC.
- Domain gap (qualitative, one example, not an evaluation): a real 2022 news photo of a cricketer (cropped from a news-site screenshot) scored 0.99 P(AI). The "real" class in training is ImageNet only, so professional news photos are out of distribution. **In the demo the photo detector is therefore advisory** (`rule_thresholds: {ai_gen: 2.0}` in `configs/demo.yaml`): it is shown with a warning and does not decide the verdict. Adding real news photos to the training data is needed before it can be trusted on its own.
- Not run: ResNet-50 baseline, the full 24K-image setting, the other robustness perturbations (JPEG q90/q50, resize 0.25, blur), Chameleon.

## Phase 4: OOC / temporal context. LLM-free baseline on the 5Pils temporal test split

`python scripts/run_ooc_5pils.py --rule_only`. Rule: *"the image appears in evidence published before the claimed date"*. It uses only the dates of the leakage-filtered reverse-image-search evidence (no LLM, no image pixels). File: `results/metrics/ooc_5pils_test_rule_only.json`.

| | n | Coverage | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|---|
| OOC detection, all date pairs (undecidable → not OOC) | 443 (186 OOC / 257 true) | 54.6% | 0.702 | 0.755 | 0.430 | 0.548 | 0.755 |
| OOC detection, decidable pairs only | 242 | — | 0.822 | 0.755 | 0.825 | 0.788 | 0.823 |
| Original date = earliest evidence date, year exact | 395 images with known true date | 54.4% answered | 0.278 | | | | |

Interpretation:

- When dated evidence exists, the temporal rule alone catches 82% of the out-of-context dates.
- The 26 false positives (true context flagged as OOC) come from noisy page dates.
- Coverage is the bottleneck. This is exactly where the LLM, which reads dates and places from the evidence text, and the location check are meant to help.

**Full RAG module vs no-RAG VLM baseline: not run** (needs Ollama + 5Pils images). Run `04_ooc_5pils.ipynb`.

## Phases 3 (rest), 5, 6: not run yet

| Table | Command | Notes |
|---|---|---|
| AI-image: ResNet-50 baseline, full 24K setting, remaining robustness, Chameleon | `train_aigen.py resnet` (+ full config) | quick CLIP-probe results are above |
| Deepfake frame- and video-level AUC | `train_video.py` | SDFVD fallback until Celeb-DF v2 arrives; SDFVD has only 106 videos, so expect large variance |
| Fusion: rules vs learned, ablations, calibration | `run_fusion_eval.py` | needs predictions from phases 2–5 |

## Results that must be re-run when access arrives

- All text verification and retrieval numbers → IndicClaimBuster (adds Hinglish and Bengali).
- Video numbers → Celeb-DF v2.
- AI-image hard test → Chameleon (optional).

## Sanity check: `verify()` on the demo cases (degraded mode, not an evaluation)

Setting: CPU, no Ollama. Context extraction uses rules, the original date comes from the earliest date found in the evidence text, and fusion is rule-based. The KB contains only the 4 entries in `data/demo_kb.jsonl`, indexed with BM25 + mE5-small. The image is a blank placeholder. File: `results/metrics/demo_cases_degraded_mode.json`.

| Case | Expected | Got | Claimed date → original date |
|---|---|---|---|
| BOOM Pahalgam "first image" | Misleading | Misleading | 22 Apr 2025 → 2021-10 |
| Factly Delhi-earthquake videos | Misleading | Misleading | 17 Feb 2025 → 2018-11-30 |
| WebQoof AI 315 photo | Misleading | Misleading | post date 2025-07-23 (implied) → 2022-09 |
| Hindi earthquake post (Devanagari) | Misleading | Misleading | 2025 → 2018-11-30 |
| Unrelated control claim | Insufficient Evidence | Insufficient Evidence | — |
| Built-in 2020→2025 Hinglish example | Misleading | **Insufficient Evidence** | March 2025 → none |

The last row is a real limitation of the fallback path. Romanised Hinglish ("Aaj 2025 mein is bhai ne flood mein … madad ki") reaches only cosine 0.81 with the matching English evidence under mE5-small, below the 0.85 relevance gate. The full pipeline handles this through the LLM extractor, which writes the claim in English, and the VLM caption. The Phase 4 run must confirm that it works. Bugs found and fixed while building this check:

- Unrelated KB entries were being returned because there was no relevance gate.
- A shared year alone counted as a lexical match.
- The benchmark leakage filter was dropping fact-check evidence at inference time.
- Fact-check "misleading" ratings were mapped to Contradicted instead of Misleading.

Each fix has a regression test in `tests/`.
