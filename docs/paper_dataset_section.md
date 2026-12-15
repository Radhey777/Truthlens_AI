# Draft: updated "Dataset and Preprocessing" section

*Replace the current first paragraph of DATASET AND PREPROCESSING. Every count below was computed by `scripts/data_cards.py` from the released files. Items marked [PENDING] depend on data access that has not been granted yet.*

---

TruthLens AI is trained and evaluated on public benchmarks, one per module, because no single dataset covers every verdict the system produces.

**Claim verification.** The primary text dataset is IndicClaimBuster [4], which contains claims and evidence in English, Hindi, Bengali and Hindi-English code-mixed text. [PENDING: the release archive is password-protected and the password has been requested from the authors.] Until it is available we use X-FACT [3], a multilingual fact-checking benchmark whose released files cover 33 fact-checking websites. We use its release that includes English PolitiFact claims: 31,373 training, 2,535 development and 3,826 in-domain test claims in 13 languages, plus out-of-domain (2,138) and zero-shot (3,381) test sets. Hindi claims (from aajtak.in) number 845 in training, 170 in the in-domain test set and 347 in the out-of-domain test set. Bengali appears only in the zero-shot set (568 claims), and X-FACT has no code-mixed text. Each claim comes with up to five evidence snippets returned by a web search engine (4.9 on average). We map the seven X-FACT labels to SUPPORTS (true, mostly true), REFUTES (false, mostly false, partly true/misleading) and NOT ENOUGH INFO (complicated/hard to categorise), and we drop the label "other". This leaves 28,440 training and 3,738 test claims. Between 15% and 24% of the snippets link to fact-checking websites, depending on the split, and can reveal the verdict, so these snippets are removed when training the verifier.

**Out-of-context images.** To recover the original context of an image we use 5Pils [6], which contains 1,676 images fact-checked by Factly (India), PesaCheck (East Africa) and 211Check (South Sudan). Each image is annotated with its true provenance, source, date, location and motivation, and with the date and location given in the false claim. The dataset is split by time: training covers January 2019 to May 2022 (1,008 images), validation May to September 2022 (167) and test September 2022 to December 2023 (501). This lets us test on fact-checks published after the training period. In the test set, 373 images are out-of-context, 96 manipulated, 29 fake and 3 true. For out-of-context detection we pair each out-of-context image with the context its claim gives (label 1) and with its annotated true context (label 0), keeping only images where the date or location is known on both sides. This gives 297 positive and 297 negative test pairs. The evidence for each image is the set of web pages returned by reverse image search that the authors released (6,841 URLs, 6.3 per image on average). Before reasoning, we remove fact-checking domains, the fact-check article itself and any page dated after the fact-check.

**AI-generated images.** We train on the Stable Diffusion v1.4 subset of GenImage [7] (CC BY-NC-SA 4.0). We sample a balanced subset of 12,000 real and 12,000 generated training images and evaluate on 3,000 + 3,000 images from the held-out validation split. Cross-generator tests use the Midjourney and ADM subsets. [Chameleon [8], PENDING access request.] In GenImage the real images are JPEG files and the generated images are PNG files, so a classifier can learn the file format instead of the generation artefacts [9]. We therefore re-encode every image to JPEG (quality 96) before training and testing.

**Deepfake video.** We use Celeb-DF v2 [1] [PENDING request form]. Until it is available, results come from SDFVD (53 real and 53 deepfake videos, the set used in our prototype), which is too small to support strong claims. Splits are made by video and by source identity, never by frame.

**Live evidence.** At inference time, claims are also checked against the Google Fact Check Tools API (ClaimReview records from IFCN-signatory fact-checkers, including Indian ones).

*Preprocessing (keep the existing paragraphs; add):* Text is normalised with Unicode NFC, mojibake repair, and removal of URLs, mentions and emoji. Language is identified as English, Hindi, Hinglish (mixed script, or romanised Hindi detected through a function-word lexicon) or other. Tokenisation for lexical retrieval keeps Devanagari combining marks. Images are re-encoded as described above. For video, 16 frames per video are sampled uniformly for training and 32 for testing. Faces are detected with MTCNN, cropped with a 30% margin and resized to 224×224. Training augmentation uses horizontal flip, ±10° rotation and brightness/contrast jitter.

New references to add:
[6] J. Tonglet, M.-F. Moens and I. Gurevych, "'Image, tell me your story!' Predicting the original meta-context of visual misinformation," in Proc. EMNLP, 2024.
[7] M. Zhu et al., "GenImage: A million-scale benchmark for detecting AI-generated image," in Proc. NeurIPS, 2023.
[8] S. Yan et al., "A sanity check for AI-generated image detection," arXiv:2406.19435, 2024 (Chameleon / AIDE).
[9] P. Grommelt et al., "Fake or JPEG? Revealing common biases in generated image detection datasets," arXiv:2403.17608, 2024.
[10] U. Ojha, Y. Li and Y. J. Lee, "Towards universal fake image detectors that generalize across generative models," in Proc. CVPR, 2023.
[11] L. Wang et al., "Multilingual E5 text embeddings: A technical report," arXiv:2402.05672, 2024.
[12] A. Conneau et al., "Unsupervised cross-lingual representation learning at scale," in Proc. ACL, 2020.
[13] C. Guo et al., "On calibration of modern neural networks," in Proc. ICML, 2017.

---

## Draft: Limitations

- **Video scope.** The video module detects face-manipulation deepfakes only, so fully AI-generated videos (text-to-video) and audio deepfakes are out of scope. Its frame model has not been tested on content without faces.
- **Evidence dependence.** OOC detection is only as good as the evidence. When an image has no earlier copy online, or the reverse-image-search evidence is missing or the pages no longer load, the module cannot detect a date or location mismatch, and the system should answer Insufficient Evidence. No free reverse image search API exists, so our live demo relies on caption-based text retrieval, which is weaker than the reverse image search evidence provided with 5Pils.
- **Dates from web pages are noisy.** Publication dates extracted from evidence pages can be last-modified dates, so the earliest-evidence rule can produce false alarms.
- **Domain gaps.** GenImage covers older generators (SD v1.4, Midjourney v5, ADM) at fixed resolutions; detectors trained on it are known to degrade on newer generators and on images that are re-compressed by social platforms. We report robustness to JPEG, resizing and blur, but these perturbations only approximate real platform pipelines.
- **Text data.** Until IndicClaimBuster is available, Hinglish has no labelled evaluation data in our experiments. X-FACT evidence consists of search snippets rather than gold evidence, so "supported" means "consistent with snippets".
- **Composite evaluation.** No dataset has all four verdicts. The combined evaluation set is built from several sources, and which modality is present partly gives away the verdict. We report results both with and without the modality-indicator features.
- **LLM components.** Claim/context extraction and explanations come from a 7B 4-bit model. Explanations are constrained to cite the retrieved evidence, but they can still paraphrase it inaccurately, so they should be read together with the evidence cards.
- **Licences.** GenImage, Celeb-DF and Chameleon are for non-commercial research only. 5Pils images are not redistributed.
