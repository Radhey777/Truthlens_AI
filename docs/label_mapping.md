# Label mappings (cite in the paper's Dataset / Evaluation sections)

## X-FACT 7-way → verifier 3-way
| X-FACT label | Verifier label |
|---|---|
| true, mostly true | SUPPORTS |
| false, mostly false | REFUTES |
| partly true/misleading | REFUTES (config `misleading_to`; alternatives NOT_ENOUGH_INFO or drop) |
| complicated/hard to categorise | NOT_ENOUGH_INFO |
| other (satire, clarification, …) | dropped |

Our 3-way numbers are therefore **not comparable** to the 7-way macro-F1 in the X-FACT paper.
NOT_ENOUGH_INFO is rare (≈3% of test), so per-class F1 for it is unstable.

## 5Pils → OOC detection pairs
For each `out-of-context` image where the date or the location is known for **both** the claim and the truth:
- image + claimed context → OOC = 1 (verdict **Misleading**)
- image + true (annotated) context → OOC = 0 (verdict **Supported**)

Test split: 297 positive and 297 negative pairs (computed by `scripts/data_cards.py`).

## Combined 4-verdict evaluation set (fusion)
| Source | Verdict |
|---|---|
| 5Pils OOC image + claimed context | Misleading |
| 5Pils OOC image + true context | Supported |
| GenImage AI-generated test image | Contradicted |
| GenImage real test image | Supported |
| Deepfake test video | Contradicted |
| Real test video | Supported |
| Verifier test claim, SUPPORTS + evidence | Supported |
| Verifier test claim, REFUTES + evidence | Contradicted |
| Verifier test claim, NOT_ENOUGH_INFO | Insufficient Evidence |
| Verifier test claim with retrieval returning nothing | Insufficient Evidence |

Caveat: in this composite, which modality is present correlates with the verdict. We report a fusion variant without the `has_*` indicator features, plus per-source accuracy, so this effect is visible.
