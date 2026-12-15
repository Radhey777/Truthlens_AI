# Data card: X-FACT (including English / PolitiFact)

- **source**: https://github.com/utahnlp/x-fact
- **license**: MIT (code + data release); claims/snippets originate from fact-check sites
- **citation**: Gupta & Srikumar, ACL-IJCNLP 2021
- **columns**: language, site, evidence_1, evidence_2, evidence_3, evidence_4, evidence_5, link_1, link_2, link_3, link_4, link_5, claimDate, reviewDate, claimant, claim, label

## Split: train

- rows: 31373
- languages: 14
| language_counts | count |
|---|---|
| en | 12294 |
| pt | 5601 |
| id | 2231 |
| ar | 1567 |
| ka | 1529 |
| pl | 1325 |
| ta | 1097 |
| es | 1049 |
| it | 943 |
| tr | 858 |
| hi | 845 |
| de | 712 |
| ro | 698 |
| sr | 624 |

| label_raw | count |
|---|---|
| false | 11119 |
| true | 5868 |
| partly true/misleading | 4359 |
| mostly true | 3654 |
| mostly false | 2900 |
| half true | 2387 |
| other | 546 |
| complicated/hard to categorise | 540 |

- label_3way(misleading->REFUTES, other dropped): {'REFUTES': 18378, 'SUPPORTS': 9522, 'NOT_ENOUGH_INFO': 540}
- rows_after_mapping: 28440
- hi_rows: 845
- bn_rows: 0
- mean_snippets_per_claim: 4.95
- share_snippets_from_factcheck_domains: 0.148

## Split: dev

- rows: 2535
- languages: 13
| language_counts | count |
|---|---|
| pt | 747 |
| id | 297 |
| ar | 209 |
| ka | 203 |
| pl | 176 |
| ta | 145 |
| es | 139 |
| it | 125 |
| hi | 112 |
| tr | 111 |
| de | 95 |
| ro | 93 |
| sr | 83 |

| label_raw | count |
|---|---|
| false | 977 |
| partly true/misleading | 553 |
| true | 551 |
| mostly true | 194 |
| mostly false | 114 |
| complicated/hard to categorise | 80 |
| other | 66 |

- label_3way(misleading->REFUTES, other dropped): {'REFUTES': 1644, 'SUPPORTS': 745, 'NOT_ENOUGH_INFO': 80}
- rows_after_mapping: 2469
- hi_rows: 112
- bn_rows: 0
- mean_snippets_per_claim: 4.93
- share_snippets_from_factcheck_domains: 0.242

## Split: test

- rows: 3826
- languages: 13
| language_counts | count |
|---|---|
| pt | 1121 |
| id | 448 |
| ar | 314 |
| ka | 307 |
| pl | 267 |
| ta | 221 |
| es | 211 |
| it | 190 |
| hi | 170 |
| tr | 169 |
| de | 142 |
| ro | 140 |
| sr | 126 |

| label_raw | count |
|---|---|
| false | 1464 |
| partly true/misleading | 858 |
| true | 851 |
| mostly true | 300 |
| mostly false | 159 |
| complicated/hard to categorise | 106 |
| other | 88 |

- label_3way(misleading->REFUTES, other dropped): {'REFUTES': 2481, 'SUPPORTS': 1151, 'NOT_ENOUGH_INFO': 106}
- rows_after_mapping: 3738
- hi_rows: 170
- bn_rows: 0
- mean_snippets_per_claim: 4.93
- share_snippets_from_factcheck_domains: 0.244

## Split: ood

- rows: 2138
- languages: 5
| language_counts | count |
|---|---|
| id | 572 |
| tr | 549 |
| pt | 430 |
| hi | 347 |
| it | 240 |

| label_raw | count |
|---|---|
| false | 988 |
| partly true/misleading | 703 |
| true | 297 |
| complicated/hard to categorise | 139 |
| other | 11 |

- label_3way(misleading->REFUTES, other dropped): {'REFUTES': 1691, 'SUPPORTS': 297, 'NOT_ENOUGH_INFO': 139}
- rows_after_mapping: 2127
- hi_rows: 347
- bn_rows: 0
- mean_snippets_per_claim: 4.84
- share_snippets_from_factcheck_domains: 0.245

## Split: zeroshot

- rows: 3381
- languages: 12
| language_counts | count |
|---|---|
| sq | 666 |
| bn | 568 |
| ru | 442 |
| no | 406 |
| fa | 281 |
| az | 253 |
| fr | 198 |
| nl | 166 |
| gu | 129 |
| pa | 105 |
| mr | 87 |
| si | 80 |

| label_raw | count |
|---|---|
| false | 1471 |
| partly true/misleading | 772 |
| mostly false | 415 |
| true | 332 |
| complicated/hard to categorise | 264 |
| mostly true | 73 |
| other | 54 |

- label_3way(misleading->REFUTES, other dropped): {'REFUTES': 2658, 'SUPPORTS': 405, 'NOT_ENOUGH_INFO': 264}
- rows_after_mapping: 3327
- hi_rows: 0
- bn_rows: 568
- mean_snippets_per_claim: 4.87
- share_snippets_from_factcheck_domains: 0.193

## Cleaning

- TSV read with QUOTE_NONE, all fields as strings; 'none' treated as missing
- 7-way labels mapped to SUPPORTS/REFUTES/NOT_ENOUGH_INFO (see docs/label_mapping.md); label 'other' dropped
- Text normalisation (NFC, URL/emoji removal) applied at model input time, not to stored data
- Leakage control: snippets whose link is a known fact-check domain can be dropped (drop_factcheck_snippets)

## Notes

- No Hinglish (code-mixed) data; Bengali appears only in the zero-shot split
- Hindi (aajtak.in) has NO 'true'/'mostly true' claims in any split (train 845 = mostly false 397, false 325, partly true 123), so under the 3-way mapping every Hindi claim is REFUTES: Hindi per-language scores on X-FACT are not informative. Tamil (youturn.in) is the only Indic language with SUPPORTS examples.
- Evidence = top-5 Google snippets for the claim text, not gold evidence
