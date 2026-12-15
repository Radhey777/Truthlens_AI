# Data card: 5Pils

- **source**: https://github.com/UKPLab/5pils
- **license**: Annotations CC-BY-SA-4.0; code Apache-2.0; images remain (c) original owners — not redistributed
- **citation**: Tonglet, Moens & Gurevych, EMNLP 2024
- **columns**: URL, image_path, org, publication_date, claim, provenance, source, date, date_numeric_label, location, motivation, type_of_image, verification_strategy, verification_tool, claimed_location, claimed_date, image_URL, uid, split, abs_image_path

## Split: train

- images: 1008
- fact_check_date_range: ['2019-01-19', '2022-05-31']
| type_of_image | count |
|---|---|
| out-of-context | 762 |
| manipulated | 204 |
| fake | 38 |
| true | 4 |

- org: {'pesacheck': 403, 'factly': 600, '211org': 5}
- known_true_date: 772
- known_true_location: 729
- known_claimed_date: 332
- known_claimed_location: 647
- ooc_pairs: {1: 568, 0: 568}
- images_downloaded: 0

## Split: val

- images: 167
- fact_check_date_range: ['2022-05-31', '2022-09-20']
- type_of_image: {'out-of-context': 128, 'manipulated': 33, 'fake': 6}
- org: {'pesacheck': 108, 'factly': 59}
- known_true_date: 140
- known_true_location: 106
- known_claimed_date: 86
- known_claimed_location: 109
- ooc_pairs: {1: 101, 0: 101}
- images_downloaded: 0

## Split: test

- images: 501
- fact_check_date_range: ['2022-09-21', '2023-12-28']
| type_of_image | count |
|---|---|
| manipulated | 96 |
| out-of-context | 373 |
| fake | 29 |
| true | 3 |

- org: {'factly': 187, 'pesacheck': 268, '211org': 46}
- known_true_date: 396
- known_true_location: 344
- known_claimed_date: 218
- known_claimed_location: 363
- ooc_pairs: {1: 297, 0: 297}
- images_downloaded: 0

- **ris_evidence**: {'evidence_urls': 6841, 'unique_urls': 6841, 'images_with_evidence': 1093, 'mean_urls_per_image': 6.26}

## Cleaning

- 'not enough information' answers treated as missing
- Temporal split kept as released (train < val < test by fact-check publication date)
- OOC detection pairs: claimed context (label 1) vs true context (label 0) for out-of-context images with a comparable date or location
- Evidence filter at inference: fact-check domains removed; evidence dated after the fact-check article removed
