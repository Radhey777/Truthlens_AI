"""IndicClaimBuster loader (Pal, Jana & Das, IJCNLP-AACL 2025).

The release zip is password-protected; the password must come from the authors. This
module never tries to open the archive without it. Set ICB_ZIP_PASSWORD (env / Colab
Secret) and run `python scripts/download_data.py icb` once the password is available.

Expected files after extraction: train.xlsx, full_evidence_pool.xlsx,
"Test Data with Gold Evidence"/test_{en,hi,bn,cm}.xlsx. Column names are not documented
publicly, so they are resolved flexibly below and the resolved mapping is logged and saved
in the data card. VERIFY the mapping once the files are available.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..utils import LOG, path

COLUMN_CANDIDATES = {
    "claim": ["claim", "claims", "claim_text", "text"],
    "label": ["label", "labels", "verdict", "class", "gold_label"],
    "evidence": ["evidence", "gold_evidence", "evidences", "evidence_text"],
    "evidence_id": ["evidence_id", "evidence_ids", "gold_evidence_id", "eid"],
    "language": ["language", "lang"],
    "id": ["id", "claim_id", "cid"],
}
LABEL_NORMALISE = {
    "supports": "SUPPORTS", "support": "SUPPORTS", "supported": "SUPPORTS", "true": "SUPPORTS", "real": "SUPPORTS",
    "refutes": "REFUTES", "refute": "REFUTES", "refuted": "REFUTES", "false": "REFUTES", "fake": "REFUTES",
    "not enough info": "NOT_ENOUGH_INFO", "nei": "NOT_ENOUGH_INFO", "not_enough_info": "NOT_ENOUGH_INFO",
    "not enough information": "NOT_ENOUGH_INFO", "unverified": "NOT_ENOUGH_INFO",
}
TEST_LANGS = {"en": "en", "hi": "hi", "bn": "bn", "cm": "hinglish"}


def icb_dir() -> Path:
    return path("raw", "indicclaimbuster")


def is_available() -> bool:
    return (icb_dir() / "train.xlsx").exists()


def resolve_columns(df: pd.DataFrame) -> dict:
    cols = {c.lower().strip(): c for c in df.columns}
    out = {}
    for key, cands in COLUMN_CANDIDATES.items():
        for c in cands:
            if c in cols:
                out[key] = cols[c]
                break
    return out


def _norm_label(v) -> str | None:
    s = str(v).strip().lower()
    return LABEL_NORMALISE.get(s, s.upper() if s else None)


def load_file(p: Path, language: str | None = None) -> pd.DataFrame:
    df = pd.read_excel(p)
    m = resolve_columns(df)
    LOG.info("IndicClaimBuster %s columns=%s resolved=%s", p.name, list(df.columns), m)
    if "claim" not in m:
        raise ValueError(f"Cannot find claim column in {p}: {list(df.columns)}")
    out = pd.DataFrame({"claim": df[m["claim"]].astype(str)})
    out["label"] = df[m["label"]].map(_norm_label) if "label" in m else None
    out["evidence"] = df[m["evidence"]].astype(str) if "evidence" in m else ""
    out["evidence_id"] = df[m["evidence_id"]].astype(str) if "evidence_id" in m else ""
    out["language"] = language or (df[m["language"]].astype(str) if "language" in m else "unk")
    out["uid"] = df[m["id"]].astype(str) if "id" in m else [f"icb-{p.stem}-{i}" for i in range(len(df))]
    return out


def load_train() -> pd.DataFrame:
    return load_file(icb_dir() / "train.xlsx")


def load_test(lang: str) -> pd.DataFrame:
    return load_file(icb_dir() / "Test Data with Gold Evidence" / f"test_{lang}.xlsx", language=TEST_LANGS[lang])


def load_evidence_pool() -> pd.DataFrame:
    df = pd.read_excel(icb_dir() / "full_evidence_pool.xlsx")
    LOG.info("evidence pool columns=%s", list(df.columns))
    cols = {c.lower().strip(): c for c in df.columns}
    text_col = next((cols[c] for c in ["evidence", "text", "evidence_text", "passage"] if c in cols), df.columns[-1])
    id_col = next((cols[c] for c in ["evidence_id", "id", "eid"] if c in cols), None)
    return pd.DataFrame(
        {
            "doc_id": df[id_col].astype(str) if id_col else [f"icb-ev-{i}" for i in range(len(df))],
            "text": df[text_col].astype(str),
        }
    )
