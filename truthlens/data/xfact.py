"""X-FACT loader (Gupta & Srikumar, ACL 2021). MIT-licensed code; data from fact-check sites.

Label mapping to the 3-way verifier scheme (documented in docs/label_mapping.md):
  true, mostly true                  -> SUPPORTS
  false, mostly false                -> REFUTES
  partly true/misleading             -> REFUTES   (configurable: "misleading_to": REFUTES|NEI|drop)
  complicated/hard to categorise     -> NOT_ENOUGH_INFO
  other                              -> dropped (satire, clarification, etc.)

Caveat: X-FACT "evidence" is the top-5 Google snippets retrieved with the claim text, not
gold evidence. Snippets often come from the fact-check article itself (label leakage), so
we report results with and without snippets from fact-check domains.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from ..utils import path

LABELS3 = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
BASE_MAP = {
    "true": "SUPPORTS",
    "mostly true": "SUPPORTS",
    "false": "REFUTES",
    "mostly false": "REFUTES",
    "complicated/hard to categorise": "NOT_ENOUGH_INFO",
}
SPLITS = {"train": "train.all.tsv", "dev": "dev.all.tsv", "test": "test.all.tsv", "ood": "ood.tsv", "zeroshot": "zeroshot.tsv"}

# Fact-check sites in X-FACT + common IFCN signatories; used to flag leakage-prone snippets.
FACTCHECK_DOMAINS = {
    "politifact.com", "aajtak.in", "newschecker.in", "factly.in", "boomlive.in", "altnews.in",
    "factcrescendo.com", "youturn.in", "vishvasnews.com", "dogrulukpayi.com", "teyit.org",
    "aosfatos.org", "piaui.folha.uol.com.br", "apublica.org", "chequeado.com", "factcheck.ge",
    "factual.ro", "pagellapolitica.it", "faktisk.no", "nieuwscheckers.nl", "poligrafo.sapo.pt",
    "misbar.com", "cekfakta.com", "tempo.co", "kallxo.com", "faktoje.al", "factnameh.com",
    "faktyoxla.info", "factcheck.kz", "africacheck.org", "snopes.com", "factcheck.org",
    "fullfact.org", "afp.com", "reuters.com/fact-check", "observador.pt", "lupa.uol.com.br",
    "estadao.com.br", "uol.com.br/confere", "demagog.org.pl", "maldita.es", "newtral.es",
    "colombiacheck.com", "ecuadorchequea.com", "efectococuyo.com", "verificado.com.mx",
    "istinomer.rs", "raskrikavanje.rs", "stopfake.org", "vistinomer.mk", "lasillavacia.com",
    "boatos.org", "e-farsas.com", "g1.globo.com/fato-ou-fake", "factcheckni.org", "thequint.com/news/webqoof",
    "indiatoday.in/fact-check", "pesacheck.org", "211check.org", "kompas.com/cekfakta", "turnbackhoax.id",
}


def is_factcheck_url(url: str) -> bool:
    u = (url or "").lower()
    return any(d in u for d in FACTCHECK_DOMAINS)


def xfact_dir(including_en: bool = True) -> Path:
    sub = "x-fact-including-en" if including_en else "x-fact"
    return path("raw", "x-fact", "data", sub)


def load_split(split: str, including_en: bool = True, root: str | Path | None = None) -> pd.DataFrame:
    d = Path(root) if root else xfact_dir(including_en)
    df = pd.read_csv(d / SPLITS[split], sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    df["split"] = split
    df["uid"] = [f"xfact-{split}-{i}" for i in range(len(df))]
    return df


def map_labels(df: pd.DataFrame, misleading_to: str = "REFUTES") -> pd.DataFrame:
    m = dict(BASE_MAP)
    if misleading_to != "drop":
        m["partly true/misleading"] = misleading_to
    out = df.copy()
    out["label3"] = out["label"].str.strip().str.lower().map(m)
    return out[out["label3"].notna()].reset_index(drop=True)


def evidence_list(row, drop_factcheck: bool = False) -> list[dict]:
    ev = []
    for i in range(1, 6):
        t = str(row.get(f"evidence_{i}", "") or "").strip()
        u = str(row.get(f"link_{i}", "") or "").strip()
        if not t or t.lower() == "none":
            continue
        if drop_factcheck and is_factcheck_url(u):
            continue
        ev.append({"text": t, "url": u, "rank": i})
    return ev


def to_records(df: pd.DataFrame, drop_factcheck: bool = False) -> list[dict]:
    recs = []
    for _, r in df.iterrows():
        recs.append(
            {
                "uid": r["uid"],
                "claim": r["claim"],
                "language": r["language"],
                "site": r["site"],
                "claimant": r.get("claimant", ""),
                "claim_date": r.get("claimDate", ""),
                "review_date": r.get("reviewDate", ""),
                "label_raw": r["label"],
                "label": r.get("label3"),
                "evidence": evidence_list(r, drop_factcheck=drop_factcheck),
            }
        )
    return recs
