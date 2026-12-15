"""Hybrid evidence retrieval: BM25 + dense multilingual embeddings (FAISS), RRF fusion, re-ranking.

Backbones (feature extractors only, no task-specific fine-tuned detectors):
  dense default : intfloat/multilingual-e5-small  (MIT; general retrieval embedder, HF hub)
  dense large   : intfloat/multilingual-e5-base
  re-ranker     : the dense model itself on full text (cheap), or optionally
                  BAAI/bge-reranker-v2-m3 (Apache-2.0, general multilingual re-ranker).
"""
from __future__ import annotations

import pickle
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils import LOG, get_device

try:  # Python's `re` \w does NOT match combining marks (Devanagari matras, nukta, virama), which
    # splits Hindi words into single consonants. The `regex` module supports \p{M}.
    import regex as _re

    _TOK = _re.compile(r"[\p{L}\p{M}\p{N}]+")
except ImportError:  # fallback: explicit Indic + combining-mark ranges
    import re as _re

    _TOK = _re.compile(r"(?:[^\W_]|[\u0300-\u036f\u0900-\u0dff\u1ab0-\u1aff\u20d0-\u20ff])+")


def tokenize(text: str) -> list[str]:
    """Language-agnostic tokenizer: NFKC, casefold, unicode word chars (works for Devanagari)."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return _TOK.findall(text)


_STOP = {"the", "and", "for", "from", "with", "that", "this", "was", "were", "are", "has", "have", "had", "been", "not",
         "but", "its", "his", "her", "their", "they", "you", "who", "what", "when", "where", "which", "into", "over",
         "after", "before", "about", "photo", "image", "video", "viral", "shows", "shared", "claim", "news", "today",
         "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "यह", "यह", "था", "थी", "पर", "फोटो", "वीडियो"}


def content_tokens(text: str) -> set[str]:
    from ..text.langid import HINGLISH_LEXICON

    return {t for t in tokenize(text) if len(t) > 2 and not t.isdigit() and t not in _STOP and t not in HINGLISH_LEXICON}


@dataclass
class Doc:
    doc_id: str
    text: str
    meta: dict


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.bm25 = None

    def fit(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(t) or ["<empty>"] for t in texts], k1=self.k1, b=self.b)
        return self

    def search(self, query: str, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        scores = self.bm25.get_scores(tokenize(query))
        k = min(k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx]


class DenseIndex:
    """multilingual-E5 style encoder ("query: " / "passage: " prefixes) + FAISS inner product."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", batch_size: int = 64, max_length: int = 256):
        self.model_name, self.batch_size, self.max_length = model_name, batch_size, max_length
        self._model = None
        self.index = None
        self.emb = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=get_device())
            from ..utils import keep_in_ram

            keep_in_ram(self._model)
            self._model.max_seq_length = self.max_length
        return self._model

    def _prefix(self, kind: str) -> str:
        return f"{kind}: " if "e5" in self.model_name.lower() else ""

    def encode(self, texts: list[str], kind: str = "passage", show_progress: bool = False) -> np.ndarray:
        texts = [self._prefix(kind) + (t or "") for t in texts]
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=show_progress
        ).astype("float32")

    def fit(self, texts: list[str], emb: np.ndarray | None = None, show_progress: bool = True):
        import faiss

        self.emb = emb if emb is not None else self.encode(texts, "passage", show_progress)
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        return self

    def search(self, query: str | np.ndarray, k: int = 100):
        q = self.encode([query], "query") if isinstance(query, str) else query.reshape(1, -1)
        s, i = self.index.search(q, min(k, self.index.ntotal))
        return i[0], s[0]

    def search_batch(self, queries: list[str], k: int = 100):
        q = self.encode(queries, "query", show_progress=len(queries) > 500)
        s, i = self.index.search(q, min(k, self.index.ntotal))
        return i, s


def rrf(rank_lists: list[np.ndarray], k: int = 60, weights: list[float] | None = None) -> dict[int, float]:
    """Reciprocal Rank Fusion (Cormack et al., 2009)."""
    weights = weights or [1.0] * len(rank_lists)
    fused: dict[int, float] = {}
    for w, ranks in zip(weights, rank_lists):
        for r, doc in enumerate(ranks):
            fused[int(doc)] = fused.get(int(doc), 0.0) + w / (k + r + 1)
    return fused


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 384):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length, device=get_device())

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, t) for t in texts], batch_size=32))


class HybridRetriever:
    """BM25 + dense with RRF, optional re-ranking of the top-N candidates."""

    def __init__(self, dense_model: str = "intfloat/multilingual-e5-small", use_dense: bool = True,
                 use_bm25: bool = True, reranker: str | None = None, rrf_k: int = 60, candidates: int = 100):
        self.docs: list[Doc] = []
        self.bm25 = BM25Index() if use_bm25 else None
        self.dense = DenseIndex(dense_model) if use_dense else None
        self.reranker_name = reranker
        self._reranker = None
        self.rrf_k, self.candidates = rrf_k, candidates

    def build(self, docs: list[Doc], dense_emb: np.ndarray | None = None):
        self.docs = docs
        texts = [d.text for d in docs]
        LOG.info("Building index over %d docs (bm25=%s dense=%s)", len(docs), bool(self.bm25), bool(self.dense))
        if self.bm25:
            self.bm25.fit(texts)
        if self.dense:
            self.dense.fit(texts, emb=dense_emb)
        return self

    @property
    def reranker(self):
        if self._reranker is None and self.reranker_name:
            self._reranker = CrossEncoderReranker(self.reranker_name)
        return self._reranker

    def search(self, query: str, k: int = 10, mode: str = "hybrid", min_bm25_frac: float = 0.3,
               min_dense: float = 0.85, filter_irrelevant: bool = True) -> list[tuple[Doc, float]]:
        """RRF over BM25 + dense. With filter_irrelevant, a candidate is kept only if it is lexically
        relevant (BM25 > 0 and >= min_bm25_frac x best BM25) or semantically relevant (E5 cosine >=
        min_dense), so an unrelated document is never returned just because the pool is small."""
        lists, keep = [], set()
        if mode in ("bm25", "hybrid") and self.bm25:
            idx, sc = self.bm25.search(query, self.candidates)
            lists.append(idx)
            top = float(sc[0]) if len(sc) else 0.0
            # content-token overlap guard: numbers alone (e.g. a shared year) do not make a document relevant
            q = content_tokens(query)
            need = 1 if len(q) <= 3 else 2
            keep |= {int(i) for i, s_ in zip(idx, sc) if s_ > 0 and s_ >= min_bm25_frac * top
                     and len(q & set(tokenize(self.docs[int(i)].text))) >= need}
        if mode in ("dense", "hybrid") and self.dense:
            idx, sc = self.dense.search(query, self.candidates)
            lists.append(idx)
            keep |= {int(i) for i, s_ in zip(idx, sc) if s_ >= min_dense}
        if not lists:
            return []
        fused = rrf(lists, self.rrf_k)
        order = sorted(fused, key=fused.get, reverse=True)
        if filter_irrelevant:
            order = [i for i in order if i in keep]
        if self.reranker is not None and mode == "hybrid" and order:
            cand = order[: min(len(order), 50)]
            s = self.reranker.score(query, [self.docs[i].text for i in cand])
            pairs = sorted(zip(cand, s), key=lambda x: -x[1])
            return [(self.docs[i], float(sc)) for i, sc in pairs[:k]]
        return [(self.docs[i], float(fused[i])) for i in order[:k]]

    def save(self, p: str | Path):
        p = Path(p)
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "docs.pkl", "wb") as f:
            pickle.dump(self.docs, f)
        if self.dense is not None and self.dense.emb is not None:
            np.save(p / "dense.npy", self.dense.emb)

    @classmethod
    def load(cls, p: str | Path, **kw) -> "HybridRetriever":
        p = Path(p)
        if not (p / "dense.npy").exists():  # index was built BM25-only
            kw["use_dense"] = False
        kw = {k: v for k, v in kw.items() if v is not None}
        r = cls(**kw)
        with open(p / "docs.pkl", "rb") as f:
            docs = pickle.load(f)
        emb = np.load(p / "dense.npy") if r.dense else None
        return r.build(docs, dense_emb=emb)
