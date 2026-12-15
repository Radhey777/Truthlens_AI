"""End-to-end TruthLens pipeline: verify(text, image=None, video=None).

Each component is optional and is loaded only if its checkpoint/index exists, so the same
code runs (degraded, with warnings in the result) on a laptop CPU without Ollama, and fully
on Colab with trained checkpoints on Drive.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .context.ooc import OOCModule, caption_image
from .explain.explainer import explain
from .fusion.calibration import entropy
from .fusion.features import to_vector
from .fusion.rules import rule_fusion
from .retrieval.live import factcheck_search, rating_to_score, web_search, web_search_claim
from .retrieval.source_reliability import reliability
from .schemas import EvidenceItem, ModuleScores, VerifyResult
from .text.claim_extraction import extract_context
from .utils import LOG, REPO_ROOT, load_config, path

_DEFAULT = None


def get_default_pipeline():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = TruthLens.from_config(REPO_ROOT / "configs" / "pipeline.yaml")
    return _DEFAULT


class TruthLens:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.warnings_init: list[str] = []
        self.retriever = self._try(self._load_retriever, "retrieval index")
        self.verifier = self._try(self._load_verifier, "claim verifier")
        self.aigen = self._try(self._load_aigen, "AI-image detector")
        self.video = self._try(self._load_video, "video deepfake detector")
        self.fusion = self._try(self._load_fusion, "learned fusion")
        embedder = self.retriever.dense if (self.retriever and self.retriever.dense) else None
        self.ooc = OOCModule(retrieve=self._retrieve_for_image, embedder=embedder,
                             llm_model=cfg.get("llm_model"), vlm_model=cfg.get("vlm_model"))

    @classmethod
    def from_config(cls, p):
        return cls(load_config(p))

    # ------------------------------------------------------------------ loading
    def _try(self, fn, name):
        try:
            obj = fn()
            if obj is None:
                self.warnings_init.append(f"{name}: not available (no checkpoint configured/found)")
            return obj
        except Exception as e:  # keep the pipeline usable
            LOG.warning("%s failed to load: %s", name, e)
            self.warnings_init.append(f"{name}: failed to load ({type(e).__name__})")
            return None

    def _p(self, key):
        v = self.cfg.get(key)
        if not v:
            return None
        p = Path(v)
        return p if p.is_absolute() else path(v)

    def _load_retriever(self):
        p = self._p("kb_index")
        if not p or not (p / "docs.pkl").exists():
            return None
        from .retrieval.index import HybridRetriever

        return HybridRetriever.load(p, dense_model=self.cfg.get("dense_model", "intfloat/multilingual-e5-small"),
                                    reranker=self.cfg.get("reranker"))

    def _load_verifier(self):
        p = self._p("verifier_ckpt")
        if not p or not p.exists():
            return None
        from .text.verifier import ClaimVerifier

        return ClaimVerifier.from_checkpoint(p)

    def _load_aigen(self):
        p = self._p("aigen_head")
        if not p or not p.exists():
            return None
        from .image.aigen import AIImageDetector

        return AIImageDetector(p, arch=self.cfg.get("clip_arch", "ViT-L-14"), pretrained=self.cfg.get("clip_pretrained", "openai"))

    def _load_video(self):
        p = self._p("video_ckpt")
        if not p or not p.exists():
            return None
        from .video.model import DeepfakeVideoDetector

        return DeepfakeVideoDetector(p)

    def _load_fusion(self):
        p = self._p("fusion_model")
        if not p or not p.exists():
            return None
        from .fusion.learned import LearnedFusion

        return LearnedFusion.load(p)

    # ------------------------------------------------------------------ retrieval
    def _kb_search(self, query: str, k: int) -> list[EvidenceItem]:
        if not self.retriever:
            return []
        out = []
        for d, s in self.retriever.search(query, k=k, min_dense=float(self.cfg.get("min_dense", 0.85)),
                                          min_bm25_frac=float(self.cfg.get("min_bm25_frac", 0.3))):
            m = d.meta or {}
            out.append(EvidenceItem(text=d.text, source=m.get("source", ""), url=m.get("url", ""), date=m.get("date"),
                                    score=s, origin="kb", doc_id=d.doc_id, rating=m.get("rating")))
        return out

    def _nli(self):
        """Lazily load the NLI evidence reader used for live web results (None if unavailable)."""
        if not hasattr(self, "_nli_model"):
            self._nli_model = None
            name = self.cfg.get("nli_model")
            if name:
                try:
                    from .text.nli import EvidenceNLI

                    self._nli_model = EvidenceNLI(name)
                except Exception as e:  # offline / not downloaded
                    LOG.warning("evidence NLI not available: %s", e)
        return self._nli_model

    def _confirm_same_claim(self, claim: str, matched: list[EvidenceItem]):
        """Embedding similarity cannot see negation ("X causes Y" vs "X does not cause Y"), so a fact-check is only
        used if an NLI model confirms it states the same claim. Returns (fact-check, inverted) or (None, False);
        inverted=True means the fact-checked claim is the opposite of the user's claim and was rated true."""
        nli = self._nli()
        if nli is None:
            return (matched[0], False) if matched else (None, False)
        import re as _re

        for e in matched[:3]:
            m = _re.search(r"Fact-checked claim:\s*(.*?)(?:\s*\(claimed by|\s*Verdict by|$)", e.text, flags=_re.S)
            fc_claim = (m.group(1) if m else e.text).strip()
            p = nli.score(claim, [fc_claim], gate=False)  # premise = fact-checked claim, hypothesis = user's claim
            if p["SUPPORTS"] >= 0.5 and p["REFUTES"] < 0.5:
                return e, False
            if p["REFUTES"] >= 0.7 and rating_to_score(e.rating) == 0.0:
                return e, True
        return None, False

    def _retrieve(self, query: str, lang: str | None) -> list[EvidenceItem]:
        k = int(self.cfg.get("top_k", 8))
        ev = self._kb_search(query, k)
        if self.cfg.get("use_factcheck_api", True):
            ev += factcheck_search(query, language=lang)
        if self.cfg.get("use_web_search", False) is True:  # "fallback" mode is handled in verify()
            ev += web_search(query)
        seen, out = set(), []
        for e in ev:
            key = e.url or e.text[:100]
            if key not in seen:
                seen.add(key)
                out.append(e)
        return out

    def _retrieve_for_image(self, query, ctx):
        return self._retrieve(query, getattr(ctx, "language", None))

    def _evidence_quality(self, claim: str, ev: list[EvidenceItem]) -> float | None:
        if not ev or not self.retriever or not self.retriever.dense:
            return None
        q = self.retriever.dense.encode([claim], "query")
        d = self.retriever.dense.encode([e.text for e in ev[:15]], "passage")
        sims = (d @ q[0]).tolist()
        for e, s in zip(ev, sims):
            e.meta["cosine"] = round(float(s), 4)
        return float(np.mean(sorted(sims, reverse=True)[:3]))

    def _matched_factchecks(self, ev: list[EvidenceItem]) -> list[EvidenceItem]:
        """Fact-checks whose claim is (nearly) the same claim as the post. Only these may pass their
        verdict on; a fact-check about a different claim is just related evidence."""
        th_kb = float(self.cfg.get("factcheck_match", 0.90))
        th_api = float(self.cfg.get("factcheck_match_api", 0.86))
        out = []
        for e in ev:
            c = e.meta.get("cosine")
            if e.rating and c is not None and c >= (th_api if e.origin == "factcheck_api" else th_kb):
                out.append(e)
        return sorted(out, key=lambda e: -e.meta["cosine"])

    # ------------------------------------------------------------------ main entry
    def verify(self, text: str, image=None, video=None, post_date: str | None = None, explain_lang: str = "en",
               evidence: list[EvidenceItem] | None = None, use_llm: bool = True, progress=None, web: bool = True) -> VerifyResult:
        import time as _time

        t0, timing = _time.time(), {}

        def step(name):  # report the current stage to the UI and log how long the previous one took
            timing[name] = round(_time.time() - t0, 1)
            if progress:
                progress(name)

        ocr_text = ""
        if not (text or "").strip() and image is not None and self.cfg.get("ocr"):
            # a screenshot of a news post: read its headline and fact-check that text
            step("ocr")
            from .image.ocr import read_headline

            ocr_text = read_headline(_as_pil(image))
            text = ocr_text
        step("kb")
        use_llm = use_llm and bool(self.cfg.get("use_llm", True))  # demo config turns the slow local LLM off
        warnings = list(self.warnings_init)
        ctx = extract_context(text or "", post_date=post_date, use_llm=use_llm, model=self.cfg.get("llm_model"))
        if ctx.extractor == "rules":
            warnings.append("context extracted with rules (LLM unavailable)")
        if ctx.claimed_date is None and post_date and (image is not None or video is not None):
            # A post that shares media as news implicitly claims it is current; flagged so users can see it.
            ctx.claimed_date = post_date
            warnings.append(f"claimed date not stated; using the post date {post_date} as the implied date")
        s = ModuleScores()
        if ocr_text:
            s.extra["ocr_text"] = ocr_text

        # ---- media
        keyframe = None
        if video is not None:
            if self.video:
                vr = self.video.predict(video)
                s.manipulation_prob = vr["manipulation_prob"]
                s.extra["face_rate"] = vr["face_rate"]
                s.uncertainty["media"] = entropy([1 - vr["manipulation_prob"], vr["manipulation_prob"]])
            from .video.faces import sample_frames
            from PIL import Image

            fr = sample_frames(video, 3)
            if fr:
                keyframe = Image.fromarray(fr[len(fr) // 2])
        img = image if image is not None else keyframe
        if img is not None:
            step("media")
            pil = _as_pil(img)
            if self.aigen:
                s.ai_generated_prob = self.aigen.predict(pil)
                u = entropy([1 - s.ai_generated_prob, s.ai_generated_prob])
                s.uncertainty["media"] = min(u, s.uncertainty.get("media", 1.0))
            if isinstance(image, (str, Path)):
                from .image.metadata import inspect

                s.extra["metadata"] = inspect(image)

        # ---- evidence
        if evidence is None:
            evidence = self._retrieve(ctx.claim, ctx.language) if (ctx.claim or "").strip() else []
            step("kb")
        original, earliest = {}, None
        if img is not None and (ctx.claimed_date or ctx.claimed_location or ctx.claimed_event):
            cap = caption_image(_as_pil(img), self.cfg.get("vlm_model")) if use_llm else {"caption": ""}
            img_ev = self._retrieve(" ".join([cap.get("caption", ""), ctx.claim]).strip(), ctx.language)
            merged = _dedupe(evidence + img_ev)
            r = self.ooc.run(_as_pil(img), ctx, evidence=merged, caption=cap)
            s.date_mismatch, s.location_mismatch, s.event_mismatch = r["date_mismatch"], r["location_mismatch"], r["event_mismatch"]
            original, earliest = r["original_context"], r["earliest_evidence_date"]
            evidence = r["evidence"] if r["evidence"] else evidence
            s.extra["caption"] = cap.get("caption")
        s.n_evidence = len(evidence)
        s.evidence_quality = self._evidence_quality(ctx.claim, evidence)
        if evidence:
            s.source_reliability = float(np.mean([reliability(e.url or e.source) for e in evidence[:5]]))
            from .retrieval.live import is_context_rating

            matched = self._matched_factchecks(evidence)
            best, inverted = self._confirm_same_claim(ctx.claim, matched)
            if best is not None:  # the closest confirmed fact-check decides; show it first
                s.factcheck_refute = rating_to_score(best.rating)
                if inverted:  # the fact-checked claim says the opposite (e.g. "X does NOT cause Y" rated true)
                    s.factcheck_refute = 1.0
                    s.extra["factcheck_inverted"] = True
                s.extra["factcheck_ooc"] = is_context_rating(best.rating) and not inverted
                s.extra["factcheck_true"] = s.factcheck_refute == 0.0
                s.extra["matched_factcheck"] = {"source": best.source, "rating": best.rating, "date": best.date,
                                                "similarity": best.meta.get("cosine")}
                evidence = [best] + [e for e in evidence if e is not best]

        # ---- live web search (RAG over the open web) when no stored fact-check matches the claim
        if web and self.cfg.get("use_web_search") == "fallback" and not s.extra.get("matched_factcheck") and (ctx.claim or "").strip():
            step("web")
            web = [e for e in web_search_claim(ctx.claim, max_results=int(self.cfg.get("web_results", 8))) if len(e.text) > 40]
            if web and self.retriever and self.retriever.dense:
                q = self.retriever.dense.encode([ctx.claim], "query")
                d = self.retriever.dense.encode([e.text for e in web], "passage")
                for e, c in zip(web, (d @ q[0]).tolist()):
                    e.meta["cosine"] = round(float(c), 4)
                web = sorted([e for e in web if e.meta["cosine"] >= float(self.cfg.get("web_min_cos", 0.80))],
                             key=lambda e: -e.meta["cosine"])
            if web:
                s.extra["web_sources"] = len(web)
                evidence = _dedupe(web + evidence)
                evidence.sort(key=lambda e: -(e.meta.get("cosine") or 0))
                s.n_evidence = len(evidence)
                s.evidence_quality = float(np.mean([e.meta.get("cosine") or 0 for e in evidence[:3]]))
                s.source_reliability = float(np.mean([reliability(e.url or e.source) for e in evidence[:5]]))

        # ---- text verifier (web evidence -> multilingual NLI reader; stored fact-check evidence -> XLM-R verifier)
        if s.extra.get("web_sources") and self._nli() is not None:
            step("read")
            from .text.nli import passage_weight

            web_items = [e for e in evidence if e.origin == "web"][:10]
            p = self._nli().score(ctx.claim, [e.text for e in web_items], [passage_weight(e.url or e.source) for e in web_items])
            s.support_prob, s.refute_prob, s.nei_prob = p["SUPPORTS"], p["REFUTES"], p["NOT_ENOUGH_INFO"]
            s.uncertainty["text"] = entropy(list(p.values()))
            s.extra["reader"] = "nli"
            if getattr(self._nli(), "last_relation", None):
                s.extra["spouse_rule"] = self._nli().last_relation
        elif self.verifier and evidence:
            p = self.verifier.verify(ctx.claim, [e.text for e in evidence[:5]])
            s.support_prob, s.refute_prob, s.nei_prob = p["SUPPORTS"], p["REFUTES"], p["NOT_ENOUGH_INFO"]
            s.uncertainty["text"] = entropy(list(p.values()))
        s.extra["earliest_evidence_date"] = earliest

        # ---- fusion
        reasons = []
        if self.fusion is not None:
            from . import VERDICTS

            x = to_vector(s)[None]
            prob = self.fusion.predict_proba(x)[0]
            k = int(self.fusion.predict(x)[0])
            verdict, conf, fusion_name = VERDICTS[k], float(prob.max()), "learned"
        else:
            verdict, conf, reasons = rule_fusion(s, self.cfg.get("rule_thresholds"))
            s.extra["media_decided"] = bool(reasons) and ("AI-generation" in reasons[0] or "deepfake" in reasons[0])
            fusion_name = "rules"

        step("done")
        print("[TruthLens] time (s) at each stage:", timing, flush=True)
        if use_llm:
            ex = explain(ctx.claim, ctx, verdict, conf, s, evidence, original, reasons, lang=explain_lang, model=self.cfg.get("llm_model"))
        else:
            from .explain.explainer import template_explanation

            ex = {"explanation": template_explanation(verdict, s, reasons, explain_lang), "cited_evidence": []}
        return VerifyResult(verdict=verdict, confidence=round(conf, 4), explanation=ex["explanation"], evidence=evidence,
                            scores=s, context=ctx, original_context=original, cited_evidence=ex["cited_evidence"],
                            fusion=fusion_name, warnings=warnings)


def _dedupe(ev):
    seen, out = set(), []
    for e in ev:
        k = e.url or e.text[:100]
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def _as_pil(img):
    from PIL import Image

    if hasattr(img, "convert"):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB")
    return Image.open(img).convert("RGB")
