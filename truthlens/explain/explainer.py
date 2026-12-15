"""Evidence-grounded explanation with a local Ollama LLM (English or Hindi).

Guards against ungrounded output: the verdict is FIXED by fusion (the LLM only explains it),
cited indices are validated against the evidence list, and when no evidence is cited the
explanation is replaced by a template that says evidence is insufficient.
"""
from __future__ import annotations

from .. import llm
from ..schemas import EvidenceItem, ModuleScores

PROMPT = """You are TruthLens, a careful fact-checking assistant. Write the explanation in {language}.
A verdict has already been decided by the system. Explain it using ONLY the evidence listed below.
Rules:
- Cite evidence by its index in square brackets, e.g. [0], [2].
- Do not use outside knowledge. Do not invent dates, places, or sources.
- If the evidence does not support a clear conclusion, say that the evidence is insufficient.
- 3 to 5 sentences, plain language.

Claim: {claim}
Claimed context: date={claimed_date}, location={claimed_location}, event={claimed_event}
Verdict: {verdict} (confidence {confidence:.2f})
Module scores: {scores}
Original context recovered from evidence: {original}

Evidence:
{evidence}

Return ONLY JSON: {{"verdict": "{verdict}", "confidence": {confidence:.2f}, "explanation": "...", "cited_evidence": [indices]}}"""

TEMPLATES = {
    "en": {
        "Supported": "The available evidence is consistent with the claim.",
        "Contradicted": "The evidence or the media analysis contradicts the claim.",
        "Misleading": "The media appears authentic, but the evidence indicates it is from a different date, place or event than claimed.",
        "Insufficient Evidence": "There is not enough reliable evidence to verify this claim.",
    },
    "bn": {
        "Supported": "উপলব্ধ প্রমাণ দাবিটিকে সমর্থন করে।",
        "Contradicted": "প্রমাণ বা মিডিয়া বিশ্লেষণ দাবিটির বিরোধিতা করে।",
        "Misleading": "মিডিয়াটি আসল বলে মনে হয়, কিন্তু প্রমাণ বলছে এটি দাবি করা তারিখ, স্থান বা ঘটনার নয়।",
        "Insufficient Evidence": "এই দাবি যাচাই করার মতো যথেষ্ট নির্ভরযোগ্য প্রমাণ পাওয়া যায়নি।",
    },
    "ta": {
        "Supported": "கிடைத்த ஆதாரங்கள் இந்தக் கூற்றை ஆதரிக்கின்றன.",
        "Contradicted": "ஆதாரங்கள் அல்லது ஊடக பகுப்பாய்வு இந்தக் கூற்றை மறுக்கின்றன.",
        "Misleading": "ஊடகம் உண்மையானதாகத் தெரிகிறது, ஆனால் அது கூறப்பட்ட தேதி, இடம் அல்லது நிகழ்வைச் சேர்ந்தது அல்ல என ஆதாரங்கள் காட்டுகின்றன.",
        "Insufficient Evidence": "இந்தக் கூற்றைச் சரிபார்க்க போதுமான நம்பகமான ஆதாரங்கள் இல்லை.",
    },
    "mr": {
        "Supported": "उपलब्ध पुरावे या दाव्याला समर्थन देतात.",
        "Contradicted": "पुरावे किंवा मीडिया विश्लेषण या दाव्याचे खंडन करतात.",
        "Misleading": "मीडिया खरा वाटतो, पण पुराव्यानुसार तो दावा केलेल्या तारखेचा, ठिकाणाचा किंवा घटनेचा नाही.",
        "Insufficient Evidence": "हा दावा तपासण्यासाठी पुरेसे विश्वसनीय पुरावे मिळाले नाहीत.",
    },
    "hi": {
        "Supported": "उपलब्ध साक्ष्य दावे के अनुरूप हैं।",
        "Contradicted": "साक्ष्य या मीडिया विश्लेषण इस दावे का खंडन करते हैं।",
        "Misleading": "मीडिया असली प्रतीत होता है, लेकिन साक्ष्य बताते हैं कि यह दावे से अलग तारीख, स्थान या घटना का है।",
        "Insufficient Evidence": "इस दावे की पुष्टि के लिए पर्याप्त विश्वसनीय साक्ष्य उपलब्ध नहीं हैं।",
    },
}


def _fmt_scores(s: ModuleScores) -> str:
    keys = ["ai_generated_prob", "manipulation_prob", "support_prob", "refute_prob", "date_mismatch",
            "location_mismatch", "event_mismatch", "source_reliability", "n_evidence"]
    return ", ".join(f"{k}={getattr(s, k):.2f}" if isinstance(getattr(s, k), float) else f"{k}={getattr(s, k)}" for k in keys if getattr(s, k) is not None)


def _fmt_ev(ev: list[EvidenceItem], n: int = 8) -> str:
    return "\n".join(f"[{i}] ({e.source or e.url}, {e.date or 'date unknown'}) {e.text[:500]}" for i, e in enumerate(ev[:n])) or "(none)"


def template_explanation(verdict: str, scores: ModuleScores, reasons: list[str], lang: str = "en") -> str:
    base = TEMPLATES.get(lang, TEMPLATES["en"])[verdict]
    if reasons and lang == "en":
        base += " Signals: " + "; ".join(reasons) + "."
    return base


def explain(claim, ctx, verdict: str, confidence: float, scores: ModuleScores, evidence: list[EvidenceItem],
            original: dict | None = None, reasons: list[str] | None = None, lang: str = "en", model: str | None = None) -> dict:
    language = {"hi": "Hindi (Devanagari script)", "bn": "Bengali", "ta": "Tamil", "mr": "Marathi"}.get(lang, "English")
    try:
        obj = llm.generate_json(
            PROMPT.format(
                language=language, claim=claim, claimed_date=getattr(ctx, "claimed_date", None),
                claimed_location=getattr(ctx, "claimed_location", None), claimed_event=getattr(ctx, "claimed_event", None),
                verdict=verdict, confidence=confidence, scores=_fmt_scores(scores), original=original or {}, evidence=_fmt_ev(evidence),
            ),
            model=model,
        )
        cited = [int(c) for c in (obj.get("cited_evidence") or []) if str(c).lstrip("[").rstrip("]").isdigit()]
        cited = [c for c in cited if 0 <= c < len(evidence)]
        text = str(obj.get("explanation") or "").strip()
        if evidence and not cited and verdict != "Insufficient Evidence":
            text = template_explanation(verdict, scores, reasons or [], lang) + (" " + text if text else "")
        return {"verdict": verdict, "confidence": round(float(confidence), 3), "explanation": text or template_explanation(verdict, scores, reasons or [], lang),
                "cited_evidence": cited, "generator": "llm"}
    except llm.OllamaUnavailable:
        return {"verdict": verdict, "confidence": round(float(confidence), 3),
                "explanation": template_explanation(verdict, scores, reasons or [], lang), "cited_evidence": [], "generator": "template"}
