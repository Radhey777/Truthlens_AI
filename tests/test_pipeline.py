"""verify() on fixed examples in degraded mode (no checkpoints, no Ollama, no API key)."""
from PIL import Image

from truthlens.pipeline import TruthLens
from truthlens.schemas import EvidenceItem


def make_pipe(tmp_path):
    return TruthLens({"kb_index": str(tmp_path / "none"), "use_factcheck_api": False})


def test_ooc_2020_to_2025_is_misleading(tmp_path):
    p = make_pipe(tmp_path)
    img = Image.new("RGB", (64, 64), (120, 130, 140))
    ev = [EvidenceItem(text="News report: volunteer helps injured man during floods", source="example-news.in",
                       url="https://example-news.in/a", date="2020-05-14")]
    r = p.verify("Aaj 2025 mein is bhai ne ek aadmi ki madad ki", image=img, evidence=ev, use_llm=False)
    assert r.verdict == "Misleading"
    assert r.scores.date_mismatch == 1.0
    assert r.scores.extra["earliest_evidence_date"] == "2020-05-14"
    assert r.explanation


def test_no_evidence_is_insufficient(tmp_path):
    r = make_pipe(tmp_path).verify("Some unverifiable claim about a village", evidence=[], use_llm=False)
    assert r.verdict == "Insufficient Evidence"


def test_result_serialises(tmp_path):
    import json

    r = make_pipe(tmp_path).verify("claim", evidence=[], use_llm=False)
    json.dumps(r.to_dict(), default=str)


def test_hindi_template(tmp_path):
    r = make_pipe(tmp_path).verify("दावा", evidence=[], use_llm=False, explain_lang="hi")
    assert "साक्ष्य" in r.explanation


def test_factcheck_evidence_kept_at_inference(tmp_path):
    """Fact-check articles are the best evidence at inference (the leakage filter is for benchmarks only)."""
    p = make_pipe(tmp_path)
    ev = [EvidenceItem(text="BOOM: the photo is a screengrab from a video uploaded in October 2021.",
                       source="BOOM", url="https://www.boomlive.in/fact-check/x", date="2025-04-24", rating="False")]
    r = p.verify("First image of the attacker in Pahalgam, 22 April 2025", image=Image.new("RGB", (32, 32)), evidence=ev, use_llm=False)
    assert r.verdict == "Misleading" and r.original_context["original_date"].startswith("2021-10")
