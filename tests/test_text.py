from truthlens.text.claim_extraction import extract_context, extract_dates
from truthlens.text.langid import detect_language
from truthlens.text.normalize import normalize_text


def test_langid_scripts():
    assert detect_language("The photo shows flood relief in Assam in 2020.")["lang"] == "en"
    assert detect_language("यह तस्वीर 2020 की है और असम की बाढ़ की है")["lang"] == "hi"
    assert detect_language("Yeh photo 2025 ki hai, bhai ne madad ki aur sab log dekh rahe the")["lang"] == "hinglish"
    assert detect_language("ये video Delhi का है, bilkul sach")["lang"] == "hinglish"
    assert detect_language("")["lang"] == "unk"


def test_normalize():
    s = normalize_text("Check this 😱😱 https://t.co/abc @user #FakeNews sooooo bad")
    assert "http" not in s and "@user" not in s and "FakeNews" in s and "sooooo" not in s
    assert normalize_text("क़​") == "क़"  # NFC + zero-width removal


def test_dates():
    assert "14 May 2020" in extract_dates("taken on 14 May 2020 in Assam")
    assert extract_dates("photo from 2019")[0] == "2019"
    assert any("2025" in d for d in extract_dates("मार्च 2025 की घटना"))


def test_rule_context_without_llm():
    ctx = extract_context("Viral: man helps victim in Mumbai on 3 March 2025", use_llm=False)
    assert ctx.claimed_date == "3 March 2025"
    assert ctx.claimed_location == "Mumbai"
    assert ctx.extractor == "rules"


def test_llm_unavailable_falls_back():
    ctx = extract_context("Photo from Kabul 2021", use_llm=True)
    assert ctx.extractor == "rules" and ctx.claimed_date == "2021"
