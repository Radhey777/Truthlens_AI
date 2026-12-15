"""TruthLens AI — web app (Gradio).

  python app/app.py --config configs/demo.yaml          # local (opens the browser)
  python app/app.py --config configs/demo.yaml --share  # public link (e.g. on Colab/Kaggle)

Every interface string comes from app/i18n.py, so the selected language is never mixed with another.
"""
from __future__ import annotations

import argparse
import html
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from i18n import LANGS, T, rating_category  # noqa: E402
from truthlens.text.decompose import split_claim  # noqa: E402
from truthlens.pipeline import TruthLens  # noqa: E402

CONFIG = ROOT / "configs" / "pipeline.yaml"
PIPE = None

VCOLOR = {"Supported": ("#22c55e", "rgba(34,197,94,.10)", "✓"), "Contradicted": ("#e50914", "rgba(229,9,20,.12)", "✕"),
          "Misleading": ("#f59e0b", "rgba(245,158,11,.10)", "!"), "Insufficient Evidence": ("#9ca3af", "rgba(156,163,175,.10)", "?"),
          "Partly True": ("#eab308", "rgba(234,179,8,.10)", "½")}
RCOLOR = {"false": "#e50914", "misleading": "#d97706", "true": "#16a34a", "other": "#525252"}

CSS = """
:root, .gradio-container, .dark {--tl-ink:#f5f5f1; --tl-muted:#a3a3a3; --tl-line:#2a2a2a; --tl-red:#e50914; --tl-red2:#b20710;
  --tl-bg:#0b0b0b; --tl-card:#181818; --tl-card2:#212121;
  --body-background-fill:#0b0b0b; --background-fill-primary:#181818; --background-fill-secondary:#141414;
  --block-background-fill:#181818; --input-background-fill:#232323; --input-background-fill-focus:#262626;
  --border-color-primary:#2f2f2f; --input-border-color:#333; --input-border-color-focus:#e50914;
  --body-text-color:#f5f5f1; --body-text-color-subdued:#9a9a9a; --block-label-text-color:#d4d4d4;
  --color-accent:#e50914; --color-accent-soft:rgba(229,9,20,.15); --link-text-color:#ff4d57;}
body, .gradio-container {background: var(--tl-bg) !important; color: var(--tl-ink) !important;}
.gradio-container {max-width: 100% !important; padding: 0 !important; margin: 0 !important;
  font-family: Inter, 'Noto Sans Devanagari', 'Noto Sans Bengali', 'Noto Sans Tamil', system-ui, sans-serif !important;}
.gradio-container > main, .gradio-container .main, .gradio-container .contain {padding: 0 !important; max-width: 100% !important;}
footer, .built-with, .show-api {display: none !important;}
.tl-wrap {max-width: 1180px; margin: 0 auto; padding: 0 20px;}
::selection {background: rgba(229,9,20,.45);}

/* top bar */
.tl-strip {height:3px; background: var(--tl-red);}
#tl-top {background: rgba(11,11,11,.92) !important; backdrop-filter: blur(10px); border-bottom:1px solid #1f1f1f; position: sticky; top:0; z-index: 50;
  padding: 6px max(20px, calc((100% - 1140px)/2)) !important; gap:16px !important; align-items:center !important; margin:0 !important; flex-wrap: nowrap !important;}
.tl-brand {display:flex; align-items:center; gap:12px; text-decoration:none !important;}
.tl-logo {width:40px; height:40px; border-radius:8px; background: var(--tl-red); display:flex; align-items:center; justify-content:center;
  color:#fff; font-weight:900; font-size:21px; box-shadow:0 0 22px rgba(229,9,20,.45);}
.tl-brand b {font-size:20px; color:#fff; letter-spacing:.2px; display:block; line-height:1.15; font-weight:800;}
.tl-brand b em {color: var(--tl-red); font-style: normal;}
.tl-brand span {font-size:12.5px; color:var(--tl-muted);}
.tl-nav {display:flex; gap:26px; margin-left:auto; font-size:14.5px; font-weight:500;}
.tl-nav a {color: #d4d4d4 !important; text-decoration:none !important; transition: color .15s;}
.tl-nav a:hover {color: #fff !important;}
#tl-navhtml {flex: 1 1 auto !important; min-width: 0 !important;}
#tl-lang {flex: 0 0 190px !important; max-width: 190px; background: transparent !important; border: none !important; box-shadow:none !important; padding:0 !important;}
#tl-lang [data-testid=block-info], #tl-lang label > span:first-child {background: transparent !important; color: var(--tl-muted) !important; font-size: 12px !important; padding: 0 !important;}
#tl-lang input {color:#fff !important;}
#tl-lang .wrap-inner, #tl-lang .secondary-wrap {background:#1c1c1c !important; border:1px solid #3a3a3a !important; border-radius: 8px !important;}
ul.options {background:#1c1c1c !important; border:1px solid #333 !important; box-shadow: 0 12px 30px rgba(0,0,0,.6) !important;}
ul.options li {color:#eee !important;}
ul.options li:hover, ul.options li.active, ul.options li.selected {background: rgba(229,9,20,.18) !important; color:#fff !important;}

/* hero */
.tl-hero {position:relative; overflow:hidden; color:#fff; padding: 70px 0 110px;
  background: radial-gradient(900px 420px at 80% 0%, rgba(229,9,20,.35), transparent 65%),
              radial-gradient(700px 380px at 0% 100%, rgba(229,9,20,.12), transparent 70%),
              linear-gradient(180deg,#111 0%, #0b0b0b 100%);}
.tl-hero::after {content:''; position:absolute; left:0; right:0; bottom:0; height:120px; background: linear-gradient(180deg, transparent, var(--tl-bg));}
.tl-hero .tl-wrap {position:relative; z-index:1;}
.tl-hero h1 {font-size: 50px; line-height:1.12; margin:0 0 16px; font-weight:900; letter-spacing:-.8px; color:#fff;}
.tl-hero p {font-size: 18px; line-height:1.65; max-width: 760px; color:#cfcfcf; margin:0;}
.tl-badges {display:flex; flex-wrap:wrap; gap:10px; margin-top: 26px;}
.tl-badges span {background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.14); padding: 8px 15px; border-radius: 6px; font-size: 13.5px; color:#eee;}
.tl-badges span::before {content:'●'; margin-right:8px; color: var(--tl-red); font-size: 10px; vertical-align: 2px;}

/* main cards */
#tl-main {max-width:1180px; margin: -70px auto 0 !important; padding: 0 20px !important; gap: 22px !important; position: relative; z-index: 5;}
.tl-card {background: var(--tl-card) !important; border:1px solid var(--tl-line) !important; border-radius: 14px !important;
  box-shadow: 0 20px 50px rgba(0,0,0,.55) !important; padding: 22px !important; gap: 12px !important;}
.tl-card .block, .tl-card .form {background: transparent !important; border-color: transparent !important; box-shadow:none !important;}
.tl-h {font-size: 18px; font-weight: 700; margin: 4px 0 0; color: #fff;}
.tl-card [data-testid=block-info] {background: transparent !important; color: #cfcfcf !important; font-weight: 600 !important; padding-left:0 !important;}
.tl-card textarea, .tl-card input[type=text] {font-size: 15.5px !important; background: #232323 !important; color:#fff !important;
  border:1px solid #333 !important; border-radius: 8px !important;}
.tl-card textarea:focus, .tl-card input[type=text]:focus {border-color: var(--tl-red) !important; box-shadow: 0 0 0 3px rgba(229,9,20,.18) !important;}
.tl-card textarea::placeholder, .tl-card input::placeholder {color:#777 !important;}
#tl-verify {background: var(--tl-red) !important; color:#fff !important; font-size: 16.5px !important; font-weight: 700 !important; min-height: 50px;
  border-radius: 8px !important; border:none !important; box-shadow: 0 8px 24px rgba(229,9,20,.35); transition: background .15s;}
#tl-verify:hover {background: #f6121d !important;}
#tl-clear {border-radius: 8px !important; min-height: 50px; font-weight: 600 !important; background: rgba(255,255,255,.08) !important;
  color:#eee !important; border:1px solid #3a3a3a !important;}
#tl-clear:hover {background: rgba(255,255,255,.14) !important;}
.tl-exbtn {text-align:left !important; justify-content:flex-start !important; white-space: normal !important; font-weight: 500 !important;
  font-size: 13.5px !important; border-radius: 8px !important; border:1px solid #2f2f2f !important; background: #202020 !important;
  color: #e5e5e5 !important; padding: 10px 12px !important; line-height:1.45 !important; min-height: 44px; box-shadow:none !important;}
.tl-exbtn:hover {border-color: var(--tl-red) !important; background:#2a1416 !important; color:#fff !important;}
.tl-card .tab-nav, .tl-card [role=tablist] {border-color:#2f2f2f !important;}
.tl-card [role=tab] {color:#aaa !important; font-weight:600 !important;}
.tl-card [role=tab][aria-selected=true], .tl-card [role=tab].selected {color:#fff !important; border-color: var(--tl-red) !important;}
.tl-card [role=tab][aria-selected=true]::after, .tl-card [role=tab].selected::after {background: var(--tl-red) !important;}

/* upload: hide Gradio's built-in (English) prompt text, show our localized hint */
.tl-up .wrap {font-size: 0 !important; gap: 0 !important; color:#888 !important;}
.tl-up .or {display:none !important;}
.tl-up {border: 2px dashed #3a3a3a !important; border-radius: 10px !important; background: #141414 !important;}
.tl-up:hover {border-color: var(--tl-red) !important;}
.tl-hint {font-size: 13px; color: var(--tl-muted); text-align:center; margin: 2px 0 0;}
.tl-note {font-size: 12.5px; color: #fbbf24; background: rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.3); border-radius:8px; padding:8px 11px;}

/* result */
.tl-empty {border: 2px dashed #333; border-radius: 12px; padding: 46px 24px; text-align:center; color: var(--tl-muted); font-size: 15px;}
.tl-empty .ic {font-size: 40px; margin-bottom: 10px; opacity:.7;}
.tl-load {display:flex; align-items:center; gap:14px; padding: 26px; border-radius: 12px; background:#1f1f1f; border:1px solid #2f2f2f; color:#eee; font-weight:600;}
.tl-spin {width:28px; height:28px; flex:0 0 28px; border:3px solid #3a3a3a; border-top-color: var(--tl-red); border-radius:50%; animation: tlspin .8s linear infinite;}
@keyframes tlspin {to {transform: rotate(360deg);}}
.tl-verdict {border-radius: 12px; padding: 22px; display:flex; gap:18px; align-items:center; border:1px solid; border-left-width: 5px;}
.tl-vic {flex:0 0 64px; height:64px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:32px; font-weight:800; color:#fff;}
.tl-vlabel {font-size: 32px; font-weight: 900; letter-spacing: .5px; line-height:1.2;}
.tl-vmean {font-size: 14.5px; color: #e5e5e5; margin-top: 4px; line-height:1.55;}
.tl-conf {display:flex; align-items:center; gap:10px; margin-top: 12px; font-size: 13px; color: var(--tl-muted);}
.tl-bar {flex:1; height: 7px; background: rgba(255,255,255,.1); border-radius: 99px; overflow:hidden;}
.tl-bar > div {height:100%; border-radius:99px;}
.tl-sec {margin-top: 20px;}
.tl-sec h4 {font-size: 14.5px; font-weight: 700; color: #fff; margin: 0 0 8px;}
.tl-match {border:1px solid #3a3a3a; background:#1f1f1f; border-radius: 10px; padding: 12px 14px; font-size: 14px; line-height:1.8; color:#ddd;}
.tl-match b {color:#fff;}
.tl-why {background:#1f1f1f; border:1px solid #2f2f2f; border-left: 3px solid var(--tl-red); border-radius: 10px; padding: 13px 15px; font-size: 14.5px; line-height:1.7; color:#e5e5e5;}
.tl-meta {display:flex; flex-wrap:wrap; gap:8px; font-size: 12.5px; color: var(--tl-muted); margin-top: 12px;}
.tl-meta span {background:#222; border:1px solid #2f2f2f; border-radius: 6px; padding: 4px 9px;}
.tl-meta b {color:#fff;}
.tl-ev {border:1px solid #2a2a2a; border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; background:#1c1c1c; transition: border-color .15s;}
.tl-ev:hover {border-color:#444;}
.tl-ev.cited {box-shadow: inset 3px 0 0 var(--tl-red);}
.tl-evh {display:flex; flex-wrap:wrap; gap:7px; align-items:center; font-size: 12.5px; margin-bottom: 6px; color: var(--tl-muted);}
.tl-evh b {color: #fff; font-size: 13.5px; margin-right: 2px;}
.tl-pill {padding: 2px 9px; border-radius: 4px; font-size: 11.5px; font-weight: 700; color:#fff;}
.tl-chip {padding: 2px 8px; border-radius: 4px; background:#2a2a2a; color:#bbb;}
.tl-evb {font-size: 14px; line-height:1.6; color: #d4d4d4;}
.tl-ev a {font-size: 12.5px; color: #ff4d57 !important; font-weight:600; text-decoration:none;}
.tl-evnote {font-size: 12px; color: #888; margin: -2px 0 8px;}
details.tl-det {border:1px solid #2f2f2f; border-radius: 10px; padding: 10px 14px; margin-top: 16px; background:#1c1c1c;}
details.tl-det summary {cursor:pointer; font-weight: 600; font-size: 14px; color:#eee;}
.tl-table {width:100%; border-collapse: collapse; font-size: 13.5px; margin-top: 8px; color:#ccc;}
.tl-table td {padding: 7px 4px; border-bottom: 1px solid #2a2a2a;}
.tl-table td:last-child {text-align:right; font-weight:700; color:#fff; font-variant-numeric: tabular-nums;}

/* sections */
.tl-section {padding: 64px 0 10px;}
.tl-section h2 {font-size: 28px; font-weight: 800; margin: 0 0 22px; color: #fff;}
.tl-section h2::before {content:''; display:inline-block; width:5px; height:24px; background: var(--tl-red); margin-right:12px; vertical-align:-3px; border-radius:2px;}
.tl-steps {display:grid; grid-template-columns: repeat(auto-fit, minmax(200px,1fr)); gap: 14px;}
.tl-step {background: var(--tl-card); border:1px solid var(--tl-line); border-radius: 12px; padding: 18px; transition: transform .2s, border-color .2s;}
.tl-step:hover {transform: translateY(-4px) scale(1.02); border-color: #444;}
.tl-step .n {width:34px; height:34px; border-radius:6px; background: rgba(229,9,20,.15); color: #ff4d57; font-weight:800; display:flex;
  align-items:center; justify-content:center; margin-bottom: 10px;}
.tl-step b {display:block; font-size: 15.5px; margin-bottom: 5px; color:#fff;}
.tl-step p {margin:0; font-size: 13.5px; color: var(--tl-muted); line-height:1.6;}
.tl-status {display:flex; flex-wrap:wrap; gap: 10px; margin-top: 22px; align-items:center; color:#ddd;}
.tl-status .t {font-weight:700; margin-right: 6px; color:#fff;}
.tl-status span.m {background: var(--tl-card); border:1px solid var(--tl-line); border-radius: 6px; padding: 6px 13px; font-size: 13px; color:#ccc;}
.tl-dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px;}
.tl-about {background: var(--tl-card); border:1px solid var(--tl-line); border-radius: 12px; padding: 22px; font-size: 15px; line-height:1.75; color: #bdbdbd;}
.tl-footer {margin-top: 64px; background:#000; border-top:1px solid #1f1f1f; padding: 28px 0; font-size: 13.5px;}
.tl-footer span {color:#8c8c8c !important;}
.tl-footer .tl-wrap {display:flex; justify-content:space-between; gap: 16px; flex-wrap: wrap;}
@media (max-width: 760px) {.tl-nav {display:none;} .tl-hero h1 {font-size: 34px;} .tl-hero {padding: 40px 0 90px;}}
"""

# dark design: force Gradio's dark mode so its own widgets match
HEAD = """<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Noto+Sans+Devanagari:wght@400;600;700;800&family=Noto+Sans+Bengali:wght@400;600;700;800&family=Noto+Sans+Tamil:wght@400;600;700;800&display=swap">
<script>(function(){try{var u=new URL(location.href);if(u.searchParams.get('__theme')!=='dark'){
u.searchParams.set('__theme','dark');location.replace(u.toString());}}catch(e){}})();</script>"""


def pipe():
    global PIPE
    if PIPE is None:
        PIPE = TruthLens.from_config(CONFIG)
    return PIPE


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else ""


# ---------------------------------------------------------------- static sections
def nav_html(lc):
    t = T[lc]
    return (f"<div style='display:flex;align-items:center;gap:16px;width:100%'>"
            f"<a class='tl-brand' href='#tl-verify-sec'><div class='tl-logo'>T</div><div><b>Truth<em>Lens</em> AI</b>"
            f"<span>{_e(t['brand_sub'])}</span></div></a><nav class='tl-nav'><a href='#tl-verify-sec'>{_e(t['nav_verify'])}</a>"
            f"<a href='#tl-how'>{_e(t['nav_how'])}</a><a href='#tl-about'>{_e(t['nav_about'])}</a></nav></div>")


def hero_html(lc):
    t = T[lc]
    badges = "".join(f"<span>{_e(b)}</span>" for b in t["badges"])
    return (f"<div class='tl-hero' id='tl-verify-sec'><div class='tl-wrap'><h1>{_e(t['hero_title'])}</h1>"
            f"<p>{_e(t['hero_text'])}</p><div class='tl-badges'>{badges}</div></div></div>")


def head_html(title):
    return f"<div class='tl-h'>{_e(title)}</div>"


def media_note_html(lc, p):
    if p.aigen is not None and p.video is not None:
        return ""
    return f"<div class='tl-note'>{_e(T[lc]['video_note' if p.aigen is not None else 'media_note'])}</div>"


def how_html(lc, p):
    t = T[lc]
    steps = "".join(f"<div class='tl-step'><div class='n'>{i + 1}</div><b>{_e(a)}</b><p>{_e(b)}</p></div>"
                    for i, (a, b) in enumerate(t["steps"]))
    mods = [("rag", p.retriever is not None), ("verifier", p.verifier is not None),
            ("aigen", p.aigen is not None), ("video", p.video is not None)]
    chips = "".join(f"<span class='m'><span class='tl-dot' style='background:{'#16a34a' if ok else '#cbd5e1'}'></span>"
                    f"{_e(t['modules'][k])} — {_e(t['on_state'] if ok else t['off_state'])}</span>" for k, ok in mods)
    return (f"<div class='tl-section' id='tl-how'><div class='tl-wrap'><h2>{_e(t['how_title'])}</h2>"
            f"<div class='tl-steps'>{steps}</div><div class='tl-status'><span class='t'>{_e(t['status_title'])}:</span>{chips}</div>"
            f"</div></div>")


def about_html(lc):
    t = T[lc]
    return (f"<div class='tl-section' id='tl-about'><div class='tl-wrap'><h2>{_e(t['about_title'])}</h2>"
            f"<div class='tl-about'>{_e(t['about_text'])}</div></div></div>"
            f"<div class='tl-footer'><div class='tl-wrap'><span>{_e(t['footer'])}</span><span>© 2026 TruthLens AI</span></div></div>")


# ---------------------------------------------------------------- result
def empty_html(lc, key="placeholder"):
    return f"<div class='tl-empty'><div class='ic'>🔍</div>{_e(T[lc][key])}</div>"


def loading_html(lang):
    return f"<div class='tl-load'><div class='tl-spin'></div>{_e(T[LANGS.get(lang, 'en')]['checking'])}</div>"


LAST: dict = {}  # input key -> (result, language its explanation was written in)


def _key(text, image, video, post_date):
    return ((text or "").strip(), str(image), str(video), (post_date or "").strip())


def result_html(r, lc) -> str:
    t = T[lc]
    v = r.verdict if r.verdict in VCOLOR else "Insufficient Evidence"
    col, bg, icon = VCOLOR[v]
    label, meaning = t["verdict"][v]
    pct = max(0, min(100, round(r.confidence * 100)))
    out = [f"<div class='tl-verdict' style='background:{bg};border-color:{col}55'>"
           f"<div class='tl-vic' style='background:{col}'>{icon}</div><div style='flex:1'>"
           f"<div class='tl-vlabel' style='color:{col}'>{_e(label)}</div><div class='tl-vmean'>{_e(meaning)}</div>"
           # a confidence bar is meaningless when the system abstains, so it is shown only for real verdicts
           + ("" if v == "Insufficient Evidence" else
              f"<div class='tl-conf'>{_e(t['conf'])} <div class='tl-bar'><div style='width:{pct}%;background:{col}'></div></div>"
              f"<b style='color:{col}'>{pct}%</b></div>")
           + "</div></div>"]

    parts = getattr(r, "_parts", None)
    if parts:
        rows = []
        for ptxt, pr in parts:
            pv = pr.verdict if pr.verdict in VCOLOR else "Insufficient Evidence"
            pcol = VCOLOR[pv][0]
            why_p = ""
            pm = pr.scores.extra.get("matched_factcheck")
            if pm:
                why_p = f"{pm.get('source')} · {t['rating'][rating_category(pm.get('rating'))]}"
            elif pr.scores.extra.get("web_sources"):
                srcs = list(dict.fromkeys(e.source for e in pr.evidence if e.origin == "web" and e.source))[:2]
                why_p = ", ".join(srcs)
            rows.append(f"<div style='display:flex;gap:10px;align-items:flex-start;padding:8px 0;border-bottom:1px solid #2a2a2a'>"
                        f"<span class='tl-pill' style='background:{pcol};flex:0 0 auto'>{_e(t['verdict'][pv][0])}</span>"
                        f"<div><div style='color:#fff'>{_e(ptxt)}</div>"
                        f"<div class='tl-evnote' style='margin:2px 0 0'>{_e(why_p)}</div></div></div>")
        a, n = getattr(r, "_parts_score", (0, 0))
        score = (f"<div style='margin-top:8px;color:#fff;font-weight:600'>{_e(t['parts_score'].format(a=a, n=n, p=round(100 * a / n)))}</div>"
                 if n else "")
        out.append(f"<div class='tl-sec'><h4>🧩 {_e(t['parts_title'])}</h4><div class='tl-match'>{''.join(rows)}{score}</div></div>")

    ai = r.scores.ai_generated_prob
    has_text = bool(r.context and (r.context.claim or "").strip())
    if ai is not None:
        ap = round(100 * ai)
        if ai >= 0.7:
            acol, akey, ilbl, ikey = "#e50914", "ai_high", "img_fake", "fake"
        elif ai >= 0.4:
            acol, akey, ilbl, ikey = "#f59e0b", "ai_mid", "img_unsure", "unsure"
        else:
            acol, akey, ilbl, ikey = "#22c55e", "ai_low", "img_real", "real"
        ocr = r.scores.extra.get("ocr_text")
        if ocr:  # a screenshot: its headline was fact-checked; the AI-photo detector does not apply to screenshots
            out.append(f"<div class='tl-sec'><div class='tl-match' style='border-left:3px solid {col}'>"
                       f"<div>📰 {_e(t['ocr_used'])}: <b>“{_e(ocr)}”</b></div>"
                       f"<div style='margin-top:6px'>📝 {_e(t['text_news'])}: <b style='color:{col}'>{_e(label)}</b></div>"
                       f"<div style='margin-top:4px;color:#9a9a9a'>📷 {_e(t['image_lbl'])}: {_e(t['img_screenshot'])}</div>"
                       f"<div style='margin-top:8px;color:#fff;font-weight:600'>{_e(t['sum_shot'].format(t=label))}</div></div></div>")
        elif has_text:
            # two-stage result: 1) the text news decides the verdict, 2) the attached image is reported separately
            text_fake = v == "Contradicted"
            if text_fake:
                summary, irow = t["sum_fake"], f"<span style='color:#9a9a9a'>{_e(t['img_skipped'])}</span>"
            else:
                irow = f"<b style='color:{acol}'>{_e(t[ilbl])}</b> <span style='color:#9a9a9a'>({_e(t['ai_line'].format(p=ap))})</span>"
                if v == "Supported":
                    summary = t[{"fake": "sum_real_fake", "real": "sum_real_real", "unsure": "sum_real_unsure"}[ikey]]
                else:
                    summary = t["sum_other"].format(t=label, i=t[ilbl])
            out.append(f"<div class='tl-sec'><div class='tl-match' style='border-left:3px solid {col}'>"
                       f"<div>📝 {_e(t['text_news'])}: <b style='color:{col}'>{_e(label)}</b></div>"
                       f"<div style='margin-top:4px'>📷 {_e(t['image_lbl'])}: {irow}</div>"
                       f"<div style='margin-top:8px;color:#fff;font-weight:600'>{_e(summary)}</div>"
                       + ("" if text_fake else f"<div class='tl-evnote' style='margin:6px 0 0'>{_e(t['ai_note'])}</div>")
                       + "</div></div>")
        else:  # photo only: show the photo analysis panel
            out.append(f"<div class='tl-sec'><h4>📷 {_e(t['photo_title'])}</h4><div class='tl-match'>"
                       f"<div style='display:flex;align-items:center;gap:10px'><span style='flex:0 0 auto'>{_e(t['ai_line'].format(p=ap))}</span>"
                       f"<div class='tl-bar'><div style='width:{ap}%;background:{acol}'></div></div></div>"
                       f"<div style='margin-top:6px;color:#fff'>{_e(t[akey])}</div>"
                       f"<div class='tl-evnote' style='margin:6px 0 0'>{_e(t['ai_note'])}</div></div></div>")

    m = r.scores.extra.get("matched_factcheck")
    if m:
        cat = rating_category(m.get("rating"))
        mparts = [f"{_e(t['match_by'])}: <b>{_e(m.get('source'))}</b>",
                 f"<span class='tl-pill' style='background:{RCOLOR[cat]}'>{_e(t['rating'][cat])}</span>"]
        if m.get("date"):
            mparts.append(f"{_e(t['on'])}: {_e(m.get('date'))}")
        if isinstance(m.get("similarity"), (int, float)):
            mparts.append(f"{_e(t['similarity'])}: {round(100 * m['similarity'])}%")
        out.append(f"<div class='tl-sec'><h4>📌 {_e(t['match'])}</h4><div class='tl-match'>{' &nbsp;·&nbsp; '.join(mparts)}</div></div>")

    from truthlens.explain.explainer import TEMPLATES

    # the stored explanation is in the language of the run; after a language switch use the same-meaning template
    why = r.explanation if getattr(r, "_lc", lc) == lc else TEMPLATES.get(lc, TEMPLATES["en"]).get(r.verdict, "")
    why = (why or "").split(" Signals:")[0]  # internal rule names are not user-facing
    if parts:
        why = meaning
    elif ai is not None and ai >= 0.7 and r.verdict == "Contradicted" and r.scores.extra.get("media_decided"):
        why = t["ai_high"] + " " + t["ai_line"].format(p=round(100 * ai)) + "."
    elif m and isinstance(m.get("similarity"), (int, float)):
        # say exactly which fact-check decided the verdict, in the selected language
        why = t["fc_inv" if r.scores.extra.get("factcheck_inverted") else "fc_expl"].format(src=m.get("source") or "—", date=m.get("date") or "—",
                                  rating=t["rating"][rating_category(m.get("rating"))], sim=round(100 * m["similarity"]))
    elif r.scores.extra.get("web_sources"):
        srcs = list(dict.fromkeys(e.source for e in r.evidence if e.origin == "web" and e.source))[:3]
        why = t["web_expl"].format(n=r.scores.extra["web_sources"], src=", ".join(srcs) or "—") + " " + meaning
        sp = r.scores.extra.get("spouse_rule")
        if sp:
            names = ", ".join(n.title() if n.isascii() else n for n in list(sp.get("found", {}))[:2])
            key = "spouse_never" if sp.get("never_married") and not names else ("spouse_yes" if sp["verdict"] == "SUPPORTS" else "spouse_no")
            why += " " + t[key].format(found=names or "—", claimed=sp.get("claimed", "").title() if sp.get("claimed", "").isascii() else sp.get("claimed", ""))
    if ai is not None and not has_text and not r.scores.extra.get("ocr_text"):
        why = t["no_text"] + " " + (why or "")
    if why:
        out.append(f"<div class='tl-sec'><h4>💬 {_e(t['why'])}</h4><div class='tl-why'>{_e(why)}</div></div>")

    if r.context and has_text:
        lang = t["lang_names"].get(r.context.language, t["lang_names"]["unk"])
        claim = r.context.claim or ""
        out.append(f"<div class='tl-meta'><span>{_e(t['detected'])}: <b>{_e(lang)}</b></span>"
                   f"<span>{_e(t['claim'])}: “{_e(claim[:150])}{'…' if len(claim) > 150 else ''}”</span></div>")

    out.append(f"<div class='tl-sec'><h4>📄 {_e(t['evidence'])}</h4>")
    if not r.evidence:
        out.append(f"<div class='tl-empty' style='padding:20px'>{_e(t['noev'])}</div>")
    else:
        out.append(f"<div class='tl-evnote'>{_e(t['ev_note'])}</div>")
        for i, e in enumerate(r.evidence[:6]):
            chips = []
            if e.rating:
                cat = rating_category(e.rating)
                chips.append(f"<span class='tl-pill' style='background:{RCOLOR[cat]}'>{_e(t['rating'][cat])}</span>")
            chips.append(f"<span class='tl-chip'>📅 {_e(e.date or t['date_unknown'])}</span>")
            chips.append(f"<span class='tl-chip'>{_e(t['origin'].get(e.origin, t['origin']['web']))}</span>")
            sim = (e.meta or {}).get("cosine")
            if isinstance(sim, (int, float)):
                chips.append(f"<span class='tl-chip'>{_e(t['similarity'])}: {round(100 * sim)}%</span>")
            link = (f"<div style='margin-top:6px'><a href='{_e(e.url)}' target='_blank' rel='noopener'>{_e(t['open_source'])} ↗</a></div>"
                    if e.url else "")
            body = _e(e.text[:380]) + ("…" if len(e.text) > 380 else "")
            out.append(f"<div class='tl-ev{' cited' if i in r.cited_evidence else ''}'><div class='tl-evh'>"
                       f"<b>{_e(e.source or t['origin'].get(e.origin, ''))}</b>{''.join(chips)}</div>"
                       f"<div class='tl-evb'>{body}</div>{link}</div>")
    out.append("</div>")

    s, rows = r.scores, []
    for k, name in t["score_names"].items():
        val = getattr(s, k, None)
        if k == "n_evidence":
            rows.append(f"<tr><td>{_e(name)}</td><td>{s.n_evidence}</td></tr>")
        elif isinstance(val, (int, float)):
            rows.append(f"<tr><td>{_e(name)}</td><td>{round(100 * val)}%</td></tr>")
    out.append(f"<details class='tl-det'><summary>{_e(t['scores'])}</summary><table class='tl-table'>{''.join(rows)}</table></details>")
    return "".join(out)


def _rescore_with_shared_evidence(parts, subs):
    """Each part is judged against the web evidence found for *all* parts: e.g. the evidence for
    "Modi is married" names his wife, which is exactly what is needed to judge "Modi's wife is X"."""
    from truthlens.fusion.rules import rule_fusion

    p = pipe()
    nli = p._nli()
    pool, seen = [], set()
    for r in subs:
        for e in r.evidence:
            if e.origin == "web" and e.url not in seen:
                seen.add(e.url)
                pool.append(e)
    if nli is None or len(pool) < 2 or not (p.retriever and p.retriever.dense):
        return
    D = p.retriever.dense.encode([e.text for e in pool], "passage")
    for ptxt, r in zip(parts, subs):
        if r.scores.extra.get("matched_factcheck"):
            continue  # a stored fact-check already decided this part
        q = p.retriever.dense.encode([ptxt], "query")[0]
        order = sorted(range(len(pool)), key=lambda i: -float(D[i] @ q))[:8]
        from truthlens.text.nli import passage_weight

        sc = nli.score(ptxt, [pool[i].text for i in order], [passage_weight(pool[i].url or pool[i].source) for i in order])
        r.scores.support_prob, r.scores.refute_prob, r.scores.nei_prob = sc["SUPPORTS"], sc["REFUTES"], sc["NOT_ENOUGH_INFO"]
        r.scores.extra["web_sources"] = len(order)
        r.verdict, r.confidence, _ = rule_fusion(r.scores, p.cfg.get("rule_thresholds"))
        r.evidence = [pool[i] for i in order]


def combine_parts(parts, subs):
    """Overall verdict for a compound claim from the verdicts of its parts."""
    import copy

    def kind(r):
        return "true" if r.verdict == "Supported" else ("false" if r.verdict in ("Contradicted", "Misleading") else "unk")

    _rescore_with_shared_evidence(parts, subs)
    k = [kind(r) for r in subs]
    a, f = k.count("true"), k.count("false")
    if a and f:
        verdict = "Partly True"
    elif f:
        verdict = "Contradicted"
    elif a and a == len(k):
        verdict = "Supported"
    else:
        verdict = "Insufficient Evidence"
    base = copy.copy(subs[0])
    base.verdict = verdict
    base.confidence = float(sum(r.confidence for r in subs) / len(subs))
    seen, ev = set(), []
    for r in subs:  # evidence of all parts, most relevant first
        for e in r.evidence[:3]:
            if (e.url or e.text[:80]) not in seen:
                seen.add(e.url or e.text[:80])
                ev.append(e)
    base.evidence, base.cited_evidence = ev, []
    base.scores = copy.copy(subs[0].scores)
    base.scores.extra = {k2: v for k2, v in subs[0].scores.extra.items() if k2 not in ("matched_factcheck", "web_sources")}
    base.context = copy.copy(subs[0].context)
    if base.context:
        base.context.claim = " | ".join(parts)
    base._parts = list(zip(parts, subs))
    base._parts_score = (a, a + f)
    return base


def run(text, image, video, post_date, lang):
    """Generator: shows each stage (fact-check search -> web search -> reading sources) with a timer."""
    import threading
    import time

    lc = LANGS.get(lang, "en")
    t = T[lc]
    if not (text or "").strip() and image is None and video is None:
        yield empty_html(lc, "empty")
        return
    state = {"step": "kb", "res": None, "err": None}

    def work():
        try:
            kw = dict(image=image, video=video, post_date=(post_date or "").strip() or None, explain_lang=lc)
            parts = split_claim(text) if (text or "").strip() else []
            r = None
            if len(parts) > 1:
                # compound claim: if a stored fact-check matches the whole claim use it, otherwise check every part
                r0 = pipe().verify(text, web=False, progress=lambda st: state.update(step=st), **kw)
                if r0.scores.extra.get("matched_factcheck"):
                    r = r0
                else:
                    subs = []
                    for i, ptxt in enumerate(parts, 1):
                        state.update(step="part", part=(i, len(parts)))
                        subs.append(pipe().verify(ptxt, **kw))
                    r = combine_parts(parts, subs)
            if r is None:
                r = pipe().verify(text or "", progress=lambda st: state.update(step=st), **kw)
            r._lc = lc
            LAST.clear()
            LAST[_key(text, image, video, post_date)] = r
            state["res"] = r
        except Exception as e:  # never leave the page spinning
            state["err"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    t0 = time.time()
    while th.is_alive():
        msg = (t["step_part"].format(i=state["part"][0], n=state["part"][1]) if state["step"] == "part"
               else t.get("step_" + state["step"], t["checking"]))
        yield (f"<div class='tl-load'><div class='tl-spin'></div><div style='flex:1'>{_e(msg)}</div>"
               f"<span style='opacity:.6;font-variant-numeric:tabular-nums'>{_e(t['secs'].format(s=int(time.time() - t0)))}</span></div>")
        th.join(0.5)
    if state["err"] is not None:
        print("[TruthLens] error:", repr(state["err"]), flush=True)
        yield empty_html(lc, "empty")
        return
    yield result_html(state["res"], lc)


# ---------------------------------------------------------------- page
def build():
    import gradio as gr

    p = pipe()
    lc0, t0 = "en", T["en"]
    with gr.Blocks(title="TruthLens AI") as demo:
        gr.HTML("<div class='tl-strip'></div>", padding=False)
        with gr.Row(elem_id="tl-top", equal_height=True):
            nav = gr.HTML(nav_html(lc0), elem_id="tl-navhtml", padding=False)
            lang = gr.Dropdown(list(LANGS), value="English", label=t0["lang_label"], elem_id="tl-lang",
                               scale=0, min_width=180, interactive=True)
        hero = gr.HTML(hero_html(lc0), padding=False)
        with gr.Row(elem_id="tl-main", equal_height=False):
            with gr.Column(scale=5, elem_classes="tl-card"):
                in_head = gr.HTML(head_html(t0["input_title"]), padding=False)
                text = gr.Textbox(label=t0["text_label"], placeholder=t0["text_ph"], lines=5, max_lines=12)
                post_date = gr.Textbox(label=t0["date_label"], placeholder=t0["date_ph"], max_lines=1)
                media_head = gr.HTML(head_html(t0["media_title"]), padding=False)
                with gr.Tabs():
                    with gr.Tab(t0["tab_img"]) as img_tab:
                        image = gr.Image(type="filepath", sources=["upload"], show_label=False, height=170, elem_classes="tl-up")
                        img_hint = gr.HTML(f"<div class='tl-hint'>{_e(t0['img_hint'])}</div>", padding=False)
                    with gr.Tab(t0["tab_vid"]) as vid_tab:
                        video = gr.Video(sources=["upload"], show_label=False, height=170, elem_classes="tl-up")
                        vid_hint = gr.HTML(f"<div class='tl-hint'>{_e(t0['vid_hint'])}</div>", padding=False)
                note = gr.HTML(media_note_html(lc0, p), padding=False)
                with gr.Row():
                    clear = gr.Button(t0["clear"], variant="secondary", scale=1, elem_id="tl-clear")
                    btn = gr.Button(t0["verify"], variant="primary", scale=3, elem_id="tl-verify")
                ex_head = gr.HTML(head_html(t0["examples"]), padding=False)
                ex_btns = [gr.Button(x, elem_classes="tl-exbtn", size="sm") for x in t0["ex"]]
            with gr.Column(scale=6, elem_classes="tl-card"):
                res_head = gr.HTML(head_html(t0["result_title"]), padding=False)
                result = gr.HTML(empty_html(lc0), padding=False)
        how = gr.HTML(how_html(lc0, p), padding=False)
        about = gr.HTML(about_html(lc0), padding=False)

        inputs = [text, image, video, post_date, lang]

        def switch(l, txt, img, vid, dt):
            lc = LANGS.get(l, "en")
            t = T[lc]
            other_examples = {x for k, d in T.items() if k != lc for x in d["ex"]}
            if (txt or "").strip() in other_examples:  # an example from another language -> don't mix, start fresh
                txt = ""
            has_input = bool((txt or "").strip()) or img is not None or vid is not None
            prev = LAST.get(_key(txt, img, vid, dt)) if has_input else None
            res = result_html(prev, lc) if prev is not None else empty_html(lc)  # instant: no re-run on a language switch
            return [nav_html(lc), gr.update(label=t["lang_label"]), hero_html(lc), head_html(t["input_title"]),
                    gr.update(value=txt, label=t["text_label"], placeholder=t["text_ph"]),
                    gr.update(label=t["date_label"], placeholder=t["date_ph"]), head_html(t["media_title"]),
                    gr.update(label=t["tab_img"]), gr.update(label=t["tab_vid"]),
                    f"<div class='tl-hint'>{_e(t['img_hint'])}</div>", f"<div class='tl-hint'>{_e(t['vid_hint'])}</div>",
                    media_note_html(lc, p), gr.update(value=t["clear"]), gr.update(value=t["verify"]),
                    head_html(t["examples"]), *[gr.update(value=x) for x in t["ex"]],
                    head_html(t["result_title"]), res, how_html(lc, p), about_html(lc)]

        lang.change(switch, [lang, text, image, video, post_date],
                    [nav, lang, hero, in_head, text, post_date, media_head, img_tab, vid_tab, img_hint, vid_hint, note,
                     clear, btn, ex_head, *ex_btns, res_head, result, how, about], show_progress="hidden")

        for go in (btn.click, text.submit):
            go(loading_html, lang, result, show_progress="hidden").then(run, inputs, result, show_progress="hidden")
        for b in ex_btns:
            b.click(lambda v: v, b, text, show_progress="hidden").then(
                loading_html, lang, result, show_progress="hidden").then(run, inputs, result, show_progress="hidden")
        clear.click(lambda l: ("", None, None, "", empty_html(LANGS.get(l, "en"))), lang,
                    [text, image, video, post_date, result], show_progress="hidden")
    return demo


def free_port(start: int) -> int:
    """If the port is busy (e.g. an old TruthLens window is still open), use the next free one."""
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            if sk.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--config", default=None, help="e.g. configs/demo.yaml")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.config:
        CONFIG = ROOT / a.config
    print("Loading TruthLens models (first start downloads ~0.5 GB, please wait)...")
    pp = pipe()
    if pp.cfg.get("use_web_search") and pp.cfg.get("nli_model"):
        print("Loading the web-evidence reader (first start downloads ~0.6 GB)...")
        pp._nli()
    print("Warming up (one-time)...")
    try:
        import langid

        langid.classify("warm up")  # langid unpacks its model on the first call (~3 s)
    except ImportError:
        pass
    if pp.retriever is not None and pp.retriever.dense is not None:
        pp.retriever.dense.encode(["warm up"], "query")
    if pp.verifier is not None:
        pp.verifier.verify("warm up", ["warm up"])
    if pp._nli() is not None:
        pp._nli().score("warm up", ["warm up"])
    if pp.cfg.get("ocr"):
        try:
            from truthlens.image.ocr import reader

            reader()  # first start downloads the OCR models (~100 MB)
        except Exception as e:
            print("OCR not available (screenshots will not be read):", e)
    if pp.aigen is not None:
        from PIL import Image

        pp.aigen.predict(Image.new("RGB", (224, 224), (120, 120, 120)))
    print("Ready. Modules not loaded:", list(pp.warnings_init) or "none")
    import gradio as gr

    port = free_port(a.port)
    if port != a.port:
        print(f"Port {a.port} is busy (another TruthLens window is open?) -> using http://127.0.0.1:{port}")
    print(f"Open http://127.0.0.1:{port} in your browser.")
    build().launch(share=a.share, server_port=port, inbrowser=not a.no_browser, css=CSS, head=HEAD,
                   theme=gr.themes.Base(primary_hue="red", neutral_hue="neutral"))
