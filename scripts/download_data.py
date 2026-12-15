#!/usr/bin/env python
"""Download / place datasets under $TRUTHLENS_DATA/raw. Idempotent: re-running skips what exists.

  python scripts/download_data.py xfact
  python scripts/download_data.py 5pils              # annotations + images (repo script, rate-limited)
  python scripts/download_data.py 5pils_evidence     # scrape text of reverse-image-search evidence URLs
  python scripts/download_data.py genimage --generators stable_diffusion_v_1_4 Midjourney ADM
  python scripts/download_data.py icb                # needs ICB_ZIP_PASSWORD from the authors
  python scripts/download_data.py check              # report what is present

Access-controlled data (IndicClaimBuster password, Celeb-DF v2 form, Chameleon email) is
NEVER bypassed: the script only checks for files you placed after obtaining access.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.utils import LOG, get_secret, load_json, path, save_json  # noqa: E402

RAW = path("raw", mkdir=True)

KAGGLE_GENIMAGE = {
    "stable_diffusion_v_1_4": ["vtphatt2/genimage-stable-diffusion-v1-4"],
    "stable_diffusion_v_1_5": ["vtphatt2/genimage-stable-diffusion-v1-5"],
    "Midjourney": ["vtphatt2/genimage-midjourney-part-1", "vtphatt2/genimage-midjourney-part-2", "vtphatt2/genimage-midjourney-part-3"],
    "ADM": ["vtphatt2/genimage-adm"],
    "BigGAN": ["vtphatt2/genimage-biggan"],
    "glide": ["vtphatt2/genimage-glide"],
    "VQDM": ["vtphatt2/genimage-vqdm"],
    "wukong": ["vtphatt2/genimage-wukong"],
}


def sh(cmd, cwd=None):
    LOG.info("$ %s", cmd if isinstance(cmd, str) else " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True, shell=isinstance(cmd, str))


def git_clone(url, dest):
    if (dest / ".git").exists() or dest.exists() and any(dest.iterdir()):
        LOG.info("exists: %s", dest)
        return
    sh(["git", "clone", "--depth", "1", url, str(dest)])


def xfact(_):
    git_clone("https://github.com/utahnlp/x-fact.git", RAW / "x-fact")


def fivepils(args):
    d = RAW / "5pils"
    git_clone("https://github.com/UKPLab/5pils.git", d)
    if args.annotations_only:
        return
    n_img = len(list((d / "dataset" / "processed_img").glob("*"))) if (d / "dataset" / "processed_img").exists() else 0
    if n_img >= 1600:
        LOG.info("5Pils images present (%d)", n_img)
        return
    # The repo script scrapes FC articles + images politely (sleep between requests).
    sh([sys.executable, "scripts/build_dataset_from_url.py", "--sleep", str(args.sleep)], cwd=d)


def fivepils_evidence(args):
    """Fetch and extract main text + publication date of each RIS evidence URL (trafilatura). Resumable."""
    import requests

    try:
        import trafilatura
    except ImportError:
        sh([sys.executable, "-m", "pip", "install", "-q", "trafilatura"])
        import trafilatura

    d = RAW / "5pils"
    urls = sorted({e["raw_url"] for e in load_json(d / "dataset" / "retrieval_results" / "evidence_urls.json")})
    out_p = path("processed", "5pils", "evidence_text.json")
    done = load_json(out_p) if out_p.exists() else {}
    todo = [u for u in urls if u not in done]
    LOG.info("5Pils evidence: %d urls, %d done, %d todo", len(urls), len(done), len(todo))
    headers = {"User-Agent": "Mozilla/5.0 (research; TruthLens academic project)"}

    def fetch(u):
        rec = {"ok": False}
        try:
            r = requests.get(u, headers=headers, timeout=20)
            if r.ok and "html" in r.headers.get("content-type", ""):
                meta = trafilatura.extract_metadata(r.text)
                txt = trafilatura.extract(r.text, include_comments=False, include_tables=False) or ""
                rec = {"ok": bool(txt), "text": txt[:5000], "title": getattr(meta, "title", None) if meta else None,
                       "date": getattr(meta, "date", None) if meta else None,
                       "sitename": getattr(meta, "sitename", None) if meta else None}
            else:
                rec["status"] = r.status_code
        except Exception as e:  # network errors are recorded, not fatal
            rec["error"] = type(e).__name__
        time.sleep(args.sleep_evidence)
        return u, rec

    from concurrent.futures import ThreadPoolExecutor

    todo = todo[: args.max_urls or None]
    with ThreadPoolExecutor(args.workers) as ex:
        for i, (u, rec) in enumerate(ex.map(fetch, todo)):
            done[u] = rec
            if i % 100 == 0:
                save_json(done, out_p)
                LOG.info("evidence %d/%d (ok so far: %d)", i, len(todo), sum(v.get("ok", False) for v in done.values()))
    save_json(done, out_p)
    LOG.info("evidence text ok for %d/%d urls", sum(v.get("ok", False) for v in done.values()), len(done))


def genimage(args):
    if not (get_secret("KAGGLE_USERNAME") and get_secret("KAGGLE_KEY")) and not Path("~/.kaggle/kaggle.json").expanduser().exists():
        sys.exit("Kaggle credentials missing: set KAGGLE_USERNAME / KAGGLE_KEY (Colab Secrets) or ~/.kaggle/kaggle.json")
    os.environ.setdefault("KAGGLE_USERNAME", get_secret("KAGGLE_USERNAME") or "")
    os.environ.setdefault("KAGGLE_KEY", get_secret("KAGGLE_KEY") or "")
    root = RAW / "genimage"
    for g in args.generators:
        dest = root / g
        if dest.exists() and any(dest.rglob("*.png")):
            LOG.info("exists: %s", dest)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for slug in KAGGLE_GENIMAGE[g]:
            sh(["kaggle", "datasets", "download", "-d", slug, "-p", str(dest)])
        zips = sorted(dest.glob("*.zip"))
        parts = sorted(p for p in dest.rglob("*") if p.is_file() and (".z" in p.suffix or "part_a" in p.name))
        if g == "Midjourney" and len(parts) > 1:
            sh(f"cat {' '.join(map(str, parts))} > {dest/'midjourney_full.zip'}")
            zips = [dest / "midjourney_full.zip"]
        for z in zips:
            LOG.info("unzipping %s (this takes a while)", z.name)
            sh(["unzip", "-q", "-o", str(z), "-d", str(dest)])
            if not args.keep_zips:
                z.unlink()
        # GenImage ships nested zips (e.g. imagenet_ai_0419_sdv4.zip) in some mirrors
        for z in dest.rglob("*.zip"):
            sh(["unzip", "-q", "-o", str(z), "-d", str(z.parent)])
            if not args.keep_zips:
                z.unlink()


def icb(args):
    d = RAW / "indicclaimbuster"
    git_clone("https://github.com/pritampal98/indic-claim-buster.git", d / "repo")
    pwd = get_secret("ICB_ZIP_PASSWORD")
    if not pwd:
        LOG.warning("ICB_ZIP_PASSWORD not set. IndicClaimBuster stays unavailable until the authors share the password. "
                    "Text experiments fall back to X-FACT.")
        return
    zips = list((d / "repo").rglob("*.zip"))
    if not zips:
        sys.exit("no zip found in the IndicClaimBuster repo; check the repo layout")
    for z in zips:
        if shutil.which("7z"):
            sh(["7z", "x", f"-p{pwd}", "-y", f"-o{d}", str(z)])
        else:
            import zipfile

            with zipfile.ZipFile(z) as zf:
                zf.extractall(d, pwd=pwd.encode())
    # flatten if extracted into a subfolder
    for f in d.rglob("train.xlsx"):
        if f.parent != d:
            for item in f.parent.iterdir():
                if not (d / item.name).exists():
                    shutil.move(str(item), str(d / item.name))
            break


def check(_):
    status = {
        "x-fact": (RAW / "x-fact" / "data" / "x-fact-including-en" / "train.all.tsv").exists(),
        "5pils_annotations": (RAW / "5pils" / "dataset" / "test.json").exists(),
        "5pils_images": len(list((RAW / "5pils" / "dataset" / "processed_img").glob("*"))) if (RAW / "5pils" / "dataset" / "processed_img").exists() else 0,
        "5pils_evidence_text": path("processed", "5pils", "evidence_text.json").exists(),
        "indicclaimbuster": (RAW / "indicclaimbuster" / "train.xlsx").exists(),
        "genimage": sorted(p.name for p in (RAW / "genimage").glob("*") if p.is_dir()) if (RAW / "genimage").exists() else [],
        "chameleon": (RAW / "chameleon").exists(),
        "celebdf_v2": (RAW / "celeb-df-v2" / "List_of_testing_videos.txt").exists(),
        "sdfvd": any((RAW / "sdfvd").rglob("videos_fake")) if (RAW / "sdfvd").exists() else False,
    }
    for k, v in status.items():
        print(f"{k:22s} {v}")
    save_json(status, path("raw", "STATUS.json"))
    print("\nManual placement (after obtaining access):\n"
          f"  Celeb-DF v2 -> {RAW/'celeb-df-v2'}  (Celeb-real/, YouTube-real/, Celeb-synthesis/, List_of_testing_videos.txt)\n"
          f"  SDFVD       -> {RAW/'sdfvd'}        (any folder containing videos_real/ and videos_fake/)\n"
          f"  Chameleon   -> {RAW/'chameleon'}    (test/0_real, test/1_fake)")
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["xfact", "5pils", "5pils_evidence", "genimage", "icb", "check", "all_public"])
    ap.add_argument("--generators", nargs="+", default=["stable_diffusion_v_1_4"])
    ap.add_argument("--keep_zips", action="store_true")
    ap.add_argument("--annotations_only", action="store_true")
    ap.add_argument("--sleep", type=int, default=2)
    ap.add_argument("--sleep_evidence", type=float, default=0.5)
    ap.add_argument("--max_urls", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fns = {"xfact": xfact, "5pils": fivepils, "5pils_evidence": fivepils_evidence, "genimage": genimage, "icb": icb, "check": check}
    if a.what == "all_public":
        xfact(a); fivepils(a); check(a)
    else:
        fns[a.what](a)
