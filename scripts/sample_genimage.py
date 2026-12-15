#!/usr/bin/env python
"""Download a balanced SUBSET of GenImage file-by-file from the public Kaggle mirror.

Why: each GenImage generator is 40-110 GB on Kaggle (SD v1.4 = 96.6 GB), which does not fit
Colab's disk or a free Drive. The mirror stores individual files, and public Kaggle files can
be fetched one by one, so we list the files (cached), sample deterministically, and download
only the sample (24K images ~ 8 GB for SD v1.4 train).

  python scripts/sample_genimage.py --generator stable_diffusion_v_1_4 --split train --n_per_class 12000
  python scripts/sample_genimage.py --generator stable_diffusion_v_1_4 --split val --n_per_class 3000
  python scripts/sample_genimage.py --generator Midjourney --split val --n_per_class 3000

Alternative with zero download: run notebooks/03_aigen_features_kaggle.ipynb as a Kaggle
Notebook with the dataset attached (/kaggle/input is mounted, free T4).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.utils import LOG, load_json, path, save_json  # noqa: E402

API = "https://www.kaggle.com/api/v1/datasets"
# Kaggle returns 404 to the default python-requests User-Agent; any explicit UA works.
HEADERS = {"User-Agent": "truthlens-research/0.1 (+academic project)"}
SLUGS = {
    "stable_diffusion_v_1_4": "vtphatt2/genimage-stable-diffusion-v1-4",
    "stable_diffusion_v_1_5": "vtphatt2/genimage-stable-diffusion-v1-5",
    "ADM": "vtphatt2/genimage-adm",
    "BigGAN": "vtphatt2/genimage-biggan",
    "glide": "vtphatt2/genimage-glide",
    "VQDM": "vtphatt2/genimage-vqdm",
    "wukong": "vtphatt2/genimage-wukong",
    "validation": "vtphatt2/genimage-validation",  # val split of all 8 generators (incl. Midjourney)
}


def list_files(slug: str, cache: Path, max_pages: int = 100000) -> list[dict]:
    if cache.exists():
        return load_json(cache)
    files, token, page = [], None, 0
    partial = cache.with_suffix(".partial.json")
    if partial.exists():
        st = load_json(partial)
        files, token, page = st["files"], st["token"], st["page"]
    while page < max_pages:
        params = {"pageSize": 200}
        if token:
            params["pageToken"] = token
        for attempt in range(5):
            try:
                r = requests.get(f"{API}/list/{slug}", params=params, headers=HEADERS, timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                LOG.warning("list retry %d: %s", attempt, e)
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("listing failed repeatedly")
        d = r.json()
        files += [{"name": f.get("nameNullable"), "bytes": f.get("totalBytesNullable")} for f in d.get("datasetFiles", [])]
        token = d.get("nextPageToken")
        page += 1
        if page % 100 == 0:
            LOG.info("listed %d files (%d pages)", len(files), page)
            save_json({"files": files, "token": token, "page": page}, partial)
        if not token:
            break
    save_json(files, cache)
    partial.unlink(missing_ok=True)
    return files


def download(slug: str, name: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{API}/download/{slug}/{quote(name, safe='')}"
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(r.content)
            tmp.rename(dest)
            return True
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="stable_diffusion_v_1_4")
    ap.add_argument("--source", default=None, help="Kaggle dataset key in SLUGS (default: the generator's own)")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--n_per_class", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    src = a.source or (a.generator if a.generator in SLUGS else "validation")
    slug = SLUGS[src]
    files = list_files(slug, path("raw", "genimage_lists", f"{src}.json", mkdir=False))
    LOG.info("%s: %d files listed", slug, len(files))
    sel = {"ai": [], "nature": []}
    for f in files:
        parts = f["name"].split("/")
        if a.generator not in parts or a.split not in parts:
            continue
        for cls in ("ai", "nature"):
            if cls in parts[parts.index(a.split) + 1 : parts.index(a.split) + 2]:
                sel[cls].append(f["name"])
    rng = random.Random(a.seed)
    out_root = path("raw", "genimage", a.generator, a.split)
    jobs = []
    for cls, names in sel.items():
        names.sort()
        rng.shuffle(names)
        k = min(a.n_per_class, len(names))
        LOG.info("%s/%s: %d available, sampling %d", a.split, cls, len(names), k)
        for n in names[:k]:
            jobs.append((n, out_root / cls / Path(n).name))
    ok = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(download, slug, n, d) for n, d in jobs]
        for i, f in enumerate(as_completed(futs)):
            ok += f.result()
            if i % 1000 == 0:
                LOG.info("downloaded %d/%d", i, len(jobs))
    save_json({"generator": a.generator, "split": a.split, "requested": len(jobs), "ok": ok, "seed": a.seed,
               "available": {k: len(v) for k, v in sel.items()}}, out_root / "SAMPLE_INFO.json")
    LOG.info("done: %d/%d ok", ok, len(jobs))


if __name__ == "__main__":
    main()
