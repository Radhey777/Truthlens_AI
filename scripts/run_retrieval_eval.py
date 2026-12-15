#!/usr/bin/env python
"""Retrieval evaluation: BM25 vs dense vs hybrid (RRF) [+ optional re-ranker].

X-FACT has no gold evidence, so we use a documented PROXY task ("snippet re-identification"):
  pool  = de-duplicated union of all evidence snippets in the split
  query = the claim text
  gold  = the snippets Google returned for that claim in X-FACT
This measures how well each retriever recovers search-engine evidence for a claim from a
multilingual pool; it is not a measure of evidence *correctness*. When IndicClaimBuster is
available, the same script evaluates against its gold evidence (--dataset icb) and those are
the numbers to use in the paper.

  python scripts/run_retrieval_eval.py --config configs/retrieval_xfact.yaml
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truthlens.retrieval import BM25Index, DenseIndex, retrieval_metrics, rrf  # noqa: E402
from truthlens.utils import LOG, REPO_ROOT, RESULTS, RunLogger, load_config, path, save_json, set_seed  # noqa: E402


def build_xfact(cfg):
    from truthlens.data import xfact

    df = xfact.load_split(cfg["split"], cfg.get("including_en", True))
    text2id, docs, doc_fc, queries, gold, langs = {}, [], [], [], [], []
    for _, r in df.iterrows():
        g = set()
        for e in xfact.evidence_list(r):
            key = unicodedata.normalize("NFKC", e["text"]).strip().casefold()
            if key not in text2id:
                text2id[key] = len(docs)
                docs.append(e["text"])
                doc_fc.append(xfact.is_factcheck_url(e["url"]))
            g.add(text2id[key])
        if g:
            queries.append(r["claim"])
            gold.append(g)
            langs.append(r["language"])
    return docs, np.array(doc_fc), queries, gold, langs


def build_icb(cfg):
    from truthlens.data import indicclaimbuster as icb

    pool = icb.load_evidence_pool()
    id2idx = {d: i for i, d in enumerate(pool.doc_id)}
    docs = pool.text.tolist()
    queries, gold, langs = [], [], []
    for l in icb.TEST_LANGS:
        te = icb.load_test(l)
        for _, r in te.iterrows():
            ids = {id2idx[x.strip()] for x in str(r.evidence_id).split(",") if x.strip() in id2idx}
            if ids:
                queries.append(r.claim); gold.append(ids); langs.append(icb.TEST_LANGS[l])
    return docs, np.zeros(len(docs), bool), queries, gold, langs


def evaluate(rank_ids: list[list[int]], gold, langs, ks):
    m = {"all": retrieval_metrics([[str(i) for i in r] for r in rank_ids], [{str(g) for g in gs} for gs in gold], ks)}
    for l in sorted(set(langs)):
        idx = [i for i, x in enumerate(langs) if x == l]
        if len(idx) >= 30:
            m[l] = retrieval_metrics([[str(i) for i in rank_ids[j]] for j in idx], [{str(g) for g in gold[j]} for j in idx], ks)
    return m


def run(docs, queries, gold, langs, cfg, tag, dense_emb_cache=None, keep_mask=None):
    ks = cfg["ks"]
    K = max(ks)
    cand = cfg.get("candidates", 100)
    results = {}
    sub = np.arange(len(docs)) if keep_mask is None else np.where(keep_mask)[0]
    sub_docs = [docs[i] for i in sub]
    sub_gold = [{int(np.searchsorted(sub, g)) for g in gs if keep_mask is None or keep_mask[g]} for gs in gold]
    keep_q = [i for i, g in enumerate(sub_gold) if g]
    q = [queries[i] for i in keep_q]
    gq = [sub_gold[i] for i in keep_q]
    lq = [langs[i] for i in keep_q]
    LOG.info("[%s] pool=%d queries=%d", tag, len(sub_docs), len(q))

    bm = BM25Index().fit(sub_docs)
    bm_ranks = [bm.search(x, max(K, cand))[0].tolist() for x in q]
    results["bm25"] = evaluate([r[:K] for r in bm_ranks], gq, lq, ks)
    LOG.info("[%s] bm25 %s", tag, {k: round(v, 4) for k, v in results["bm25"]["all"].items() if k in ("hit@10", "recall@10", "mrr")})

    for model in cfg.get("dense_models", []):
        dn = DenseIndex(model)
        emb = dense_emb_cache.get(model) if dense_emb_cache else None
        if emb is None:
            cache = path("cache", "emb", f"{cfg['dataset']}_{cfg['split']}_{model.replace('/', '_')}.npy")
            if cache.exists():
                emb = np.load(cache)
            else:
                emb = dn.encode(docs, "passage", show_progress=True)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, emb)
            if dense_emb_cache is not None:
                dense_emb_cache[model] = emb
        dn.fit(sub_docs, emb=emb[sub])
        ids, _ = dn.search_batch(q, max(K, cand))
        dn_ranks = ids.tolist()
        short = model.split("/")[-1]
        results[f"dense:{short}"] = evaluate([r[:K] for r in dn_ranks], gq, lq, ks)
        fused = []
        for a, b in zip(bm_ranks, dn_ranks):
            f = rrf([np.array(a[:cand]), np.array(b[:cand])], cfg.get("rrf_k", 60))
            fused.append(sorted(f, key=f.get, reverse=True)[:K])
        results[f"hybrid:bm25+{short}"] = evaluate(fused, gq, lq, ks)
        for name in (f"dense:{short}", f"hybrid:bm25+{short}"):
            LOG.info("[%s] %s %s", tag, name, {k: round(v, 4) for k, v in results[name]["all"].items() if k in ("hit@10", "recall@10", "mrr")})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/retrieval_xfact.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--max_queries", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.dataset:
        cfg["dataset"] = a.dataset
    set_seed(cfg.get("seed", 42))
    log = RunLogger(f"retrieval_{cfg['dataset']}_{cfg['split']}", cfg)
    docs, doc_fc, queries, gold, langs = (build_icb if cfg["dataset"] == "icb" else build_xfact)(cfg)
    if a.max_queries:
        queries, gold, langs = queries[: a.max_queries], gold[: a.max_queries], langs[: a.max_queries]
    out = {"task": "snippet re-identification (proxy)" if cfg["dataset"] == "xfact" else "gold evidence retrieval",
           "pool_size": len(docs), "n_queries": len(queries), "share_pool_from_factcheck_domains": float(doc_fc.mean())}
    emb_cache = {}
    out["full_pool"] = run(docs, queries, gold, langs, cfg, "full", emb_cache)
    if cfg["dataset"] == "xfact":
        out["no_factcheck_snippets"] = run(docs, queries, gold, langs, cfg, "no-fc", emb_cache, keep_mask=~doc_fc)
    dst = RESULTS / "metrics" / f"retrieval_{cfg['dataset']}_{cfg['split']}.json"
    save_json(out, dst)
    log.finish({"file": str(dst)})
    print("saved", dst)


if __name__ == "__main__":
    main()
