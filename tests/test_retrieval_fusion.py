import numpy as np

from truthlens.fusion.calibration import fit_temperature
from truthlens.fusion.features import FEATURE_NAMES, drop_groups, to_vector
from truthlens.fusion.learned import LearnedFusion
from truthlens.fusion.rules import rule_fusion
from truthlens.retrieval import BM25Index, retrieval_metrics, rrf, tokenize
from truthlens.retrieval.live import rating_to_score
from truthlens.schemas import ModuleScores


def test_tokenize_devanagari():
    assert tokenize("दिल्ली में बाढ़ 2020") == ["दिल्ली", "में", "बाढ़", "2020"]


def test_bm25_and_rrf():
    docs = ["flood in assam 2020", "cricket match in mumbai", "earthquake in delhi"]
    idx, _ = BM25Index().fit(docs).search("assam flood", 3)
    assert idx[0] == 0
    f = rrf([np.array([0, 1, 2]), np.array([2, 0, 1])])
    assert max(f, key=f.get) == 0


def test_retrieval_metrics():
    m = retrieval_metrics([["a", "b", "c"], ["x", "y", "z"]], [{"b"}, {"q"}], ks=(1, 2))
    assert m["hit@1"] == 0.0 and m["hit@2"] == 0.5 and abs(m["mrr"] - 0.25) < 1e-9


def test_rating():
    assert rating_to_score("False") == 1.0 and rating_to_score("True") == 0.0 and rating_to_score("Missing context") == 0.7


def test_rules():
    assert rule_fusion(ModuleScores(ai_generated_prob=0.95))[0] == "Contradicted"
    assert rule_fusion(ModuleScores(ai_generated_prob=0.05, date_mismatch=1.0, n_evidence=3))[0] == "Misleading"
    assert rule_fusion(ModuleScores(n_evidence=0))[0] == "Insufficient Evidence"
    assert rule_fusion(ModuleScores(n_evidence=4, support_prob=0.9, source_reliability=0.9))[0] == "Supported"


def test_features_and_ablation():
    s = ModuleScores(ai_generated_prob=0.9, date_mismatch=1.0, n_evidence=3, support_prob=0.2)
    v = to_vector(s)
    assert len(v) == len(FEATURE_NAMES)
    s2 = drop_groups(s, {"rag", "forensic"})
    assert s2.ai_generated_prob is None and s2.date_mismatch is None and s2.n_evidence == 0 and s.date_mismatch == 1.0


def test_temperature_recovers_scale():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 3, 3000)
    true_logits = rng.randn(3000, 3)
    true_logits[np.arange(3000), y] += 1.5
    T = fit_temperature(true_logits * 3.0, y)  # over-confident by 3x
    assert 2.0 < T < 4.5


def test_learned_fusion_runs():
    rng = np.random.RandomState(0)
    X = rng.randn(400, len(FEATURE_NAMES)).astype("float32")
    y = (X[:, 0] > 0).astype(int) + 2 * (X[:, 5] > 1)
    lf = LearnedFusion().fit(X[:300], y[:300])
    lf.calibrate(X[300:], y[300:])
    lf.tune_abstention(X[300:], y[300:])
    assert lf.predict(X[:5]).shape == (5,)


def test_relevance_gate_drops_unrelated_docs():
    from truthlens.retrieval import Doc, HybridRetriever

    docs = [Doc("a", "Air India Express flight caught fire in Muscat Oman September 2022", {}),
            Doc("b", "Cricket world cup final played in Ahmedabad 2023", {}),
            Doc("c", "Earthquake videos from Japan 2021 shared as Delhi quake", {})]
    r = HybridRetriever(use_dense=False).build(docs)
    hits = [d.doc_id for d, _ in r.search("Air India flight fire photo", k=3)]
    assert hits == ["a"]
    assert r.search("photo from 2023", k=3) == []  # a shared year alone is not relevance
