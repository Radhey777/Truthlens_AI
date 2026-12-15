"""Learned fusion: multinomial logistic regression (or small MLP) over fusion features,
temperature-scaled on a held-out split, with an abstention threshold -> Insufficient Evidence."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .. import VERDICTS
from .calibration import fit_temperature, softmax

ABSTAIN = VERDICTS.index("Insufficient Evidence")


class LearnedFusion:
    def __init__(self, kind: str = "logreg", C: float = 1.0, seed: int = 42):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        clf = (LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed) if kind == "logreg"
               else MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=2000, random_state=seed))
        self.model = make_pipeline(StandardScaler(), clf)
        self.kind = kind
        self.T = 1.0
        self.abstain_threshold = 0.0
        self.classes_ = None

    def fit(self, X, y):
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def logits(self, X):
        return self.model.decision_function(X) if self.kind == "logreg" else np.log(np.clip(self.model.predict_proba(X), 1e-9, 1))

    def calibrate(self, Xv, yv):
        z = self.logits(Xv)
        idx = np.searchsorted(self.classes_, yv)
        self.T = fit_temperature(z, idx)
        return self.T

    def predict_proba(self, X, calibrated: bool = True):
        return softmax(self.logits(X), self.T if calibrated else 1.0)

    def tune_abstention(self, Xv, yv, grid=np.linspace(0.3, 0.9, 25), target: str = "macro_f1"):
        """Choose the confidence threshold below which we output Insufficient Evidence, maximising dev macro-F1."""
        from sklearn.metrics import f1_score

        best, bt = -1, 0.0
        for t in grid:
            pred = self.predict(Xv, threshold=t)
            f = f1_score(yv, pred, average="macro")
            if f > best:
                best, bt = f, float(t)
        self.abstain_threshold = bt
        return bt, best

    def predict(self, X, threshold: float | None = None):
        p = self.predict_proba(X)
        th = self.abstain_threshold if threshold is None else threshold
        pred = self.classes_[p.argmax(1)]
        if ABSTAIN in self.classes_:
            pred = np.where(p.max(1) < th, ABSTAIN, pred)
        return pred

    def save(self, p):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(p) -> "LearnedFusion":
        with open(p, "rb") as f:
            return pickle.load(f)
