"""Train-only feature transforms (scaling, selection, PCA) applied per frame.

fit() must only ever see TRAIN data; the fitted object is saved with the model and reused at inference.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop redundant columns: walking left to right, a column is removed if it correlates above `threshold`
    (absolute Pearson) with a column that was already kept. Put the features you trust most first."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        C = np.nan_to_num(np.corrcoef(X, rowvar=False))        # constant columns give NaN -> treated as uncorrelated
        keep = np.ones(C.shape[0], dtype=bool)
        for j in range(C.shape[0]):
            if keep[j]:
                keep[j + 1:][np.abs(C[j, j + 1:]) > self.threshold] = False
        self.keep_ = keep
        return self

    def get_support(self):
        return self.keep_

    def transform(self, X):
        return X[:, self.keep_]


class FeaturePipeline:
    def __init__(self, tcfg: dict, seed: int = 42):
        self.tcfg, self.seed = tcfg, seed
        self.pipe: Pipeline | None = None
        self.in_dim = self.out_dim = None

    def _build(self) -> Pipeline:
        c, steps = self.tcfg, []
        if c.get("scale", True):
            steps.append(("scale", StandardScaler()))
        if c.get("variance_threshold") is not None:
            steps.append(("var", VarianceThreshold(c["variance_threshold"])))
        if c.get("corr_threshold"):
            steps.append(("corr", CorrelationFilter(c["corr_threshold"])))
        if c.get("select_k"):
            score = mutual_info_classif if c.get("select_score") == "mutual_info" else f_classif
            steps.append(("select", SelectKBest(score, k=c["select_k"])))
        if c.get("pca_components"):
            steps.append(("pca", PCA(n_components=c["pca_components"], random_state=self.seed)))
        return Pipeline(steps) if steps else Pipeline([("identity", "passthrough")])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FeaturePipeline":
        N, T, D = X.shape
        flat = np.asarray(X, dtype=np.float32).reshape(-1, D)
        y_frames = np.repeat(y, T)                         # every frame inherits its utterance label
        rng = np.random.default_rng(self.seed)
        m = min(len(flat), self.tcfg.get("max_fit_frames", 200000))
        idx = rng.choice(len(flat), m, replace=False) if m < len(flat) else slice(None)
        self.pipe = self._build()
        if self.tcfg.get("select_k"):
            k = self.tcfg["select_k"]
            if k > D:
                raise ValueError(f"select_k={k} exceeds feature dimension {D}")
        self.pipe.fit(flat[idx], y_frames[idx])
        self.in_dim = D
        self.out_dim = self.pipe.transform(flat[:2]).shape[1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.pipe is None:
            raise RuntimeError("FeaturePipeline not fitted")
        N, T, D = X.shape
        if D != self.in_dim:
            raise ValueError(f"Expected {self.in_dim} features, got {D}")
        out = self.pipe.transform(np.asarray(X, dtype=np.float32).reshape(-1, D))
        return out.reshape(N, T, -1).astype(np.float32)

    def surviving(self, names: list[str]) -> list[str]:
        """Original feature names still present after scaling / variance / correlation / selection (before PCA)."""
        idx = np.arange(len(names))
        for _, step in self.pipe.steps:
            if hasattr(step, "get_support"):
                idx = idx[step.get_support()]
        return [names[i] for i in idx]
