"""L2-regularised logistic regression (IRLS) with median imputation and standardisation. Dependency-free and
serialisable, so a calibrated judge can be exported as JSON."""
from __future__ import annotations

import warnings

import numpy as np


class Logistic:
    def __init__(self, l2: float = 1.0):
        self.l2 = l2
        self.med = self.mu = self.sd = self.w = None

    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isfinite(X), X, self.med)
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        X = np.asarray(X, float); y = np.asarray(y, float)
        with warnings.catch_warnings():               # a feature can be absent for a whole family
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        self.med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X), X, self.med)
        self.mu = Xi.mean(0); sd = Xi.std(0); self.sd = np.where(sd > 1e-9, sd, 1.0)
        Z = self._prep(X); w = np.zeros(Z.shape[1]); R = self.l2 * np.eye(Z.shape[1]); R[0, 0] = 1e-6
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
            step = np.linalg.solve(H, Z.T @ (y - p) - R @ w)
            w += step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(self._prep(np.asarray(X, float)) @ self.w, -30, 30)))

    def to_dict(self) -> dict:
        return {"l2": self.l2, **{k: getattr(self, k).tolist() for k in ("med", "mu", "sd", "w")}}

    @classmethod
    def from_dict(cls, d: dict) -> "Logistic":
        m = cls(d["l2"])
        for k in ("med", "mu", "sd", "w"):
            setattr(m, k, np.asarray(d[k], float))
        return m
