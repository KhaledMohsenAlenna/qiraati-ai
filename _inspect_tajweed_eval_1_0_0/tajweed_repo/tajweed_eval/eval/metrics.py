"""Tutor metrics with honest intervals.
FR = P(reject | correct reading), FA = P(accept | wrong reading), caught = P(reject | wrong reading),
coverage = share of judgeable slots that got a decision (accept or reject). Rates get Wilson intervals; AUC gets a
speaker-cluster bootstrap interval; ESS divides n by the design effect of clustering slots within speakers."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..judge.verdict import ACCEPT, NOT_JUDGED, REJECT, SUPPRESSED, UNCERTAIN


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def auc(is_error: np.ndarray, score: np.ndarray) -> float:
    from scipy.stats import rankdata
    y = np.asarray(is_error, bool); s = np.asarray(score, float); m = np.isfinite(s); y, s = y[m], s[m]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_bootstrap_auc(is_error, score, clusters, B: int = 300, seed: int = 0) -> tuple[float, float]:
    y = np.asarray(is_error, bool); s = np.asarray(score, float); c = np.asarray(clusters)
    ids = np.unique(c); rng = np.random.default_rng(seed); idx = {i: np.where(c == i)[0] for i in ids}
    vals = []
    for _ in range(B):
        take = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        a = auc(y[take], s[take])
        if np.isfinite(a):
            vals.append(a)
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) > 20 else (np.nan, np.nan)


def design_effect(indicator, clusters) -> tuple[float, float, float]:
    """(deff, icc, ess) for a 0/1 indicator clustered by speaker (one-way ANOVA ICC, floored at 0)."""
    x = np.asarray(indicator, float); c = np.asarray(clusters); n = len(x)
    if n < 3:
        return 1.0, 0.0, float(n)
    df = pd.DataFrame({"x": x, "c": c}); g = df.groupby("c").x
    k = g.ngroups; sizes = g.size().to_numpy()
    if k < 2 or k == n:
        return 1.0, 0.0, float(n)
    m0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    msb = (sizes * (g.mean().to_numpy() - x.mean()) ** 2).sum() / (k - 1)
    msw = ((x - g.transform("mean").to_numpy()) ** 2).sum() / (n - k)
    icc = max(0.0, (msb - msw) / (msb + (m0 - 1) * msw)) if (msb + (m0 - 1) * msw) > 0 else 0.0
    deff = 1 + (sizes.mean() - 1) * icc
    return float(deff), float(icc), float(n / deff)


def counts(df: pd.DataFrame) -> dict:
    """df: correct (bool), verdict."""
    ok, err, v = df.correct.astype(bool), ~df.correct.astype(bool), df.verdict
    judgeable = v != NOT_JUDGED
    return {"n_ok": int(ok.sum()), "n_err": int(err.sum()),
            "k_fr": int((ok & (v == REJECT)).sum()), "k_fa": int((err & (v == ACCEPT)).sum()),
            "k_caught": int((err & (v == REJECT)).sum()), "n_judgeable": int(judgeable.sum()),
            "k_decided": int(v.isin([ACCEPT, REJECT]).sum()), "k_uncertain": int((v == UNCERTAIN).sum()),
            "k_not_judged": int((v == NOT_JUDGED).sum()), "k_suppressed": int((v == SUPPRESSED).sum())}


def macro_f1_decisive(df: pd.DataFrame) -> float:
    d = df[df.verdict.isin([ACCEPT, REJECT])]
    if not len(d):
        return float("nan")
    y_err, p_err = ~d.correct.astype(bool), d.verdict == REJECT
    f = []
    for pos_true, pos_pred in ((y_err, p_err), (~y_err, ~p_err)):
        tp = (pos_true & pos_pred).sum(); den = pos_true.sum() + pos_pred.sum()
        f.append(2 * tp / den if den else np.nan)
    return float(np.nanmean(f))


def forced_f1(df: pd.DataFrame) -> float:
    """F1 of the 'correct' class with a forced decision on every judged slot (the notebook's convention)."""
    d = df[df.forced.isin(["correct", "error"])]
    if not len(d):
        return float("nan")
    y, p = d.correct.astype(bool), d.forced == "correct"
    tp = (y & p).sum(); den = y.sum() + p.sum()
    return float(2 * tp / den) if den else float("nan")


def clip_false_alarm(df: pd.DataFrame) -> tuple[int, int]:
    """(clips with >= 1 reject on a correct slot, clips)."""
    g = df.assign(fa=df.correct.astype(bool) & (df.verdict == REJECT)).groupby("id").fa.any()
    return int(g.sum()), int(len(g))
