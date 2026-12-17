"""Stage 2 -> Stage 3 consistency guard: explain any label whose cross-validated AUC falls more than `max_drop` below
its best raw single-feature AUC.

The raw AUC is computed the Stage 2 way: all data, in-sample, direction picked on the same data, but under the SAME
truth definition as Stage 3 (a different truth makes the numbers incomparable, which is what happened with
separate_madd: Stage 2's 0.965 ranked 5-6 harakat against everything else). A drop that remains is then either
honest optimism of in-sample orientation, or fold instability, shown by the per-fold spread."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..judge.gating import gate_reason
from ..judge.scorers import FEATURES, family, feature_vector, resolve_mode
from .metrics import auc


def _oriented(y_err: np.ndarray, x: np.ndarray) -> float:
    m = np.isfinite(x)
    a = auc(y_err[m], x[m]) if m.sum() > 5 else np.nan
    return max(a, 1 - a) if np.isfinite(a) else np.nan


def consistency_report(rows: pd.DataFrame, oof: pd.DataFrame, duration_target="allowed",
                       max_drop: float = 0.03) -> pd.DataFrame:
    out = []
    for label, g in rows.groupby("label"):
        g = g[[gate_reason(f, m) == "" for f, m in zip(g.quality_flags, g.measure)]]
        if not len(g):
            continue
        fam = family(g.rule.iloc[0])
        feats = pd.DataFrame([feature_vector(r, family(r["rule"]), duration_target) for r in g.to_dict("records")])
        y_err = ~g.correct.to_numpy(bool)
        cands = [c for c in dict.fromkeys(FEATURES.get(fam, []) + ["dist_voiced", "signed_voiced", "p_dll_out"])
                 if c in feats]
        raw = {c: _oriented(y_err, feats[c].to_numpy(float)) for c in cands}
        raw = {c: a for c, a in raw.items() if np.isfinite(a)}
        best = max(raw, key=raw.get) if raw else None
        o = oof[(oof.label == label) & oof.score.notna()]
        per_fold = [auc(~s.correct.to_numpy(bool), s.score.to_numpy(float)) for _, s in o.groupby(["seed", "fold"])]
        per_fold = np.array([a for a in per_fold if np.isfinite(a)])
        per_seed = [auc(~s.correct.to_numpy(bool), s.score.to_numpy(float)) for _, s in o.groupby("seed")]
        oof_auc = float(np.nanmean(per_seed)) if len(per_seed) else np.nan
        s0 = o[o.seed == o.seed.min()]
        ok_s, er_s = s0.score[s0.correct.astype(bool)], s0.score[~s0.correct.astype(bool)]
        mix = g.groupby("rule").label_value.agg(lambda v: dict(sorted(v.value_counts().to_dict().items())))
        drop = (raw[best] - oof_auc) if best else np.nan
        by_val = {}                                     # which wrong readings are hard: AUC of each error value vs correct
        s0c = s0.assign(v=s0.label_value)
        for val, grp in s0c[~s0c.correct.astype(bool)].groupby("v"):
            both = pd.concat([s0c[s0c.correct.astype(bool)], grp])
            if len(grp) >= 3:
                by_val[val] = round(auc(~both.correct.to_numpy(bool), both.score.to_numpy(float)), 3)
        out.append({"label": label, "n": len(g), "n_err": int(y_err.sum()), "best_raw_feature": best,
                    "raw_auc": round(raw[best], 3) if best else np.nan, "oof_auc": round(oof_auc, 3),
                    "drop": round(drop, 3) if np.isfinite(drop) else np.nan,
                    "flag": bool(np.isfinite(drop) and drop > max_drop),
                    "fold_auc_mean": round(float(per_fold.mean()), 3) if len(per_fold) else np.nan,
                    "fold_auc_sd": round(float(per_fold.std()), 3) if len(per_fold) else np.nan,
                    "fold_auc_min": round(float(per_fold.min()), 3) if len(per_fold) else np.nan,
                    "score_ok_q50_q99": f"{ok_s.quantile(.5):.3f}/{ok_s.quantile(.99):.3f}" if len(ok_s) else "",
                    "score_err_q10_q50": f"{er_s.quantile(.1):.3f}/{er_s.quantile(.5):.3f}" if len(er_s) else "",
                    "auc_by_error_value": str(by_val),
                    "labels_by_rule": "; ".join(f"{r}:{d}" for r, d in mix.items())})
    return pd.DataFrame(out)
