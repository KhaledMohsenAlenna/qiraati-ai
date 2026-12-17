"""Regression check against the earlier notebook's qdat_bench numbers.

A metric passes when its point estimate meets the baseline. It is 'inconclusive' when the interval still spans the
baseline either way, which with 159 clips is common, so read the interval and not just pass or fail. The F1
baselines used the notebook's convention (positive class = correct reading, forced decision, no abstention): that
is `forced_F1` here. caught = P(reject | wrong reading) at the calibrated thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINES = (
    # metric, label, op, baseline, source
    ("clip_false_alarm", "ALL", "<=", 0.10, "product target (2026-12-10): P(>=1 false flag on a clip's correct slots)"),
    ("AUC", "separate_madd", ">=", 0.934, "notebook: tempo ratio"),
    ("AUC", "madd_aared_len", ">=", 0.904, "notebook: dll4"),
    ("forced_F1", "noon_moshaddadah_len", ">=", 0.920, "notebook: F1, correct class"),
    ("forced_F1", "noon_mokhfah_len", ">=", 0.775, "notebook: F1, correct class"),
    ("AUC", "qalqalah", ">=", 0.972, "notebook: fused CV classifier"),
    ("caught", "qalqalah", ">", 0.266, "notebook: fused, at FR 1%"),
)


def compare(rep: pd.DataFrame, clip_fa: tuple, label_col: str = "label", band: str = "all") -> pd.DataFrame:
    rows = []
    for metric, label, op, base, src in BASELINES:
        if metric == "clip_false_alarm":
            v, lo, hi = clip_fa[:3]
        else:
            r = rep[(rep[label_col] == label) & (rep.band == band)]
            if not len(r):
                rows.append({"metric": metric, "label": label, "value": np.nan, "lo": np.nan, "hi": np.nan,
                             "baseline": f"{op} {base}", "result": "missing", "source": src})
                continue
            r = r.iloc[0]; v = r[metric]
            lo, hi = (r.get(f"{metric}_lo", np.nan), r.get(f"{metric}_hi", np.nan))
        ok = {"<=": v <= base, ">=": v >= base, ">": v > base}[op] if np.isfinite(v) else False
        spans = np.isfinite(lo) and np.isfinite(hi) and lo <= base <= hi
        result = "missing" if not np.isfinite(v) else ("pass" if ok else "FAIL") + (" (CI spans baseline)" if spans else "")
        rows.append({"metric": metric, "label": label, "value": round(float(v), 3) if np.isfinite(v) else np.nan,
                     "lo": round(float(lo), 3) if np.isfinite(lo) else np.nan,
                     "hi": round(float(hi), 3) if np.isfinite(hi) else np.nan,
                     "baseline": f"{op} {base}", "result": result, "source": src})
    return pd.DataFrame(rows)
