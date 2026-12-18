"""Per-rule scorers: Stage 2 values -> an error score in [0, 1] (higher = more likely wrong).

Each rule family has its own feature map. A family is fitted with L2 logistic regression once both classes have
enough examples; until then it uses a fixed prior score built from the same features, so an uncalibrated judge still
ranks slots sensibly. Qalqala fuses the model's qalqala head (qal_frac), the hypothesis likelihoods and the 2 ms burst
cues, each measured relative to the speaker in Stage 2."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .logistic import Logistic

FAMILY_OF = {"tashdeed": "tashdeed", "noon_moshaddadah": "ghunna_sifa", "meem_moshaddadah": "ghunna_sifa",
             "ikhfa": "ghunna_identity", "idgham_bighunnah": "ghunna_identity", "iqlab": "ghunna_identity",
             "ikhfa_shafawi": "ghunna_identity", "idgham_shafawi": "ghunna_identity",
             "qalqala_sughra": "qalqala", "qalqala_kubra": "qalqala"}
BAD_LABELS = {"tashdeed": {"single"}, "qalqala": {"none", "full_vowel"},
              "ghunna_identity": {"izhar", "no_ghunna"}, "ghunna_sifa": {"ghunna_partial", "no_ghunna"}}
BURST = ["burst_jump_db", "burst_peak_rel_noise_db", "burst_peak_rel_voiced_db", "closure_ms", "release_ms",
         "release_periodic_ms", "burst_centroid_rel", "tail_ms"]
MURMUR = ["murmur_ratio", "murmur_dist", "murmur_lowband", "murmur_lowband_contrast", "murmur_head_mean"]
FEATURES = {
    "madd": ["dist_bounded", "dist_soft", "dist_voiced", "signed_bounded", "logit_dll_out", "logit_jp_out"],
    "tashdeed": ["ratio_bounded", "logit_dll_out", "logit_jp_out"],
    "ghunna_identity": ["logit_dll_out", "logit_jp_out", "ghunna_frac", "run_ratio", "heard_nasal_n", "heard_plain"],
    "ghunna_sifa": ["logit_dll_out", "logit_jp_out", "ghunna_frac", "run_ratio", "heard_nasal_n", "heard_plain"],
    "qalqala": ["logit_dll_out", "logit_jp_out", "qal_frac", *BURST],
}
MIN_CLASS = 5          # examples of each class before a family is fitted instead of using its prior
DLL_TEMP = 3.0         # CTC likelihood ratios are overconfident: temper them before combining with duration
LENGTHS = np.arange(1, 7)


def _sd(n):            # duration noise grows with length (Weber-like): about 0.4 harakah at 1, 1.2 at 6
    return 0.25 + 0.15 * n


def ordinal_lengths(row, ratio: float, with_dll: bool = True) -> np.ndarray | None:
    """Posterior over madd lengths 1..6 from the local voiced ratio (Gaussian around n) and, if present, the model's
    likelihood of each length (dll_len_n; the canonical length has none, i.e. 0)."""
    if not np.isfinite(ratio):
        return None
    lp = -0.5 * ((ratio - LENGTHS) / _sd(LENGTHS)) ** 2 - np.log(_sd(LENGTHS))
    if with_dll:
        d = np.array([_num(row, f"dll_len_{n}") for n in LENGTHS])
        if np.isfinite(d).sum() >= 2:
            lp = lp + np.where(np.isfinite(d), d, 0.0) / DLL_TEMP
    p = np.exp(lp - lp.max())
    return p / p.sum()


_READING_FAMILY: dict = {}       # ReadingRule id -> scorer family (e.g. warsh.silat_mim_jam -> madd)


def register_reading_family(rule_id: str, fam: str) -> None:
    """Score a reading's own rule with an existing family. Core rule values are refused (Hafs scoring never moves),
    and only families with a scorer can be named."""
    from ..rules.types import Rule
    if rule_id in {r.value for r in Rule} or "." not in rule_id:
        raise ValueError(f"{rule_id!r} is not a namespaced reading rule id")
    if fam not in set(FAMILY_OF.values()) | {"madd"}:
        raise ValueError(f"unknown scorer family {fam!r}")
    _READING_FAMILY[rule_id] = fam


def family(rule: str) -> str:
    r = str(rule)
    if r in _READING_FAMILY:                             # only namespaced reading rule ids can be in this table
        return _READING_FAMILY[r]
    return "madd" if r.startswith("madd_") else FAMILY_OF.get(r, "other")


def _load(x):
    if isinstance(x, (list, tuple, set)):
        return list(x)
    try:
        v = json.loads(x) if isinstance(x, str) else x
    except (TypeError, ValueError):
        return []
    return v if isinstance(v, list) else [v]


def resolve_mode(mode, rule) -> str:
    """mode: 'allowed' | 'expected' | {rule: mode, '*': default}."""
    if isinstance(mode, dict):
        return mode.get(str(rule), mode.get("*", "allowed"))
    return mode


def target_set(row, mode="allowed") -> set:
    """Lengths that count as correct for a madd: the profile's allowed set, or only its expected value (the
    reader's own moshaf choice; what qdat_bench labels were scored against)."""
    if resolve_mode(mode, row.get("rule")) == "expected":
        return set(_load(row.get("expected")))
    return set(_load(row.get("allowed"))) or set(_load(row.get("expected")))


def bad_labels(row, fam: str, mode: str) -> set:
    if fam == "madd":
        t = {int(x) for x in target_set(row, mode) if isinstance(x, (int, float)) and not isinstance(x, bool)}
        return {f"len_{n}" for n in range(1, 7) if n not in t}
    return BAD_LABELS.get(fam, set())


def _num(row, k):
    v = row.get(k, np.nan)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def hypothesis_mass(row, bad: set, prefix: str) -> float:
    """P(a wrong label): from dll_* (log-likelihood ratios to the canonical reading, which is 0) or jp_* (joint
    posteriors of the overlap group)."""
    labs = {k[len(prefix):]: _num(row, k) for k in row.keys() if k.startswith(prefix)}
    labs = {k: v for k, v in labs.items() if np.isfinite(v)}
    if not labs:
        return np.nan
    if prefix == "jp_":
        tot = sum(labs.values())
        return sum(v for k, v in labs.items() if k in bad) / tot if tot > 0 else np.nan
    vals = np.array(list(labs.values()))
    m = max(0.0, vals.max())
    den = np.exp(-m) + np.exp(vals - m).sum()                      # canonical (dll 0) + alternatives
    return float(sum(np.exp(v - m) for k, v in labs.items() if k in bad) / den)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.log(p / (1 - p))) if np.isfinite(p) else np.nan


def feature_vector(row, fam: str, mode: str = "allowed") -> dict:
    bad = bad_labels(row, fam, mode)
    out = {"p_dll_out": hypothesis_mass(row, bad, "dll_"), "p_jp_out": hypothesis_mass(row, bad, "jp_")}
    out["logit_dll_out"], out["logit_jp_out"] = _logit(out["p_dll_out"]), _logit(out["p_jp_out"])
    if fam == "madd":
        t = sorted(int(x) for x in target_set(row, mode) if isinstance(x, (int, float)) and not isinstance(x, bool))
        for k in ("bounded", "soft", "voiced"):
            r = _num(row, f"ratio_{k}")
            near = min(t, key=lambda n: abs(r - n)) if t and np.isfinite(r) else np.nan
            out[f"dist_{k}"] = abs(r - near) if np.isfinite(near) else np.nan
            if k in ("bounded", "voiced"):
                out[f"signed_{k}"] = r - near if np.isfinite(near) else np.nan
    if fam == "madd":
        t = sorted(int(x) for x in target_set(row, mode) if isinstance(x, (int, float)) and not isinstance(x, bool))
        rl = _num(row, "ratio_voiced_local")
        rl = rl if np.isfinite(rl) else _num(row, "ratio_voiced")
        if t and np.isfinite(rl):
            near = min(t, key=lambda n: abs(rl - n))
            out["dist_voiced_local"], out["signed_voiced_local"] = abs(rl - near), rl - near
            out_mask = ~np.isin(LENGTHS, t)
            dist = np.array([min(abs(n - x) for x in t) for n in LENGTHS])
            for name, dll in (("ord", True), ("ratio", False)):
                p = ordinal_lengths(row, rl, dll)
                if p is not None:
                    out[f"logit_{name}_out"] = _logit(float(p[out_mask].sum()))
                    if name == "ord":
                        out["ord_dist"] = float((p * dist).sum())
    for k in ("ratio_bounded", "ghunna_frac", "run_ratio", "qal_frac", "heard_nasal_n", "heard_plain", *BURST, *MURMUR):
        out.setdefault(k, _num(row, k))
    return out


def prior_score(f: dict, fam: str) -> float:
    """Unfitted score: an average of the signals that exist, each already in [0, 1]."""
    parts = [f["p_dll_out"], f["p_jp_out"]]
    if fam == "madd" and np.isfinite(f.get("dist_bounded", np.nan)):
        parts.append(1 / (1 + np.exp(-4 * (f["dist_bounded"] - 0.75))))
    head = f.get("qal_frac") if fam == "qalqala" else f.get("ghunna_frac") if fam.startswith("ghunna") else np.nan
    if head is not None and np.isfinite(head):
        parts.append(1 - head)
    parts = [p for p in parts if p is not None and np.isfinite(p)]
    return float(np.mean(parts)) if parts else 0.5


class Scorer:
    """One per family. fit() on (rows, is_error); score() -> error probability."""

    def __init__(self, fam: str, mode="allowed", l2: float = 1.0, features: list | None = None):
        self.fam, self.mode, self.l2 = fam, mode, l2
        self.features = list(features) if features else None
        self.model: Logistic | None = None

    def matrix(self, rows: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
        feats = [feature_vector(r, self.fam, self.mode) for r in rows.to_dict("records")]
        cols = self.features or FEATURES.get(self.fam, ["logit_dll_out", "logit_jp_out"])
        return np.array([[f[c] for c in cols] for f in feats], float).reshape(len(feats), len(cols)), feats

    def fit(self, rows: pd.DataFrame, is_error: np.ndarray) -> "Scorer":
        y = np.asarray(is_error, int)
        self.model = None
        if len(y) and min(y.sum(), len(y) - y.sum()) >= MIN_CLASS:
            X, _ = self.matrix(rows)
            self.model = Logistic(self.l2).fit(X, y)
        return self

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        if not len(rows):
            return np.zeros(0)
        X, feats = self.matrix(rows)
        if self.model is not None:
            return self.model.predict(X)
        return np.array([prior_score(f, self.fam) for f in feats])

    def to_dict(self) -> dict:
        return {"fam": self.fam, "mode": self.mode, "l2": self.l2, "features": self.features,
                "model": self.model.to_dict() if self.model is not None else None}

    @classmethod
    def from_dict(cls, d: dict) -> "Scorer":
        s = cls(d["fam"], d["mode"], d["l2"], d.get("features"))
        s.model = Logistic.from_dict(d["model"]) if d["model"] else None
        return s
