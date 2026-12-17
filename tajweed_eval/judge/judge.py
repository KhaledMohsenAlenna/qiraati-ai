"""The judge: Stage 2 rows -> verdicts. gate -> score -> stratum thresholds (robust for children) -> attribute.

Calibration scores are cross-fitted (speaker-grouped inner folds), so thresholds are set on scores the scorer did not
train on. Scorers and calibration pools use adult rows only; child rows are used only to measure how far children's
scores sit from the adult pools (the shift radius), never to set thresholds directly."""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..acoustic.tempo import VOWEL_TO_HARAKAH
from .attribution import LETTER_MIN, attribute
from .conformal import FAMILY_LEVELS, LEVELS, MondrianConformal, ShiftRadius, estimate_radius
from .gating import gate_reason
from .scorers import Scorer, family
from .tempo_fit import apply_tier2_scale, fit_tier2_scale
from .verdict import ACCEPT, NOT_JUDGED, REJECT, UNCERTAIN

VERSION = "judge-1"
# Product modes change only how readily a reading is confirmed correct (beta = max P(pass | wrong reading)).
# False rejects stay <= alpha in every mode.
MODES = {"strict": 0.05, "standard": 0.10, "gentle": 0.20}


@dataclass
class JudgeConfig:
    alpha: float = 0.01              # target P(reject | correct reading)
    beta: float = 0.10               # target P(accept | wrong reading)
    duration_target: object = "allowed"  # 'allowed' | 'expected' | {rule: mode, '*': default}
    alpha_cap: float = 0.02          # a rule pool too small for alpha may reject above its max score (FR <= 1/(n+1))
    alpha_cap_rules: dict = field(default_factory=dict)   # per-rule override of alpha_cap (reported as alpha_eff)
    accept_family: bool = False      # M4: accept side from the family's errors when the rule has too few for beta
    features: dict = field(default_factory=dict)   # family -> feature list, overriding scorers.FEATURES
    score_mode: str = "cross"        # 'cross': mean of the inner-fold models that produced the calibration scores
    borrow_family: bool = False      # let a rule without enough own calibration data use its family's pool
    child_beta: float = 0.10         # child tier: P(a new child's wrong reading is accepted) <= this, per speaker
    child_age: float = 12.0
    div: str = "chi2"
    radius_q: float = 0.9            # upper bootstrap quantile of the child shift radius
    gamma: float = 0.005             # ACI step
    inner_folds: int = 5
    l2: float = 1.0
    letter_min: float = LETTER_MIN
    seed: int = 0


def _speaker_folds(speakers: np.ndarray, k: int, seed: int) -> np.ndarray:
    spk = np.unique(speakers); rng = np.random.default_rng(seed); rng.shuffle(spk)
    fold_of = {s: i % k for i, s in enumerate(spk)}
    return np.array([fold_of[s] for s in speakers])


def _best_f1_threshold(score: np.ndarray, correct: np.ndarray) -> float:
    """Forced binary decision (no abstention) for comparing with notebook F1s: predict correct when score <= t,
    t maximising F1 of the 'correct' class (the notebook's convention)."""
    if len(score) == 0 or correct.all() or (~correct).all():
        return 0.5
    best, bt = -1.0, 0.5
    for t in np.unique(score):
        pc = score <= t
        tp = (pc & correct).sum(); f1 = 2 * tp / (pc.sum() + correct.sum())
        if f1 > best:
            best, bt = f1, float(t)
    return bt


@dataclass
class Judge:
    config: JudgeConfig = field(default_factory=JudgeConfig)
    scorers: dict = field(default_factory=dict)
    cal: MondrianConformal | None = None
    radius: ShiftRadius | None = None
    tier2_scale: float = VOWEL_TO_HARAKAH
    forced: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    inner: dict = field(default_factory=dict)       # family -> inner-fold scorers (score_mode 'cross')
    child_tier: dict = field(default_factory=dict)  # tau, n_speakers, k, bound (see _fit_child_tier)

    # ------------------------------------------------------------ row preparation
    def age_band(self, age) -> str:
        try:
            a = float(age)
        except (TypeError, ValueError):
            return "unknown"
        return "unknown" if not math.isfinite(a) else "child" if a < self.config.child_age else "adult"

    @staticmethod
    def stratum(r) -> dict:
        dur = str(r.get("measure")) == "duration"
        tier = r.get("tempo_tier")
        tier = int(tier) if dur and tier is not None and np.isfinite(float(tier)) else "-"
        return {"rule": str(r.get("rule")), "tier": tier, "family": family(r.get("rule"))}

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        P = apply_tier2_scale(rows.reset_index(drop=True), self.tier2_scale)
        P["family"] = P["rule"].map(family)
        P["gate"] = [gate_reason(f, m) for f, m in zip(P.get("quality_flags", ""), P["measure"])]
        P["band"] = [self.age_band(a) for a in (P["age"] if "age" in P else [None] * len(P))]
        return P

    def _candidates(self, fam: str) -> list:
        f = self.config.features.get(fam)
        if not f:
            return [None]
        return f if isinstance(f[0], (list, tuple)) else [f]

    def _new(self, fam: str) -> Scorer:
        c = self.config
        return Scorer(fam, c.duration_target, c.l2, self._candidates(fam)[0])

    def _scorer(self, fam: str) -> Scorer:
        return self.scorers.get(fam) or self._new(fam)

    def _score(self, fam: str, rows: pd.DataFrame) -> np.ndarray:
        """Test scores from the same models that made the calibration scores (mean over inner folds), so test and
        calibration scores come from the same kind of model: a refit on all data scores more confidently than
        the inner models did, which breaks the conformal guarantee."""
        models = self.inner.get(fam) if self.config.score_mode == "cross" else None
        if models:
            return np.mean([m.score(rows) for m in models], axis=0)
        return self._scorer(fam).score(rows)

    # ------------------------------------------------------------ fit
    def fit(self, rows: pd.DataFrame, is_error, speakers, clips: pd.DataFrame | None = None) -> "Judge":
        c = self.config
        rows = rows.reset_index(drop=True); y = np.asarray(is_error, bool); spk = np.asarray(speakers)
        clip_table = clips if clips is not None else _clip_table(rows)
        self.tier2_scale, n_t1 = fit_tier2_scale(clip_table)
        P = self.prepare(rows)
        judged = (P.gate == "").to_numpy(); adult = (P.band != "child").to_numpy()
        oof = np.full(len(P), np.nan)
        folds = _speaker_folds(spk, c.inner_folds, c.seed)
        self.scorers, self.inner, choice = {}, {}, {}
        for fam in P.family.unique():
            m = judged & (P.family == fam).to_numpy()
            if not m.any():
                continue
            best = None
            for feats in self._candidates(fam):          # chosen on inner folds of the training data only
                inner, sc_oof = [], np.full(len(P), np.nan)
                for k in range(c.inner_folds):
                    tr, te = m & adult & (folds != k), m & (folds == k)
                    sc = Scorer(fam, c.duration_target, c.l2, feats).fit(P[tr], y[tr])
                    inner.append(sc)
                    if te.any():
                        sc_oof[te] = sc.score(P[te])
                sel = m & adult & np.isfinite(sc_oof)
                a = _auc(y[sel], sc_oof[sel])
                if best is None or (np.isfinite(a) and (not np.isfinite(best[0]) or a > best[0] + 0.005)):
                    best = (a, feats, inner, sc_oof)
            a, feats, inner, sc_oof = best
            oof[m] = sc_oof[m]; self.inner[fam] = inner
            self.scorers[fam] = Scorer(fam, c.duration_target, c.l2, feats).fit(P[m & adult], y[m & adult])
            choice[fam] = {"features": feats, "inner_auc": None if not np.isfinite(a) else round(float(a), 4)}
            ok_a = m & adult & np.isfinite(oof)
            self.forced[fam] = _best_f1_threshold(oof[ok_a], ~y[ok_a])
        keys = [self.stratum(r) for r in P.to_dict("records")]
        use = judged & adult & np.isfinite(oof)
        levels = FAMILY_LEVELS if c.borrow_family else LEVELS
        self.cal = MondrianConformal(c.alpha, c.beta, levels, c.alpha_cap, alpha_cap_rules=dict(c.alpha_cap_rules),
                                     accept_family=c.accept_family).fit(oof[use], y[use], [k for k, u in zip(keys, use) if u])
        ch = judged & (P.band == "child").to_numpy() & ~y & np.isfinite(oof)
        u = np.array([self.cal.p_value(keys[i], oof[i]) for i in np.where(ch)[0]])
        self.radius = estimate_radius(u, spk[ch], c.div, c.radius_q, seed=c.seed)
        self.child_tier = self._fit_child_tier(P, keys, oof, y, spk, judged)
        from ..cache import rules_version
        self.info = {"version": VERSION, "rules_version": rules_version(), "n_rows": int(len(P)), "n_judged": int(judged.sum()),
                     "n_calibration": int(use.sum()), "n_child_correct": int(ch.sum()),
                     "tier2_scale": self.tier2_scale, "tier2_fitted_on": n_t1,
                     "fitted_families": sorted(f for f, s in self.scorers.items() if s.model is not None),
                     "feature_choice": choice}
        return self

    def _fit_child_tier(self, P, keys, oof, y, spk, judged) -> dict:
        """Speaker-level conformal for child accepts. Each child's wrong readings are put on one scale (their rank
        among the adult wrong readings of the same rule, error_rank) and reduced to the most accept-prone one: one
        exchangeable value per speaker. Accept a child slot when its rank is below the k-th smallest of these,
        k = floor(beta (n + 1)): then for a new child P(any wrong reading of theirs is accepted) <= k / (n + 1).
        With 9 children and beta 0.10, k = 1 only when all 9 made at least one error: the tier rests on the whole
        child set and cannot be cross-validated."""
        kids = judged & (P.band == "child").to_numpy() & np.isfinite(oof)
        m = kids & y
        ranks = pd.DataFrame({"spk": spk[m], "e": [self.cal.error_rank(keys[i], oof[i]) for i in np.where(m)[0]]})
        # every judged child counts: one with no wrong reading has T = +inf (nothing of theirs can be falsely passed)
        T = ranks.groupby("spk").e.min().reindex(np.unique(spk[kids])).fillna(np.inf)
        T = np.sort(T.to_numpy())
        n = len(T); k = int(np.floor(self.config.child_beta * (n + 1) + 1e-9))
        tau = float(T[k - 1]) if 1 <= k <= n and np.isfinite(T[k - 1]) else float("-inf")
        return {"tau": tau, "n_speakers": n, "k": k,
                "bound": k / (n + 1) if n else float("nan")}

    # ------------------------------------------------------------ predict
    def predict(self, rows: pd.DataFrame, attribute_root_causes: bool = True, mode: str | None = None) -> pd.DataFrame:
        if self.cal is None:
            raise RuntimeError("judge is not calibrated: fit() it or load() a calibrated artifact")
        beta = MODES[mode] if mode else None
        P = self.prepare(rows)
        P["score"] = np.nan
        for fam in P.family.unique():
            m = (P.family == fam) & (P.gate == "")
            if m.any():
                P.loc[m, "score"] = self._score(fam, P[m])
        out = {k: [] for k in ("verdict", "t_reject", "t_accept", "level_reject", "level_accept", "q_reject",
                               "alpha_eff", "forced", "reason", "t_reject_adult", "t_accept_adult")}
        for r in P.to_dict("records"):
            if r["gate"]:
                for k, v in (("verdict", NOT_JUDGED), ("t_reject", np.nan), ("t_accept", np.nan), ("level_reject", ""),
                             ("level_accept", ""), ("q_reject", np.nan), ("alpha_eff", np.nan), ("forced", ""),
                             ("reason", r["gate"]), ("t_reject_adult", np.nan), ("t_accept_adult", np.nan)):
                    out[k].append(v)
                continue
            th = self.cal.thresholds(self.stratum(r), self.radius if r["band"] == "child" else None, beta)
            th_a = self.cal.thresholds(self.stratum(r)) if r["band"] == "child" else th   # for ungraded hints
            s = r["score"]
            v = REJECT if s > th.t_reject else ACCEPT if (s < th.t_accept and s <= th.t_reject) else UNCERTAIN
            if r["band"] == "child" and v == REJECT:
                v = UNCERTAIN                     # no graded child rejects: there is no child FR calibration
            if (r["band"] == "child" and v == UNCERTAIN and self.child_tier
                    and self.cal.error_rank(self.stratum(r), s) < self.child_tier.get("tau", float("-inf"))):
                v = ACCEPT; th = dataclasses.replace(th, alpha_eff=float("nan"))
                child_ok = True
            else:
                child_ok = False
            reason = "child tier" if child_ok else "" if v != UNCERTAIN else (
                "not calibrated for this rule" if th.level_reject == "none" else
                "too few calibration scores" if "too small" in th.level_reject and r["band"] != "child" else
                "robust child margin" if r["band"] == "child" and not math.isfinite(th.t_reject) else
                "between thresholds")
            for k, val in (("verdict", v), ("t_reject", th.t_reject), ("t_accept", th.t_accept),
                           ("level_reject", th.level_reject), ("level_accept", th.level_accept),
                           ("q_reject", th.q_reject), ("alpha_eff", th.alpha_eff), ("reason", reason),
                           ("t_reject_adult", th_a.t_reject), ("t_accept_adult", th_a.t_accept),
                           ("forced", "correct" if s <= self.forced.get(r["family"], 0.5) else "error")):
                out[k].append(val)
        for k, v in out.items():
            P[k] = v
        P["child_bound"] = np.where(P.reason == "child tier", self.child_tier.get("bound", np.nan), np.nan)
        return attribute(P, self.config.letter_min) if attribute_root_causes else P

    # ------------------------------------------------------------ after launch
    def update_threshold(self, verdict_row, reviewer_label: str) -> tuple[float, float]:
        """ACI: one reviewed verdict ('correct' or 'error' from the reviewer) moves that stratum's alpha_t/beta_t."""
        r = dict(verdict_row)
        return self.cal.update(self.stratum(r), r.get("verdict_raw", r["verdict"]), reviewer_label, self.config.gamma)

    # ------------------------------------------------------------ export
    def to_dict(self) -> dict:
        return {"version": VERSION, "config": asdict(self.config), "tier2_scale": self.tier2_scale,
                "scorers": {k: s.to_dict() for k, s in self.scorers.items()},
                "inner": {k: [m.to_dict() for m in ms] for k, ms in self.inner.items()},
                "cal": self.cal.to_dict() if self.cal else None,
                "radius": asdict(self.radius) if self.radius else None, "forced": self.forced, "info": self.info,
                "child_tier": self.child_tier}

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, default=lambda o: None if o != o else str(o))

    @classmethod
    def load(cls, path) -> "Judge":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        j = cls(JudgeConfig(**d["config"]))
        j.tier2_scale = d["tier2_scale"]; j.forced = d["forced"]; j.info = d["info"]
        j.scorers = {k: Scorer.from_dict(s) for k, s in d["scorers"].items()}
        j.inner = {k: [Scorer.from_dict(m) for m in ms] for k, ms in d.get("inner", {}).items()}
        j.cal = MondrianConformal.from_dict(d["cal"]) if d["cal"] else None
        j.radius = ShiftRadius(**d["radius"]) if d["radius"] else None
        j.child_tier = d.get("child_tier") or {}
        return j


def _auc(y, s) -> float:
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _clip_table(rows: pd.DataFrame) -> pd.DataFrame:
    cols = {"clip_tempo_tier": "tempo_tier", "clip_tempo_unit_s": "tempo_unit_s",
            "median_vowel_interval_s": "median_vowel_interval_s"}
    if not set(cols) <= set(rows):
        return pd.DataFrame()
    return rows[["id", *cols]].drop_duplicates("id").rename(columns=cols)
