"""Speaker-grouped K-fold cross-validation over several seeds, and the summary table with intervals.

Every fit happens inside the training folds: the tier-2 tempo scale, the scorers, the conformal pools and the child
shift radius. Children are spread over folds first, so each training fold still has children to measure the shift
on. Each seed gives every slot exactly one out-of-fold verdict; rates are averaged over seeds and their Wilson
intervals use the real n (not n x seeds)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from ..judge import Judge, JudgeConfig
from .metrics import (auc, clip_false_alarm, cluster_bootstrap_auc, counts, design_effect, forced_f1,
                      macro_f1_decisive, wilson)


def speaker_folds(speakers: np.ndarray, is_child: np.ndarray, k: int, seed: int) -> dict:
    """speaker -> fold, children and adults dealt round-robin separately after a seeded shuffle."""
    rng = np.random.default_rng(seed); out = {}
    for grp in (True, False):
        spk = np.unique(speakers[is_child == grp]); rng.shuffle(spk)
        start = int(rng.integers(k))
        out.update({s: (start + i) % k for i, s in enumerate(spk)})
    return out


def cross_validate(rows: pd.DataFrame, k: int = 5, seeds: int = 10, config: JudgeConfig | None = None,
                   progress: bool = True, modes: tuple = ()) -> pd.DataFrame:
    """rows: labelled slot rows with correct, speaker, age (+ Stage 2 values). Returns out-of-fold verdicts, one
    block per seed (column `seed`)."""
    config = config or JudgeConfig()
    rows = rows.reset_index(drop=True)
    spk = rows.speaker.astype(str).to_numpy()
    child = (pd.to_numeric(rows.age, errors="coerce") < config.child_age).to_numpy()
    spk_child = pd.Series(child, index=spk).groupby(level=0).any()
    out = []
    it = range(seeds)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="CV seeds")
        except ImportError:
            pass
    for seed in it:
        fold_of = speaker_folds(spk_child.index.to_numpy(), spk_child.to_numpy(), k, seed)
        folds = np.array([fold_of[s] for s in spk])
        for f in range(k):
            tr, te = folds != f, folds == f
            if not te.any():
                continue
            j = Judge(dataclasses.replace(config, seed=seed)).fit(rows[tr], ~rows.correct[tr].to_numpy(bool), spk[tr])
            pred = j.predict(rows[te])
            for m in modes:                      # same fitted judge, other accept targets: verdict_<mode>
                pred[f"verdict_{m}"] = j.predict(rows[te], mode=m).verdict.to_numpy()
            pred["seed"], pred["fold"] = seed, f
            pred["rho"] = j.radius.rho if j.radius else np.nan
            pred["tier2_scale_fold"] = j.tier2_scale
            out.append(pred)
    return pd.concat(out, ignore_index=True)


def _nanmean(xs) -> float:
    xs = np.asarray([x for x in xs if np.isfinite(x)], float)
    return float(xs.mean()) if len(xs) else float("nan")


def _rate(k_mean: float, n: int) -> tuple[float, float, float]:
    lo, hi = wilson(round(k_mean), n)
    return (k_mean / n if n else np.nan, lo, hi)


def report(oof: pd.DataFrame, by: str = "label", child_age: float = 12.0) -> pd.DataFrame:
    """One row per (label, band): rates averaged over seeds with Wilson intervals, AUC with a speaker-cluster
    bootstrap interval (seed 0), macro F1 on decided slots, forced F1, and the effective n for FR."""
    oof = oof.assign(band=np.where(pd.to_numeric(oof.age, errors="coerce") < child_age, "child", "adult"))
    rows = []
    for lab, g_lab in [("ALL", oof), *list(oof.groupby(by))]:
        for band, g in [("all", g_lab), *list(g_lab.groupby("band"))]:
            per = [counts(s) for _, s in g.groupby("seed")]
            c = {k: np.mean([p[k] for p in per]) for k in per[0]}
            n_ok, n_err, n_j = int(c["n_ok"]), int(c["n_err"]), int(c["n_judgeable"])
            s0 = g[g.seed == g.seed.min()]
            judged = s0[s0.score.notna()]
            a = _nanmean([auc(~s.correct.astype(bool), s.score) for _, s in g.groupby("seed")])
            a_ci = cluster_bootstrap_auc(~judged.correct.astype(bool), judged.score, judged.speaker) \
                if len(judged) > 20 else (np.nan, np.nan)
            deff, icc, ess = design_effect((s0.correct.astype(bool) & (s0.verdict == "reject")).to_numpy()[s0.correct.astype(bool).to_numpy()],
                                           s0.speaker.to_numpy()[s0.correct.astype(bool).to_numpy()])
            fr, fa, ca, cov = (_rate(c["k_fr"], n_ok), _rate(c["k_fa"], n_err), _rate(c["k_caught"], n_err),
                               _rate(c["k_decided"], n_j))
            rows.append({by: lab, "band": band, "speakers": s0.speaker.nunique(), "n_ok": n_ok, "n_err": n_err,
                         "FR": fr[0], "FR_lo": fr[1], "FR_hi": fr[2], "FA": fa[0], "FA_lo": fa[1], "FA_hi": fa[2],
                         "caught": ca[0], "caught_lo": ca[1], "caught_hi": ca[2],
                         "coverage": cov[0], "coverage_lo": cov[1], "coverage_hi": cov[2],
                         "uncertain": c["k_uncertain"] / max(1, n_j), "not_judged": c["k_not_judged"] / max(1, len(s0)),
                         "suppressed": c["k_suppressed"] / max(1, len(s0)),
                         "AUC": a, "AUC_lo": a_ci[0], "AUC_hi": a_ci[1],
                         "macro_F1_decided": _nanmean([macro_f1_decisive(s) for _, s in g.groupby("seed")]),
                         "forced_F1": _nanmean([forced_f1(s) for _, s in g.groupby("seed")]),
                         "ESS_FR": ess, "deff_FR": deff})
    return pd.DataFrame(rows)


def clip_false_alarm_rate(oof: pd.DataFrame) -> tuple[float, float, float, int]:
    per = [clip_false_alarm(s) for _, s in oof.groupby("seed")]
    k, n = float(np.mean([p[0] for p in per])), per[0][1]
    lo, hi = wilson(round(k), n)
    return k / n, lo, hi, n


def format_table(rep: pd.DataFrame) -> pd.DataFrame:
    """Readable version: 'rate [lo, hi]' strings."""
    f = lambda r, m: "" if not np.isfinite(r[m]) else f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]"
    out = rep.iloc[:, :5].copy()
    for m in ("FR", "FA", "caught", "coverage", "AUC"):
        out[m] = [f(r, m) for _, r in rep.iterrows()]
    for m in ("uncertain", "not_judged", "suppressed", "macro_F1_decided", "forced_F1"):
        out[m] = rep[m].round(3)
    out["ESS_FR"] = rep.ESS_FR.round(1)
    return out


def mode_table(oof: pd.DataFrame, modes) -> pd.DataFrame:
    """Per mode: false rejects (unchanged by design), false passes, uncertain share, errors caught, coverage."""
    rows = []
    for m in modes:
        col = f"verdict_{m}"
        if col not in oof:
            continue
        per = [counts(s.assign(verdict=s[col])) for _, s in oof.groupby("seed")]
        c = {k: np.mean([p[k] for p in per]) for k in per[0]}
        rows.append({"mode": m, "FR": c["k_fr"] / max(1, c["n_ok"]), "FA": c["k_fa"] / max(1, c["n_err"]),
                     "uncertain": c["k_uncertain"] / max(1, c["n_judgeable"]),
                     "caught": c["k_caught"] / max(1, c["n_err"]),
                     "coverage": c["k_decided"] / max(1, c["n_judgeable"])})
    return pd.DataFrame(rows).round(4)
