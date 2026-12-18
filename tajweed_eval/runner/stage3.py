"""Stage 3 over a labelled benchmark: labelled slot rows -> speaker-grouped CV (fits the tier-2 scale, scorers,
conformal pools and the child shift radius inside each training fold) -> Wilson table -> regression check against the
notebook -> a final judge fitted on everything, exported as JSON."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..eval.cv import clip_false_alarm_rate, cross_validate, format_table, mode_table, report
from ..eval.consistency import consistency_report
from ..eval.regression import compare
from ..judge import Judge, JudgeConfig
from .stage2 import QDAT_5_109, Benchmark

# label -> how a label value becomes correct / wrong. "allowed": the value must be in the slot's own allowed set for
# the reading Stage 2 detected. That matters on 5:109: the mushaf has a pause mark after لَنَآ, and a reader who
# stops there reads a natural madd at a stop (allowed {2}), not a munfasil ({4, 5}). A fixed {4, 5} would call those
# readers wrong while the scorer, rightly, calls them correct. A callable is used for labels scored against the
# moshaf's single choice (aared: 4, as the notebook did; Hafs allows 2/4/6 there). (verify) label semantics against
# the dataset card: noon_moshaddadah 1 = full ghunna; noon_mokhfah 0 noon / 1 partial / 2 complete; qalqalah 1 = present.
QDAT_TRUTH = {
    "qalo_alif_len": "allowed", "qalo_waw_len": "allowed", "laa_alif_len": "allowed", "allam_alif_len": "allowed",
    "separate_madd": "allowed",
    "madd_aared_len": lambda y: y == 4,
    "noon_moshaddadah_len": lambda y: y == 1, "noon_mokhfah_len": lambda y: y == 2, "qalqalah": lambda y: y == 1,
}
# the madd scorer's feature set is chosen inside each training fold (inner speaker-grouped CV), smallest set first
# on ties; aared is measured against the moshaf's 4, every other madd against its slot's allowed set
MADD_CANDIDATES = [["dist_voiced"], ["dist_voiced", "signed_voiced"],
                   ["logit_ord_out"], ["logit_ord_out", "ord_dist"],
                   ["logit_ord_out", "ord_dist", "dist_voiced_local", "signed_voiced_local"],
                   ["dist_voiced", "signed_voiced", "dist_bounded", "logit_dll_out"],
                   ["dist_bounded", "dist_soft", "dist_voiced", "signed_bounded", "logit_dll_out", "logit_jp_out"]]
# M3: ikhfa candidates add the tempo-normalised nasal murmur (ghonna head run + low-band boundaries); chosen in-fold
# like the madd set, so the 0.7 set stays available when the murmur does not help
GHUNNA_ID_CANDIDATES = [["logit_dll_out", "logit_jp_out", "ghunna_frac", "run_ratio", "heard_nasal_n", "heard_plain"],
                        ["logit_dll_out", "ghunna_frac", "run_ratio", "heard_plain", "murmur_ratio", "murmur_dist",
                         "murmur_lowband_contrast"],
                        ["logit_dll_out", "logit_jp_out", "ghunna_frac", "run_ratio", "heard_nasal_n", "heard_plain",
                         "murmur_ratio", "murmur_dist", "murmur_lowband", "murmur_lowband_contrast", "murmur_head_mean"]]
# ikhfa has ~52 correct readings on qdat: a CV training fold holds ~41, so the max-score reject needs FR <= 1/42; a
# per-rule cap of 2.5% (reported as alpha_eff) removes the no-threshold saturation seen at M0. The final judge
# (n = 52) is under the global 2% cap anyway.
QDAT_CONFIG = JudgeConfig(duration_target={"madd_aared": "expected", "*": "allowed"},
                          features={"madd": MADD_CANDIDATES, "ghunna_identity": GHUNNA_ID_CANDIDATES},
                          alpha_cap_rules={"ikhfa": 0.025}, accept_family=True)
# the exact 0.6.1 / 0.7.0 configuration, kept so the M0 reproduction stays comparable
QDAT_CONFIG_V061 = JudgeConfig(duration_target={"madd_aared": "expected", "*": "allowed"},
                               features={"madd": MADD_CANDIDATES})
# accept_family (M4): madd_tabii-type rules with few labelled errors (allam: 1) could never be confirmed correct at
# beta = 0.10 (uncertain 85% at M0). Their accept threshold now comes from the madd family's errors; the reject side
# (FR <= alpha) stays per rule. The API reports such a guarantee with scope "family".


def _allowed(row) -> set:
    import json
    try:
        v = json.loads(row["allowed"]) if isinstance(row["allowed"], str) else list(row["allowed"])
    except (TypeError, ValueError, KeyError):
        return set()
    return {x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)}


def is_correct(spec, y, row) -> bool:
    if spec == "allowed":
        return y in _allowed(row)
    return bool(spec(y))


SPEAKER_COLUMNS = ("speaker", "speaker_id", "reader_id", "reader", "reciter_id", "user_id")


def speaker_column(meta: pd.DataFrame) -> str:
    return next((c for c in SPEAKER_COLUMNS if c in meta), "id")


def apply_profile(rows: pd.DataFrame, profile) -> pd.DataFrame:
    """Re-derive each slot's allowed / expected values from a recitation profile (e.g. 'hafs_shatibiyyah', where a
    2-harakah munfasil is an error, or 'hafs_tayyibah', where qasr is allowed). Stage 2 features do not depend on
    the profile, so the same Stage 2 run serves every profile."""
    import json
    from ..rules import PROFILES
    from ..rules.types import Rule
    prof = PROFILES[profile] if isinstance(profile, str) else profile
    out = rows.copy()
    allowed, expected = [], []
    for rule, at_pause in zip(out.rule, out.get("at_pause", pd.Series(False, index=out.index))):
        try:
            r = Rule(rule)
        except ValueError:
            if prof.riwayah == "hafs":                    # Hafs: unchanged, rows of unknown rules are left as they are
                allowed.append(None); expected.append(None); continue
            from ..rules.reading_rules import resolve_rule
            try:                                          # any other reading: its own rules, or fail loudly
                r = resolve_rule(rule)
            except ValueError as err:
                raise ValueError(f"profile {prof.name!r}: {err} (register the reading's rules before applying "
                                 "its profile; an unknown rule is never dropped silently)") from None
        a = prof.allowed_for(r, bool(at_pause)); e = prof.expected_for(r, bool(at_pause))
        allowed.append(json.dumps(sorted(x if isinstance(x, (int, float, bool)) else str(x) for x in a)))
        expected.append(json.dumps(e if isinstance(e, (int, float, bool)) else str(e)))
    keep = [a is not None for a in allowed]
    out.loc[keep, "allowed"] = [a for a in allowed if a is not None]
    out.loc[keep, "expected"] = [e for e in expected if e is not None]
    out["profile"] = prof.name
    return out


def labelled_rows(long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame, bench: Benchmark = QDAT_5_109,
                  truth: dict = QDAT_TRUTH, recitation_profile=None) -> pd.DataFrame:
    """One row per (clip, label): the Stage 2 slot the label names, its label value, correct, speaker, age, and the
    clip-level tempo columns the tier-2 refit needs."""
    if recitation_profile is not None:
        long = apply_profile(long, recitation_profile)
    spk = speaker_column(meta)
    meta = meta if "age" in meta else meta.assign(age=np.nan)
    m = meta.rename(columns={spk: "speaker"}) if spk != "id" else meta.assign(speaker=meta.id)
    c = clips[[x for x in ("id", "tempo_tier", "tempo_unit_s", "median_vowel_interval_s") if x in clips]].rename(
        columns={"tempo_tier": "clip_tempo_tier", "tempo_unit_s": "clip_tempo_unit_s"})
    out = []
    for label, (w, rule, occ) in bench.slot_map.items():
        if label not in truth or label not in m:
            continue
        rules = rule if isinstance(rule, tuple) else (rule,)
        sel = long[(long.word == w) & long.rule.isin(rules)].sort_values(["id", "unit0"])
        sel = sel[sel.groupby("id").cumcount() == occ]
        sel = sel.merge(m[["id", "speaker", "age", label]].rename(columns={label: "label_value"}), on="id")
        sel["label"] = label
        sel["correct"] = [is_correct(truth[label], y, r) if pd.notna(y) else np.nan
                          for y, r in zip(sel.label_value, sel.to_dict("records"))]
        out.append(sel[sel.correct.notna()])
    rows = pd.concat(out, ignore_index=True).merge(c, on="id", how="left")
    rows["correct"] = rows.correct.astype(bool)
    return rows


def run_stage3(long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame, out_dir: str = "stage3_out",
               bench: Benchmark = QDAT_5_109, truth: dict = QDAT_TRUTH, config: JudgeConfig = QDAT_CONFIG,
               k: int = 5, seeds: int = 10, progress: bool = True, tradeoff_alphas: tuple = (),
               recitation_profile: str = "hafs_shatibiyyah", split=None, part: str = "dev",
               unseal: bool = False, judge_name: str = "judge.json", judge_info: dict | None = None,
               rows: pd.DataFrame | None = None) -> dict:
    """split: a frozen split (dict or path, see eval.split). With a split, only `part`'s readers are used: "dev"
    (default) for development; "holdout" needs unseal=True, is meant to be run once (M4), and leaves a marker file.
    Without a split, every reader is used (the pre-M0 behaviour, which looks at the held-out readers).
    judge_name/judge_info: artifact filename and extra metadata; Warsh calibration uses them to write
    judge_warsh_v1.json separately while the Hafs default stays judge.json.
    rows: precomputed labelled rows (id, slot_id, rule, correct, speaker, age, clip tempo columns, Stage 2 values);
    when given, the benchmark label mapping is skipped and only the profile is applied."""
    import logging
    from datetime import datetime, timezone
    from ..eval import split as splitmod
    from .stage2 import with_readers
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    meta = with_readers(meta)                           # tables from <= 0.6.1 carry clip ids as speakers
    # rows: labelled rows built elsewhere (a reading's own label join, e.g. Warsh labels.csv by slot_id); the
    # default (None) is the benchmark path, unchanged
    rows = (labelled_rows(long, clips, meta, bench, truth, recitation_profile) if rows is None
            else apply_profile(rows, recitation_profile))
    split_info = {"split": "none (all readers, held-out ones included)"}
    if split is not None:
        sp = split if isinstance(split, dict) else splitmod.load_split(split)
        where = splitmod.part_of(rows.speaker, sp)
        if (where == "unknown").any():
            raise splitmod.SplitError(f"{(where == 'unknown').sum()} rows from readers the split never saw "
                                      f"(e.g. {rows.speaker[where == 'unknown'].iloc[0]}): wrong data or wrong split")
        if part not in ("dev", "holdout"):
            raise ValueError("part is 'dev' or 'holdout'")
        if part == "holdout":
            if not unseal:
                raise splitmod.SplitError("the held-out readers are sealed until M4: pass unseal=True to open them")
            marker = out / "HOLDOUT_OPENED.txt"
            if marker.exists():
                logging.getLogger("tajweed_eval.split").warning("held-out readers opened again (%s)",
                                                                 marker.read_text().strip())
            marker.write_text(f"opened {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, split {sp['sha256'][:12]}\n")
        rows = rows[where == part].reset_index(drop=True)
        split_info = {"split": f"{sp['sha256'][:12]} part={part}",
                      "split_readers": f"{rows.speaker.nunique()} of {len(set(sp['dev']) | splitmod.holdout(sp))}"}
    from ..judge import MODES
    oof = cross_validate(rows, k, seeds, config, progress, modes=tuple(MODES))
    rep = report(oof)
    modes = mode_table(oof, MODES)
    cfa = clip_false_alarm_rate(oof)
    reg = compare(rep, cfa)
    final = Judge(config).fit(rows, ~rows.correct.to_numpy(bool), rows.speaker.astype(str).to_numpy())
    final.info.update({"benchmark": bench.name, "cv": f"{k}-fold x {seeds} seeds, speaker-grouped"})
    if judge_info:
        final.info.update(judge_info)
    final.save(out / judge_name)
    folds = oof.groupby(["seed", "fold"]).agg(tier2_scale=("tier2_scale_fold", "first"), rho=("rho", "first"))
    summary = pd.DataFrame([{
        "rows": len(rows), "speakers": rows.speaker.nunique(), "speaker_column": speaker_column(meta),
        "speaker_ids": ("readers" if (rows.speaker.astype(str) != rows.id.astype(str)).any() else
                        "CLIP-LEVEL FALLBACK: folds may share a reader; the child tier assumes distinct children"),
        "children": rows[pd.to_numeric(rows.age, errors="coerce") < config.child_age].speaker.nunique(),
        "tier2_scale_final": round(final.tier2_scale, 3), "tier2_fitted_on": final.info["tier2_fitted_on"],
        "tier2_scale_folds": f"{folds.tier2_scale.min():.3f}-{folds.tier2_scale.max():.3f}",
        "child_rho_final": round(final.radius.rho, 4) if final.radius else np.nan,
        "child_tier_final": (f"k={final.child_tier.get('k')} of n={final.child_tier.get('n_speakers')} child speakers, "
                             f"P(a new child's wrong reading passed) <= {final.child_tier.get('bound', float('nan')):.3f}"),
        "child_tier_in_cv": (f"{(oof.reason == 'child tier').mean():.3f} of rows "
                             "(needs >= 9 children in a training fold at beta 0.10; not cross-validatable on qdat)"),
        "child_rho_folds": f"{folds.rho.min():.4f}-{folds.rho.max():.4f}",
        "clip_false_alarm": f"{cfa[0]:.3f} [{cfa[1]:.3f}, {cfa[2]:.3f}] of {cfa[3]} clips",
        "fitted_families": ",".join(final.info["fitted_families"]),
        **split_info,
        "duration_target": config.duration_target, "recitation_profile": rows.profile.iloc[0] if "profile" in rows else "",
        "alpha": config.alpha, "beta": config.beta}])
    table = format_table(rep)
    thr = threshold_table(oof)
    cons = consistency_report(rows, oof, config.duration_target)
    trade = alpha_tradeoff(rows, tradeoff_alphas, config, k, min(seeds, 3)) if tradeoff_alphas else None
    fr = rep[(rep.band == "all") & (rep.label != "ALL")].set_index("label").FR
    summary["clip_fa_if_independent"] = round(1 - float(np.prod(1 - fr.fillna(0))), 3)
    oof.to_csv(out / "stage3_oof.csv", index=False); rep.to_csv(out / "stage3_report.csv", index=False)
    reg.to_csv(out / "stage3_regression.csv", index=False); thr.to_csv(out / "stage3_thresholds.csv", index=False)
    cons.to_csv(out / "stage3_consistency.csv", index=False)
    if trade is not None:
        trade.to_csv(out / "stage3_alpha_tradeoff.csv", index=False)
    modes.to_csv(out / "stage3_modes.csv", index=False)
    text = stage3_text(summary, table, reg, thr, cons, trade) + "\n\n== product modes (FR fixed; beta = max P(pass | wrong)) ==\n" \
        + modes.to_string(index=False)
    (out / "stage3_summary.txt").write_text(text, encoding="utf-8")
    return {"rows": rows, "oof": oof, "report": rep, "table": table, "regression": reg, "summary": summary,
            "thresholds": thr, "consistency": cons, "tradeoff": trade, "modes": modes,
            "judge": final, "judge_path": out / judge_name, "text": text}


def threshold_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Per label and band: which pool set the reject threshold, the FR bound it gives (alpha_eff), how often there
    was none (inf)."""
    j = oof.assign(band=np.where(pd.to_numeric(oof.age, errors="coerce") < 12, "child", "adult"))
    j = j[j.verdict != "not_judged"]
    rows = []
    for (lab, band), g in j.groupby(["label", "band"]):
        rows.append({"label": lab, "band": band, "level_reject": g.level_reject.mode().iat[0] if len(g) else "",
                     "alpha_eff_median": round(float(g.alpha_eff.median()), 4) if g.alpha_eff.notna().any() else np.nan,
                     "no_reject_threshold": round(float(np.isinf(g.t_reject.astype(float)).mean()), 3),
                     "level_accept": g.level_accept.mode().iat[0] if len(g) else ""})
    return pd.DataFrame(rows)


def alpha_tradeoff(rows: pd.DataFrame, alphas, config: JudgeConfig, k: int = 5, seeds: int = 3) -> pd.DataFrame:
    """Clip false alarm vs errors caught as the per-slot FR target changes (same CV, fewer seeds). The product
    decision: a clip-level false-alarm target of 4.4% over ~9 judged slots needs per-slot alpha near 0.5%."""
    import dataclasses
    out = []
    for a in alphas:
        cfg = dataclasses.replace(config, alpha=a, alpha_cap=max(config.alpha_cap, a) if a > config.alpha else a * 2)
        oof = cross_validate(rows, k, seeds, cfg, progress=False)
        rep = report(oof); r = rep[(rep.label == "ALL") & (rep.band == "adult")].iloc[0]
        cfa = clip_false_alarm_rate(oof)
        out.append({"alpha": a, "clip_false_alarm": round(cfa[0], 3), "cfa_lo": round(cfa[1], 3),
                    "cfa_hi": round(cfa[2], 3), "FR_adult": round(r.FR, 4), "caught_adult": round(r.caught, 3),
                    "coverage_adult": round(r.coverage, 3),
                    "qalqalah_caught": round(float(rep[(rep.label == "qalqalah") & (rep.band == "all")].caught.iloc[0]), 3)
                    if (rep.label == "qalqalah").any() else np.nan})
    return pd.DataFrame(out)


def stage3_text(summary: pd.DataFrame, table: pd.DataFrame, reg: pd.DataFrame, thr: pd.DataFrame | None = None,
                cons: pd.DataFrame | None = None, trade: pd.DataFrame | None = None) -> str:
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 40):
        return "\n".join([
            "== summary ==", summary.T.to_string(header=False), "",
            "== out-of-fold verdicts (mean over seeds; [Wilson 95%] on real n; AUC [speaker bootstrap]) ==",
            table.to_string(index=False), "",
            "== regression vs notebook ==", reg.to_string(index=False), "",
            *(["== reject thresholds (pool used, FR bound it gives) ==", thr.to_string(index=False), ""]
              if thr is not None else []),
            *(["== Stage 2 -> 3 consistency (same truth; flag = OOF AUC more than 0.03 below best raw feature) ==",
               cons.to_string(index=False), ""] if cons is not None else []),
            *(["== per-slot alpha vs clip false alarm and errors caught ==", trade.to_string(index=False), ""]
              if trade is not None else []),
            "FR = P(reject | correct), FA = P(accept | wrong), caught = P(reject | wrong), coverage = decided / "
            "judgeable. Children: thresholds from adult pools at the shift-robust level; an infinite threshold "
            "means no child verdict on that side (uncertain instead). '(max)' = the rule's own pool was too small "
            "for alpha, so rejects need a score above every calibration score: FR <= alpha_eff = 1/(n+1). "
            "clip_fa_if_independent = 1 - prod(1 - FR_label): with ~9 judged slots per clip, per-slot FR of 1% "
            "already gives ~9% clips with a false flag, so a clip-level target of 4.4% needs per-slot alpha ~0.5%."])


def load_stage2(stage2_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(long, clips, meta) from run_qdat's CSVs."""
    d = Path(stage2_dir)
    return (pd.read_csv(d / "stage2_long.csv"), pd.read_csv(d / "stage2_clips.csv", keep_default_na=False,
                                                            na_values=[""]).fillna({"error": "", "clip_flags": ""}),
            pd.read_csv(d / "stage2_meta.csv"))
