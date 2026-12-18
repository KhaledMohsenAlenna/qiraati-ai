"""Calibration and artifact naming for the Qiraati riwayah profiles.

Hafs and Warsh judges are deliberately separate artifacts: a judge fitted on Hafs rows must never
be served as a Warsh judge.  This module owns the artifact names and the Warsh calibration entry
point, reusing the shared Stage 3 machinery and the shared acoustic backbone.

The Warsh path re-derives every shared slot's allowed/expected values from
:data:`tajweed_eval.rules.WARSH_AZRAQ`; Warsh-only rules (Naql, Ibdal, Taqlil) remain
``provisional`` and are never turned into red verdicts by this calibration step.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tajweed_eval.judge import JudgeConfig
from tajweed_eval.runner.stage3 import QDAT_CONFIG, load_stage2, run_stage3

from . import registry

WARSH_PROFILE = "warsh_azraq"
HAFS_JUDGE = registry.HAFS_JUDGE
WARSH_JUDGE = registry.judge_artifact(WARSH_PROFILE)


class JudgeTargetError(ValueError):
    """A judge artifact would be written or read under the wrong reading's name."""


def canonical_profile(profile) -> str:
    """The canonical profile name for a name, an alias ('hafs_shatibiyyah', 'Hafs-Tayyibah') or a Profile, from the
    qiraati registry. Unknown names raise instead of falling back to Hafs."""
    return registry.canonical_name(profile)


def judge_artifact(profile) -> str:
    """The judge filename for a profile (any alias), from the registry. A reading without one (planned) raises
    rather than silently getting the Hafs judge."""
    try:
        return registry.judge_artifact(profile)
    except LookupError as e:
        if isinstance(e, KeyError):
            raise
        raise JudgeTargetError(str(e)) from None


def check_judge_target(profile, judge_name: str) -> None:
    """Refuse a judge filename that does not belong to the profile's riwayah: above all, a non-Hafs judge written
    as judge.json, where it would replace (or be served as) the Hafs judge."""
    want = judge_artifact(profile)
    if judge_name != want:
        raise JudgeTargetError(f"profile {canonical_profile(profile)!r} must write {want!r}, not {judge_name!r}"
                               + (" (judge.json is reserved for Hafs)" if judge_name == HAFS_JUDGE else ""))


def calibrate_warsh(long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame,
                    out_dir: str | Path = "stage3_warsh_out", *, k: int | str = 5, seeds: int = 10,
                    config: JudgeConfig | None = None, tradeoff_alphas: tuple = (),
                    progress: bool = True, rows: pd.DataFrame | None = None, split=None, part: str = "dev",
                    unseal: bool = False) -> dict:
    """Fit and export a Warsh judge to ``judge_warsh_v1.json`` beside the Hafs ``judge.json``.

    The returned mapping is :func:`tajweed_eval.runner.stage3.run_stage3`'s result plus
    ``judge_path``.  Callers are responsible for supplying Stage 2 rows produced for the Warsh
    reading; this function only guarantees that the profile, metadata, and artifact path are
    Warsh-specific.

    Speaker independence is enforced before anything is fitted: meta must name readers (not clips) and hold at
    least ``k`` of them; ``k="loso"`` runs Leave-One-Speaker-Out. Writing the judge does NOT change any rule's
    status: every Warsh rule stays ``uncalibrated_drill_only`` in the registry until a reviewed promotion
    (qiraati/readings/warsh_azraq/CALIBRATION.md).

    ``rows``: labelled rows from ``qiraati.warsh_stage2.join_labels`` (blind labels by slot_id); Tier C and two-hamza
    rows are refused. ``split`` / ``part`` / ``unseal``: the sealed reader split (``warsh_split``); the held-out
    readers are opened once (the core leaves a marker and warns on a second opening).
    """
    from tajweed_eval.runner.stage2 import with_readers
    from .readings.warsh_azraq.calibration_plan import TIERS, SpeakerLeakError, assert_speaker_independent
    check_judge_target(WARSH_PROFILE, WARSH_JUDGE)
    out = Path(out_dir)
    if (out / HAFS_JUDGE).exists():
        raise JudgeTargetError(f"{out} holds a Hafs {HAFS_JUDGE}; write the Warsh judge to its own directory")
    folds = assert_speaker_independent(with_readers(meta), k)
    if rows is not None:
        from .readings.warsh_azraq.tagger import register
        from .warsh_stage2 import NOT_IN_V1
        register()                                       # Warsh rule ids must resolve when the profile is applied
        deferred = sorted(set(rows["rule"]) & NOT_IN_V1)
        if deferred:
            raise ValueError(f"rows hold rules deferred from v1 calibration: {deferred}")
        if (rows["speaker"].astype(str) == rows["id"].astype(str)).all():
            raise SpeakerLeakError("rows name clips as speakers")
        assert_speaker_independent(rows.assign(id=rows["id"]), k)
    result = run_stage3(
        long, clips, meta, out_dir=out, config=config or QDAT_CONFIG, k=folds, seeds=seeds,
        progress=progress, tradeoff_alphas=tradeoff_alphas, recitation_profile=WARSH_PROFILE,
        judge_name=WARSH_JUDGE, rows=rows, split=split, part=part, unseal=unseal,
        judge_info={"product": "qiraati", "recitation_profile": WARSH_PROFILE,
                    "split": "loso" if k == "loso" else f"{folds}-fold speaker-grouped",
                    "rule_status": "uncalibrated_drill_only (promotion is a reviewed step)",
                    "tiers": {t: list(v["rules"]) for t, v in TIERS.items()}},
    )
    result["judge_path"] = out / WARSH_JUDGE
    return result


def calibrate_warsh_from_stage2(stage2_dir: str | Path, out_dir: str | Path = "stage3_warsh_out",
                                **kwargs) -> dict:
    """Load Stage 2 CSVs and calibrate the Warsh judge."""
    return calibrate_warsh(*load_stage2(stage2_dir), out_dir=out_dir, **kwargs)


__all__ = ["HAFS_JUDGE", "WARSH_JUDGE", "WARSH_PROFILE", "JudgeTargetError", "calibrate_warsh",
           "calibrate_warsh_from_stage2", "canonical_profile", "check_judge_target", "judge_artifact"]
