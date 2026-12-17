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

WARSH_PROFILE = "warsh_azraq"
HAFS_JUDGE = "judge.json"
WARSH_JUDGE = "judge_warsh_v1.json"


def judge_artifact(profile: str) -> str:
    """The judge filename for a profile name; Warsh has its own artifact."""
    return WARSH_JUDGE if profile == WARSH_PROFILE else HAFS_JUDGE


def calibrate_warsh(long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame,
                    out_dir: str | Path = "stage3_warsh_out", *, k: int = 5, seeds: int = 10,
                    config: JudgeConfig | None = None, tradeoff_alphas: tuple = (),
                    progress: bool = True) -> dict:
    """Fit and export a Warsh judge to ``judge_warsh_v1.json`` beside the Hafs ``judge.json``.

    The returned mapping is :func:`tajweed_eval.runner.stage3.run_stage3`'s result plus
    ``judge_path``.  Callers are responsible for supplying Stage 2 rows produced for the Warsh
    reading; this function only guarantees that the profile, metadata, and artifact path are
    Warsh-specific.
    """
    out = Path(out_dir)
    result = run_stage3(
        long, clips, meta, out_dir=out, config=config or QDAT_CONFIG, k=k, seeds=seeds,
        progress=progress, tradeoff_alphas=tradeoff_alphas, recitation_profile=WARSH_PROFILE,
        judge_name=WARSH_JUDGE,
        judge_info={"product": "qiraati", "recitation_profile": WARSH_PROFILE},
    )
    result["judge_path"] = out / WARSH_JUDGE
    return result


def calibrate_warsh_from_stage2(stage2_dir: str | Path, out_dir: str | Path = "stage3_warsh_out",
                                **kwargs) -> dict:
    """Load Stage 2 CSVs and calibrate the Warsh judge."""
    return calibrate_warsh(*load_stage2(stage2_dir), out_dir=out_dir, **kwargs)


__all__ = ["HAFS_JUDGE", "WARSH_JUDGE", "WARSH_PROFILE", "calibrate_warsh",
           "calibrate_warsh_from_stage2", "judge_artifact"]
