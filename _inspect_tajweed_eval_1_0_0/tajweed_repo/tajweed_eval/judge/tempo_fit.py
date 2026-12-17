"""Fit the tier-2 tempo scale (harakah per median short-vowel interval) on training clips and apply it.

Stage 2 sets tier-2 tempo = median short-vowel interval x VOWEL_TO_HARAKAH (a 1.6 placeholder). On training data the
tier-1 clips measure both quantities, so scale = median(unit_tier1 / median_vowel_interval). Applying it rescales the
tempo and every ratio on rows whose tempo came from tier 2 (directly, or as the prior a tier-3 chunk borrowed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..acoustic.tempo import VOWEL_TO_HARAKAH

RATIO_COLS = ("ratio_bounded", "ratio_soft", "ratio_voiced", "ratio_vit", "run_ratio",
              "ratio_bounded_local", "ratio_voiced_local")
MIN_CLIPS = 5


def fit_tier2_scale(clips: pd.DataFrame) -> tuple[float, int]:
    """(scale, n tier-1 clips used). Falls back to the placeholder when fewer than MIN_CLIPS tier-1 clips exist."""
    need = {"tempo_tier", "tempo_unit_s", "median_vowel_interval_s"}
    if not need <= set(clips):
        return VOWEL_TO_HARAKAH, 0
    c = clips.drop_duplicates("id") if "id" in clips else clips
    c = c[(c.tempo_tier == 1) & (c.median_vowel_interval_s > 0)]
    r = (c.tempo_unit_s / c.median_vowel_interval_s).replace([np.inf, -np.inf], np.nan).dropna()
    return (float(r.median()), len(r)) if len(r) >= MIN_CLIPS else (VOWEL_TO_HARAKAH, len(r))


def apply_tier2_scale(rows: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Rows need tempo_tier and tempo_conf; clip_tempo_tier (the whole passage's tier) if chunks were split."""
    out = rows.copy()
    if "tempo_tier" not in out or not np.isfinite(scale) or scale <= 0:
        return out
    clip_tier = out["clip_tempo_tier"] if "clip_tempo_tier" in out else out["tempo_tier"]
    hit = (out.tempo_tier == 2) | ((out.tempo_tier == 3) & (out.get("tempo_conf", 0) > 0) & (clip_tier == 2))
    # new unit / old unit, against the scale each row was actually computed with (1.6 before 0.5.1, 1.333 since)
    base = pd.to_numeric(out["vowel_to_harakah"], errors="coerce").fillna(1.6) if "vowel_to_harakah" in out \
        else pd.Series(1.6, index=out.index)
    f = (scale / base)[hit]
    if "tempo_unit_s" in out:
        out.loc[hit, "tempo_unit_s"] = out.loc[hit, "tempo_unit_s"] * f
    for c in RATIO_COLS:
        if c in out:
            out.loc[hit, c] = out.loc[hit, c] / f
    if "vowel_to_harakah" in out:
        out.loc[hit, "vowel_to_harakah"] = scale
    return out
