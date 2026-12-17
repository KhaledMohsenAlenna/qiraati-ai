"""Harakah unit without circularity: measured on light syllables (consonant + short vowel), never on the madds that
are being judged. Tier 1 syllable rate; tier 2 short-vowel onsets; tier 3 a global prior."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ctc import Alignment
from .vocab import HARAKAT, MADD_TOKENS, is_consonant

GLOBAL_PRIOR_S = 0.19            # qdat_bench mean (Stage 1 notebook)
VOWEL_TO_HARAKAH = 1.333         # tier-2 scale: harakah / (vowel onset -> next onset). Median over 155 tier-1 qdat_bench
                                 # clips (IQR 0.25); was a 1.6 placeholder. Stage 3 still refits it inside each fold.
MIN_TIER1, MIN_TIER2 = 6, 4
HARAKAH_MIN_S, HARAKAH_MAX_S = 0.10, 0.50   # plausible harakah: fast hadr to slow tahqiq; outside -> durations not judged
LOCAL_K, LOCAL_N0 = 6, 4                    # nearest light syllables used locally; shrinkage toward the clip tempo


@dataclass(frozen=True)
class Tempo:
    unit_s: float
    tier: int                    # 1 syllable rate, 2 short-vowel fallback, 3 global prior
    confidence: float            # 0..1
    n: int                       # intervals used


def _conf(x: np.ndarray, n_min: int) -> float:
    if len(x) < 2:
        return 0.0
    q1, q3 = np.percentile(x, [25, 75]); spread = (q3 - q1) / max(np.median(x), 1e-9)
    return float(np.clip(1 - spread, 0, 1) * min(1.0, len(x) / (2 * n_min)))


def light_syllables(al: Alignment) -> list[tuple[float, float]]:
    """(midpoint s, interval s) for each light syllable: onset of a consonant to onset of the next consonant, when
    only one short vowel lies between them and the next consonant is not a repeat (no geminate, madd, ghunna)."""
    tok, out = al.tokens, []
    cons = [k for k, t in enumerate(tok) if is_consonant(t)]
    for a, b in zip(cons, cons[1:]):
        between = tok[a + 1:b]
        if len(between) == 1 and between in HARAKAT and tok[b] != tok[a]:
            ta, tb = al.onset(a), al.onset(b)
            if ta is not None and tb is not None and tb > ta:
                out.append(((ta + tb) / 2 / al.fps, (tb - ta) / al.fps))
    return out


def light_syllable_intervals(al: Alignment) -> np.ndarray:
    return np.asarray([d for _, d in light_syllables(al)])


def plausible(unit_s: float) -> bool:
    return HARAKAH_MIN_S <= unit_s <= HARAKAH_MAX_S


def local_unit(al: Alignment, t: float, clip: "Tempo") -> float:
    """Harakah near time t: median of the LOCAL_K nearest light syllables, shrunk toward the clip's own unit with
    weight n / (n + LOCAL_N0). Readers speed up and slow down within an ayah; a madd is measured against the pace
    around it. Without tier-1 syllables it is just the clip unit."""
    if clip.tier != 1 or not np.isfinite(t):
        return clip.unit_s
    syl = light_syllables(al)
    if not syl:
        return clip.unit_s
    near = sorted(syl, key=lambda x: abs(x[0] - t))[:LOCAL_K]
    n = len(near); w = n / (n + LOCAL_N0)
    return float(w * np.median([d for _, d in near]) + (1 - w) * clip.unit_s)


def short_vowel_intervals(al: Alignment) -> np.ndarray:
    out = []
    for k, t in enumerate(al.tokens[:-1]):
        if t in HARAKAT and al.tokens[k + 1] not in MADD_TOKENS:
            ta, tb = al.onset(k), al.onset(k + 1)
            if ta is not None and tb is not None and tb > ta:
                out.append((tb - ta) / al.fps)
    return np.asarray(out)


def estimate_tempo(al: Alignment, session_prior: Tempo | None = None) -> Tempo:
    x = light_syllable_intervals(al)
    if len(x) >= MIN_TIER1:
        return Tempo(float(np.median(x)), 1, _conf(x, MIN_TIER1), len(x))
    v = short_vowel_intervals(al)
    if len(v) >= MIN_TIER2:
        return Tempo(float(np.median(v) * VOWEL_TO_HARAKAH), 2, 0.6 * _conf(v, MIN_TIER2), len(v))
    if session_prior is not None and session_prior.tier < 3:
        return Tempo(session_prior.unit_s, 3, 0.5 * session_prior.confidence, 0)
    return Tempo(GLOBAL_PRIOR_S, 3, 0.0, 0)
