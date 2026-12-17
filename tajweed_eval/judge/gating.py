"""Quality gating before scoring and before calibration. A gated slot never gets a score, never enters a calibration
pool, and is reported as not_judged with its reason, so truncated or misaligned tails cannot move a threshold."""
from __future__ import annotations

from ..features.quality import (LAHN_JALI, NO_EVIDENCE, NOT_AUDIBLE, BOUNDARY_LOW, LEGACY_NO_HYPOTHESIS, TEMPO_IMPLAUSIBLE, LOW_ALIGNMENT, NO_HYPOTHESIS, TEMPO_PRIOR, TRUNCATED_END,
                                TRUNCATED_START, UNALIGNED_EDGE)

BLOCKING = frozenset({TRUNCATED_END, TRUNCATED_START, UNALIGNED_EDGE, NO_HYPOTHESIS, LEGACY_NO_HYPOTHESIS,
                      LOW_ALIGNMENT, LAHN_JALI, NOT_AUDIBLE, NO_EVIDENCE})
# extra blocks for durations: without a tempo or a trustworthy end boundary a length cannot be read in harakat
BLOCKING_BY_MEASURE = {"duration": frozenset({TEMPO_PRIOR, BOUNDARY_LOW, TEMPO_IMPLAUSIBLE})}


def parse_flags(value) -> frozenset:
    if value is None or (isinstance(value, float) and value != value):
        return frozenset()
    if isinstance(value, (set, frozenset, list, tuple)):
        return frozenset(value)
    return frozenset(f for f in str(value).split(",") if f)


def gate_reason(flags, measure: str) -> str:
    """'' when the slot may be judged, else the comma-joined blocking flags."""
    f = parse_flags(flags)
    hit = f & (BLOCKING | BLOCKING_BY_MEASURE.get(str(measure), frozenset()))
    return ",".join(sorted(hit))
