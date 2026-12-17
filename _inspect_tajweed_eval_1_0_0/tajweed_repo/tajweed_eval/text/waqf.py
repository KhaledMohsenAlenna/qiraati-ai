"""Permitted stops from the Mushaf's pause marks (M1). A stop changes what is said (waqf forms, madd at a stop,
ibtida on the next word), so at every permitted stop both the waqf and the wasl reading are valid and the
acoustic layer decides which one the reader chose (acoustic/waqf.py)."""
from __future__ import annotations

from dataclasses import dataclass

from .uthmani import Tokens

# Madina Mushaf pause marks (U+06D6..U+06DB)
MARKS = {
    "ۖ": ("sila_awla", True, 0.4),      # صلى: continuing preferred, stopping permitted
    "ۗ": ("qila_awla", True, 0.6),      # قلى: stopping preferred
    "ۘ": ("lazim", True, 0.9),          # م: stop required for the meaning
    "ۙ": ("mamnu", False, 0.05),        # لا: do not stop here
    "ۚ": ("jaiz", True, 0.5),           # ج: either
    "ۛ": ("muanaqa", True, 0.5),        # ∴ ∴: stop at one of the pair, not both
}


# quran-transcript 0.7.2's Uthmani text carries no pause marks, so marks are read from the text when present (Tanzil
# with marks) and otherwise from this table (sura, aya) -> ((word, mark), ...). Extend it from a marked Mushaf text.
KNOWN_MARKS = {
    (5, 109): ((10, "ۖ"),),
    (2, 4): ((4, "ۚ"),),        # (verify) the golden set's dynamic stop after إِلَيْكَ
    (30, 4): ((2, "ۗ"), (8, "ۚ")),   # (verify)
}


@dataclass(frozen=True)
class PermittedStop:
    word: int
    mark: str
    kind: str
    permitted: bool
    prior_waqf: float       # prior P(reader stops here), used when the audio is ambiguous


def stops(tokens: Tokens, key: tuple | None = None) -> list[PermittedStop]:
    """Every pause mark inside the ayah (the ayah end is always a permitted stop and is not listed). key=(sura, aya)
    looks the marks up in KNOWN_MARKS when the text has none."""
    out = []
    last = len(tokens.words) - 1
    marks = tokens.pause_marks or (KNOWN_MARKS.get(tuple(key), ()) if key else ())
    for w, m in marks:
        if m in MARKS and w < last:
            kind, ok, prior = MARKS[m]
            out.append(PermittedStop(w, m, kind, ok, prior))
    return out


def permitted_stops(tokens: Tokens, key: tuple | None = None) -> list[PermittedStop]:
    return [s for s in stops(tokens, key) if s.permitted]


def candidate_stop(word: int, tokens: Tokens, key: tuple | None = None) -> PermittedStop:
    """A stop the reader made where the Mushaf has no mark: scored like any other, with a low prior; at a لا mark
    it is reported as a discouraged stop (a practice hint, never a tajweed error)."""
    for s in stops(tokens, key):
        if s.word == word:
            return s
    return PermittedStop(word, "", "unmarked", True, 0.2)
