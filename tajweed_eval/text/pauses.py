"""Stop/continue variants of a passage and the starting vowel of hamzat al-wasl (ibtida)."""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .alphabet import DAMMA, HAMZAT_WASL, PAUSE_MARKS
from .uthmani import tokenize


@dataclass(frozen=True)
class PauseVariant:
    """Read words [first_word, last_word] of the ayah: start there (ibtida), stop after last_word (waqf) if `stop`."""
    first_word: int
    last_word: int
    ibtida_prefix: str = ""     # "", "ءَ", "ءِ" or "ءُ": the vowel given to a word-initial hamzat al-wasl
    stop: bool = True


@lru_cache(maxsize=1)
def _wasl_lists() -> dict[str, frozenset[str]]:
    d = json.loads((Path(__file__).parent / "data" / "begin_with_hamzat_wasl.json").read_text(encoding="utf-8"))
    return {k: frozenset(_norm(w) for w in v) for k, v in d.items()}


def _norm(w: str) -> str:
    """Canonical order of combining marks (shadda + fatha typed either way compares equal)."""
    return unicodedata.normalize("NFC", w)


def ibtida_prefix(word: str) -> str:
    """Vowel for starting on `word` (Uthmani, as written). Nouns in the list take kasra; listed verbs take damma when
    their third letter has an original damma, else kasra; everything else (the definite article) takes fatha."""
    w = _norm("".join(c for c in word if c not in PAUSE_MARKS))
    if not w.startswith(HAMZAT_WASL):
        return ""
    L = _wasl_lists()
    if w in L["verbs_nouns_inter"] or w in L["nouns"]:
        return "ءِ"
    if w in L["verbs"]:
        if w in L["damma_aarida_verbs"]:
            return "ءِ"
        units = tokenize(w).units
        return "ءُ" if len(units) > 2 and DAMMA in units[2].marks else "ءِ"
    return "ءَ"


def pause_variants(words: tuple[str, ...], pause_after: tuple[int, ...] = ()) -> tuple[PauseVariant, ...]:
    """Split an ayah into chunks that end after each word index in `pause_after` (and at the ayah's end)."""
    ends = sorted({p for p in pause_after if 0 <= p < len(words) - 1}) + [len(words) - 1]
    out, first = [], 0
    for last in ends:
        out.append(PauseVariant(first, last, ibtida_prefix(words[first]), True))
        first = last + 1
    return tuple(out)
