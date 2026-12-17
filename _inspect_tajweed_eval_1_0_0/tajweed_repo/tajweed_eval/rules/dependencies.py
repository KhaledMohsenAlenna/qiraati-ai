"""Root-cause table: a wrong letter outranks sifat, sifat outrank durations. One mistake -> one correction."""
from __future__ import annotations

from dataclasses import dataclass

from .types import Measure, SlotGroup

# lower = upstream. A failure upstream suppresses every downstream verdict it shares sound with.
PRIORITY = {"letter": 0, Measure.IDENTITY: 1, Measure.SIFA: 2, Measure.DURATION: 3, Measure.NONE: 9}


@dataclass(frozen=True)
class Suppression:
    slot_id: str
    root_cause: str      # "lahn_jali:w<word>" or the id of the upstream slot that failed


def resolve(groups: tuple[SlotGroup, ...], failed: set[str], jali_words: set[int] = frozenset()) -> dict[str, Suppression]:
    """`failed`: ids of slots judged wrong; `jali_words`: words with a major (letter or haraka) error.
    Returns the slots whose verdicts must be withheld and why.
    1. A word with lahn jali suppresses every tajweed slot in it.
    2. Inside a group (slots sharing sound), a failed slot suppresses every slot of lower priority."""
    out: dict[str, Suppression] = {}
    for g in groups:
        for s in g.slots:
            if s.word in jali_words:
                out[s.id] = Suppression(s.id, f"lahn_jali:w{s.word}")
        roots = sorted((s for s in g.slots if s.id in failed and s.id not in out), key=lambda s: PRIORITY[s.measure])
        for r in roots:
            for s in g.slots:
                if s.id != r.id and s.id not in out and PRIORITY[s.measure] > PRIORITY[r.measure]:
                    out[s.id] = Suppression(s.id, r.id)
    return out
