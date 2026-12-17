"""RuleSpec: the contract every rule family fulfils for the later layers."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..text.reference import Reference
from .profiles import HAFS_SHATIBIYYA, Profile
from .tagger import tag
from .types import GHUNNA_RULES, MADD_RULES, QALQALA_RULES, Hypothesis, Measure, Rule, Slot

DURATION_CANDIDATES = (1, 2, 3, 4, 5, 6)     # harakat; anything outside `allowed` is an error hypothesis
IDENTITY_ALTERNATIVES = {
    Rule.IKHFA: ("ikhfa", "izhar"), Rule.IQLAB: ("iqlab", "izhar"), Rule.IDGHAM_GHUNNA: ("idgham", "izhar"),
    Rule.IKHFA_SHAFAWI: ("ikhfa", "izhar"), Rule.IDGHAM_SHAFAWI: ("idgham", "izhar"),
}
SIFA_ALTERNATIVES = {
    Rule.NOON_MOSHADDADAH: ("ghunna_complete", "ghunna_partial", "no_ghunna"),
    Rule.MEEM_MOSHADDADAH: ("ghunna_complete", "ghunna_partial", "no_ghunna"),
    Rule.QALQALA_SUGHRA: ("qalqala", "none", "full_vowel"),
    Rule.QALQALA_KUBRA: ("qalqala", "none", "full_vowel"),
}


@runtime_checkable
class RuleSpec(Protocol):
    id: str
    measure: Measure
    depends_on: tuple[str, ...]
    def tag(self, ref: Reference, first_word: int = 0, last_word: int | None = None, stop: bool = True,
            profile: Profile = HAFS_SHATIBIYYA) -> list[Slot]: ...
    def hypotheses(self, slot: Slot, profile: Profile = HAFS_SHATIBIYYA) -> list[Hypothesis]: ...
    def features(self, slot: Slot, ctx) -> object: ...


class _Family:
    rules: frozenset = frozenset()

    def __init__(self, id: str, measure: Measure, depends_on: tuple[str, ...] = ()):
        self.id, self.measure, self.depends_on = id, measure, depends_on

    def tag(self, ref, first_word=0, last_word=None, stop=True, profile=HAFS_SHATIBIYYA):
        return [s for s in tag(ref, first_word, last_word, stop, profile) if s.rule in self.rules]

    def features(self, slot, ctx):
        raise NotImplementedError("Stage 2: implemented in tajweed_eval.features")


class MaddSpec(_Family):
    rules = frozenset(MADD_RULES)

    def hypotheses(self, slot, profile=HAFS_SHATIBIYYA):
        return [Hypothesis(slot.id, f"{n}_harakat", n, n in slot.allowed) for n in DURATION_CANDIDATES]


class TashdeedSpec(MaddSpec):
    rules = frozenset({Rule.TASHDEED})

    def hypotheses(self, slot, profile=HAFS_SHATIBIYYA):
        return [Hypothesis(slot.id, "doubled", 2, True), Hypothesis(slot.id, "single", 1, False)]


class GhunnaSpec(_Family):
    rules = frozenset(GHUNNA_RULES)

    def hypotheses(self, slot, profile=HAFS_SHATIBIYYA):
        alts = IDENTITY_ALTERNATIVES.get(slot.rule) or SIFA_ALTERNATIVES[slot.rule]
        return [Hypothesis(slot.id, a, a, i == 0) for i, a in enumerate(alts)]


class QalqalaSpec(GhunnaSpec):
    rules = frozenset(QALQALA_RULES)


REGISTRY: tuple[RuleSpec, ...] = (
    MaddSpec("madd", Measure.DURATION, depends_on=("qalqala", "tashdeed", "ghunna")),
    TashdeedSpec("tashdeed", Measure.DURATION, depends_on=("ghunna",)),
    GhunnaSpec("ghunna", Measure.IDENTITY),
    QalqalaSpec("qalqala", Measure.SIFA),
)
