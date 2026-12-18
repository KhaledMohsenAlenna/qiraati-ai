"""Rules that exist only in a non-Hafs reading (Warsh's naql, taqlil, ...), kept out of the core `Rule` enum.

`Rule` is the Hafs rule set the frozen catalog, gates (44 rules) and Hafs calibration are built on; adding members to
it would change them. A reading plugin instead declares a `ReadingRule` and registers it here. A ReadingRule:

* is namespaced by its riwayah (`warsh.naql`) and never compares equal to a `Rule` or to a plain string, so every
  `s.rule in (Rule.X, ...)` branch in the core falls through to its default (for hypotheses: none, so the slot is
  `uncertain` and never judged until the reading registers its own hypotheses);
* carries what the catalog carries for a `Rule` (measure, Arabic name, tier ceiling, alternatives), so the catalog
  lookups (`info`, `name_ar`, `tier_ceiling`) can answer for it without it being in `CATALOG`;
* is hashable, so a reading's `Profile.allowed/expected` can be keyed by it;
* exposes `.value` (the id), so code that sorts or serialises by `s.rule.value` works unchanged.

Its tier ceiling defaults to provisional: nothing turns a reading rule red until it is calibrated."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .types import Measure, Rule

_ID = re.compile(r"^([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)$")
_TIERS = ("calibrated", "provisional", "not_assessable")


@dataclass(frozen=True)
class ReadingRule:
    id: str                                   # "<riwayah>.<name>", e.g. "warsh.naql"
    riwayah: str
    measure: Measure
    name_ar: str
    tier_ceiling: str = "provisional"
    alternatives: tuple = ()                  # named readings for identity rules, e.g. ("fath", "taqlil", "imalah")
    category: str = "reading"
    upstream: tuple = ()
    phoneme_identity: bool = False

    def __post_init__(self):
        m = _ID.match(self.id)
        if not m:
            raise ValueError(f"reading rule id {self.id!r} must look like '<riwayah>.<name>'")
        if m.group(1) != self.riwayah:
            raise ValueError(f"reading rule {self.id!r} is namespaced {m.group(1)!r} but declares riwayah "
                             f"{self.riwayah!r}")
        if self.riwayah == "hafs":
            raise ValueError("Hafs rules belong to the core Rule enum, not to ReadingRule")
        if not isinstance(self.measure, Measure):
            raise TypeError(f"{self.id}: measure must be a Measure, got {self.measure!r}")
        if self.tier_ceiling not in _TIERS:
            raise ValueError(f"{self.id}: tier_ceiling {self.tier_ceiling!r} not in {_TIERS}")

    @property
    def value(self) -> str:
        return self.id

    @property
    def rule(self) -> "ReadingRule":           # RuleInfo duck-typing: info(r).rule
        return self

    def __str__(self) -> str:
        return self.id


_TABLE: dict[str, ReadingRule] = {}
_RULE_VALUES = frozenset(r.value for r in Rule)


def register_reading_rule(rule: ReadingRule) -> ReadingRule:
    """Add a reading rule; registering the identical rule again is a no-op, a different one under the same id fails."""
    if not isinstance(rule, ReadingRule):
        raise TypeError(f"expected a ReadingRule, got {type(rule).__name__}")
    if rule.id in _RULE_VALUES:
        raise ValueError(f"{rule.id!r} collides with a core Rule value")
    old = _TABLE.get(rule.id)
    if old is not None and old != rule:
        raise ValueError(f"reading rule {rule.id!r} is already registered with a different definition")
    _TABLE[rule.id] = rule
    return rule


def unregister_reading_rule(rule_id: str) -> None:
    """For tests: remove a registration."""
    _TABLE.pop(rule_id, None)


def reading_rule(rule_id: str) -> ReadingRule:
    try:
        return _TABLE[str(rule_id)]
    except KeyError:
        raise KeyError(f"unknown reading rule {rule_id!r}") from None


def reading_rules(riwayah: str | None = None) -> tuple[ReadingRule, ...]:
    return tuple(r for r in _TABLE.values() if riwayah is None or r.riwayah == riwayah)


def resolve_rule(value) -> Rule | ReadingRule:
    """A `Rule`, a `ReadingRule`, or the string of either, as the rule object; anything else raises ValueError.
    A core `Rule` value always wins, so a Hafs string resolves exactly as `Rule(value)` did."""
    if isinstance(value, (Rule, ReadingRule)):
        return value
    try:
        return Rule(value)
    except ValueError:
        pass
    if str(value) in _TABLE:
        return _TABLE[str(value)]
    raise ValueError(f"{value!r} is neither a core Rule nor a registered reading rule")


__all__ = ["ReadingRule", "reading_rule", "reading_rules", "register_reading_rule", "resolve_rule",
           "unregister_reading_rule"]
