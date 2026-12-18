"""Riwayah -> rule tagger lookup.

Hafs is built in and never goes through this table: `tag()` / `tag_extended()` run the Hafs taggers directly when
`ref.riwayah == "hafs"`, exactly as before. Any other riwayah is looked up here; a riwayah with no registered tagger
raises the same NotImplementedError the core raised before the table existed.

A reading plugin registers its taggers once, at import:

    from tajweed_eval.rules.dispatch import register_tagger, tag_core

    def warsh_core(ref, first_word, last_word, stop, profile):
        slots = tag_core(ref, first_word, last_word, stop, profile)   # shared madd / ghunna / qalqala tagging
        ...                                                         # Warsh overrides and Warsh-only slots
        return slots

    register_tagger("warsh", core=warsh_core, extended=warsh_extended)

`tag_core` / `tag_extended_core` are the Hafs tagging bodies without the riwayah guard, exposed as the public
plug-in interface: they emit core `Rule` slots with the allowed / expected values of the profile passed in."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .context import ChunkContext   # re-exported: plug-ins navigate a chunk exactly as the core taggers do

TaggerFn = Callable[..., list]          # (ref, first_word, last_word, stop, profile) -> list[Slot]
BUILT_IN = "hafs"


@dataclass(frozen=True)
class TaggerEntry:
    riwayah: str
    core: TaggerFn
    extended: TaggerFn | None = None    # None: the reading has no extended rules yet (tag_all returns core only)


_TAGGERS: dict[str, TaggerEntry] = {}


def _norm(riwayah: str) -> str:
    return str(riwayah).strip().lower()


def register_tagger(riwayah: str, core: TaggerFn, extended: TaggerFn | None = None, *,
                    replace: bool = False) -> TaggerEntry:
    r = _norm(riwayah)
    if r == BUILT_IN:
        raise ValueError("the Hafs taggers are built in and cannot be registered or replaced")
    if not callable(core) or (extended is not None and not callable(extended)):
        raise TypeError("taggers must be callables (ref, first_word, last_word, stop, profile) -> list[Slot]")
    if r in _TAGGERS and not replace:
        raise ValueError(f"a tagger for riwayah {r!r} is already registered (pass replace=True to swap it)")
    _TAGGERS[r] = entry = TaggerEntry(r, core, extended)
    return entry


def unregister_tagger(riwayah: str) -> None:
    """For tests: remove a registration."""
    _TAGGERS.pop(_norm(riwayah), None)


def get_tagger(riwayah: str) -> TaggerEntry:
    r = _norm(riwayah)
    if r not in _TAGGERS:
        raise NotImplementedError(f"rule tagging for riwayah {riwayah!r} is not implemented")
    return _TAGGERS[r]


def registered() -> tuple[str, ...]:
    return (BUILT_IN, *sorted(_TAGGERS))


def _check(ref, profile) -> None:
    if profile is None or ref.riwayah != profile.riwayah:
        raise ValueError(f"tag_core needs the reading's own profile (reference riwayah {ref.riwayah!r}, "
                         f"profile {getattr(profile, 'name', None)!r})")


def tag_core(ref, first_word: int, last_word: int | None, stop: bool, profile) -> list:
    """The shared core tagging (madd, ghunna, qalqala, tashdeed, muqatta'at) for any riwayah's reference, with the
    allowed / expected values of `profile` (required: there is no Hafs default here)."""
    from .tagger import _tag_core
    _check(ref, profile)
    return _tag_core(ref, first_word, last_word, stop, profile)


def tag_extended_core(ref, first_word: int, last_word: int | None, stop: bool, profile) -> list:
    """The shared extended tagging (izhar, idgham kinds, lam, hamzat al-wasl, heavy/light, ...) for any riwayah."""
    from .extended import _tag_extended_core
    _check(ref, profile)
    return _tag_extended_core(ref, first_word, last_word, stop, profile)


def register_hypotheses(rule_id: str, fn) -> None:
    """Competing readings for a reading's own rule: fn(slot, phonemes, span, unit_vowel, letter) -> {label: (start,
    end, replacement)}, first entry canonical (no-op). Without this a ReadingRule has no hypotheses and is never scored.
    Core Rule values are refused, so Hafs hypotheses never change."""
    from ..features.hypotheses import register_reading_hypotheses
    register_reading_hypotheses(rule_id, fn)


def register_family(rule_id: str, fam: str) -> None:
    """Score a reading's own rule with an existing scorer family (e.g. 'madd'). Core Rule values are refused."""
    from ..judge.scorers import register_reading_family
    register_reading_family(rule_id, fam)


__all__ = ["BUILT_IN", "ChunkContext", "TaggerEntry", "get_tagger", "register_family", "register_hypotheses",
           "register_tagger", "registered", "tag_core", "tag_extended_core", "unregister_tagger"]
