"""Merge slots that touch or overlap inside a word into one SlotGroup with shared boundaries."""
from __future__ import annotations

from ..text.alphabet import FRICATIVES, MADD_CHARS, PLOSIVES, SONORANTS
from ..text.reference import Reference
from .types import Boundary, Slot, SlotGroup


def boundary_kind(ch: str) -> str:
    """What starts at the boundary decides how it is found acoustically."""
    if ch in PLOSIVES:
        return "plosive_closure"       # silent closure, then release
    if ch in SONORANTS:
        return "sonorant"              # no silence: alignment + energy / spectral change
    if ch in MADD_CHARS:
        return "vowel_onset"
    if ch in FRICATIVES:
        return "frication_onset"
    return "vowel_onset"


def group_overlaps(ref: Reference, slots: list[Slot]) -> tuple[SlotGroup, ...]:
    """Union-find over slots in the same word whose unit ranges overlap or are adjacent. Each adjacent pair shares
    exactly one Boundary (id is per ayah and unit, so every slot touching it sees the same object)."""
    parent = list(range(len(slots)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for a in range(len(slots)):
        for b in range(a + 1, len(slots)):
            s, t = slots[a], slots[b]
            if s.word == t.word and s.units[0] <= t.units[1] and t.units[0] <= s.units[1]:
                parent[find(a)] = find(b)
    comps: dict[int, list[Slot]] = {}
    for i, s in enumerate(slots):
        comps.setdefault(find(i), []).append(s)
    groups = []
    for members in comps.values():
        members.sort(key=lambda s: (s.units[0], s.units[1], s.rule.value))
        bounds, seen = [], set()
        for s in members:
            for t in members:
                if s is not t and s.units[1] == t.units[0] and t.units[0] not in seen:
                    seen.add(t.units[0])
                    bounds.append(Boundary(f"{ref.key}:b{t.units[0]}", t.units[0],
                                           boundary_kind(ref.units[t.units[0]].char), s.id, t.id))
        gid = f"{ref.key}:g{members[0].units[0]}"
        groups.append(SlotGroup(gid, tuple(members), tuple(sorted(bounds, key=lambda b: b.unit))))
    return tuple(sorted(groups, key=lambda g: g.slots[0].units[0]))
