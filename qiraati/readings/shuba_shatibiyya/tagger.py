"""Shu'bah tagger: the shared core and extended taggers on Shu'bah's text, minus Hafs's saktat, plus one slot per
variation point (farsh word, idraj, muqatta'at imala).

Because the farsh is in the text, the shared taggers already derive what follows from it: in 48:10 the lam of the
Name after عَلَيْهِ is tagged tarqeeq; مَن رَّاقٍ and بَل رَّانَ get their idgham slots; ءَأَعْجَمِىٌّ and مُجْرَىٰهَا no
longer carry tasheel / imalah."""
from __future__ import annotations

import unicodedata

from tajweed_eval.rules import Rule, Slot
from tajweed_eval.rules.dispatch import ChunkContext, register_hypotheses, register_tagger, tag_core, tag_extended_core

from . import farsh
from . import rules as R

HAFS_ONLY = {Rule.SAKT}          # Hafs's four saktat: Shu'bah reads on (idraj slots below)
# idraj points inside one ayah: (sura, aya) -> (word before the sakt, word after)
IDRAJ_POINTS = {(36, 52): (5, 6), (75, 27): (1, 2), (83, 14): (1, 2)}


def _slot(ref, rule, units, note: str, at_pause: bool = False) -> Slot:
    u = ref.units[units[0]]
    return Slot(id=f"{ref.key}:w{u.word}:u{units[0]}:{rule.value}", rule=rule, measure=rule.measure,
                sura=ref.sura, aya=ref.aya, word=u.word, units=units, allowed=frozenset({rule.alternatives[0]}),
                expected=rule.alternatives[0], at_pause=at_pause, note=note)


def _ends_differently_only(e: farsh.FarshEdit) -> bool:
    """True when the Hafs and Shu'bah words differ only in the marks of their last letter: at a stop both are read
    alike (the final vowel and silah fall away), so there is nothing to hear."""
    i = next((k for k, (x, y) in enumerate(zip(e.hafs, e.shuba)) if x != y), min(len(e.hafs), len(e.shuba)))
    tail = e.hafs[i:] + e.shuba[i:]
    return all(unicodedata.category(c) in ("Mn", "Lm") for c in tail)


def shuba_core(ref, first_word, last_word, stop, profile):
    return tag_core(ref, first_word, last_word, stop, profile)


def shuba_extended(ref, first_word, last_word, stop, profile):
    last = len(ref.words) - 1 if last_word is None else last_word
    slots = [s for s in tag_extended_core(ref, first_word, last_word, stop, profile) if s.rule not in HAFS_ONLY]
    ctx = ChunkContext(ref, first_word, last, stop)
    for e in farsh.edits_for(ref.sura, ref.aya):
        if e.kind != "farsh" or not first_word <= e.word <= last:
            continue
        if ctx.at_pause(e.word) and _ends_differently_only(e):
            continue
        a, b = ref.word_spans[e.word]
        slots.append(_slot(ref, R.FARSH, (a, b), f"hafs: {e.hafs} | shuba: {e.shuba} | {e.note_en}",
                           at_pause=ctx.at_pause(e.word)))
    pt = IDRAJ_POINTS.get((ref.sura, ref.aya))
    if pt is not None and first_word <= pt[0] and pt[1] <= last and not ctx.at_pause(pt[0]):
        a = ctx.last_pronounced(pt[0])
        b = ref.word_spans[pt[1]][1]
        if a is not None:
            slots.append(_slot(ref, R.IDRAJ, (a, b), "reading on without Hafs's sakt"
                               + ("; with idgham" if (ref.sura, ref.aya) != (36, 52) else "")))
    letters = farsh.MUQATTAAT_IMALA.get((ref.sura, ref.aya))
    if letters and first_word == 0:
        a, b = ref.word_spans[0]
        for i in range(a, b):
            if ref.units[i].char in letters:
                slots.append(_slot(ref, R.IMALA, (i, i + 1), f"imala of the letter name {ref.units[i].char}"))
    return sorted(slots, key=lambda s: (s.units[0], s.rule.value))


def _variation(slot, ph, span, unit_vowel=None, letter=None) -> dict:
    """canonical (Shu'bah, as phonetized) vs the Hafs reading of the same span, from the recorded alternatives."""
    from .phonetizer import alternatives
    a, b = span
    ops = [(i1, i2, t) for i1, i2, t in alternatives(ph) if a <= i1 and i2 <= b and (i1 < i2 or a <= i1 <= b)]
    if not ops:
        return {}
    seg, out, pos = ph[a:b], [], a
    for i1, i2, t in sorted(ops):
        out.append(ph[pos:i1]); out.append(t); pos = i2
    out.append(ph[pos:b])
    alt = "".join(out)
    if alt == seg:
        return {}
    canon, other = slot.rule.alternatives[0], slot.rule.alternatives[1]
    return {canon: (a, b, seg), other: (a, b, alt)}


def register() -> None:
    """Register Shu'bah's reading rules, taggers and hypotheses (idempotent)."""
    R.register_all()
    register_tagger(R.RIWAYAH, core=shuba_core, extended=shuba_extended, replace=True)
    for r in R.RULES:
        register_hypotheses(r.value, _variation)


__all__ = ["IDRAJ_POINTS", "register", "shuba_core", "shuba_extended"]
