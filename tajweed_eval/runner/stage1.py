"""Stage 1 preview tables: the slots and overlap groups of each chunk of an ayah, read with given stops."""
from __future__ import annotations

import pandas as pd

from ..features import span_in_layer
from ..rules import group_overlaps, tag
from ..text import Reference, build_reference


def _layer(ref: Reference, first: int, last: int):
    return next((l for l in ref.phonetic if l.first_word == first and l.last_word == last), None)


def rule_table(ref: Reference, first: int, last: int, stop: bool = True) -> pd.DataFrame:
    """One row per slot: its letters, rule, allowed values, group and (if phonetized) its phonemes."""
    slots = tag(ref, first, last, stop)
    groups = group_overlaps(ref, slots)
    group_of = {s.id: g for g in groups for s in g.slots}
    layer = _layer(ref, first, last)
    rows = []
    for s in slots:
        a, b = ref.uthmani_span(s.units)
        sp = span_in_layer(ref, layer, s.units) if layer else None
        g = group_of.get(s.id)
        rows.append({"chunk": f"{first}-{last}", "word": s.word, "word_text": ref.words[s.word],
                     "letters": ref.uthmani[a:b], "rule": s.rule.value, "measure": s.measure.value,
                     "allowed": sorted(s.allowed) if s.allowed else None, "expected": s.expected,
                     "at_pause": s.at_pause, "group": g.id.rsplit(":", 1)[-1] if g else None,
                     "overlapping": bool(g and g.overlapping),
                     "phonemes": layer.phonemes[sp[0]:sp[1]] if sp else None, "slot_id": s.id})
    return pd.DataFrame(rows)


def group_table(ref: Reference, first: int, last: int, stop: bool = True) -> pd.DataFrame:
    """Overlapping groups only: which slots share frames and which boundary they share."""
    slots = tag(ref, first, last, stop)
    rows = []
    for g in group_overlaps(ref, slots):
        if not g.overlapping:
            continue
        rows.append({"chunk": f"{first}-{last}", "group": g.id.rsplit(":", 1)[-1],
                     "word_text": ref.words[g.slots[0].word], "rules": " + ".join(r.value for r in g.rules),
                     "boundaries": ", ".join(f"{b.kind}@unit{b.unit}" for b in g.boundaries)})
    return pd.DataFrame(rows, columns=["chunk", "group", "word_text", "rules", "boundaries"])


def preview(sura: int, aya: int, pause_after: tuple[int, ...] = (), phonetize: bool | None = None):
    """(Reference, slots table, groups table) for every chunk of the ayah read with stops after `pause_after`."""
    ref = build_reference(sura, aya, pause_after=pause_after, phonetize=phonetize)
    slots = pd.concat([rule_table(ref, v.first_word, v.last_word, v.stop) for v in ref.pause_variants],
                      ignore_index=True)
    groups = pd.concat([group_table(ref, v.first_word, v.last_word, v.stop) for v in ref.pause_variants],
                       ignore_index=True)
    return ref, slots, groups


def span_report(ref: Reference, first: int, last: int, stop: bool = True) -> pd.DataFrame:
    """Per slot of one chunk: letters, each character's phoneme mapping, the mapped phonemes, whether the expected
    pattern is there (hypotheses built from the mapped span) or only found by the letter-anchored fallback. Run it on
    the exact chunk Stage 2 aligns (for qdat: 5:109 words 7-14) to see why a slot gets no_hypothesis_span."""
    from ..features.extract import word_window
    from ..features.hypotheses import anchored_edits, slot_edits
    layer = _layer(ref, first, last)
    if layer is None:
        raise LookupError("no phonetic layer for this chunk (is quran-transcript installed?)")
    rows = []
    for s in tag(ref, first, last, stop):
        a, b = ref.uthmani_span(s.units)
        maps = [(ref.uthmani[c], layer.mappings[c - layer.char_offset]) for c in range(a, b)
                if 0 <= c - layer.char_offset < len(layer.mappings)]
        sp = span_in_layer(ref, layer, s.units)
        e = slot_edits(s, layer.phonemes, sp, ref.units[s.units[1] - 1].vowel, ref.units[s.units[0]].char) if sp else {}
        win = word_window(ref, layer, s.word)
        fb = {} if e or win is None else anchored_edits(s, layer.phonemes, win, ref.units[s.units[0]].char,
                                                         ref.units[s.units[1] - 1].vowel)
        rows.append({"word_text": ref.words[s.word], "rule": s.rule.value, "letters": ref.uthmani[a:b],
                     "char_maps": " ".join(f"{ch}:{m[0]}-{m[1]}{'x' if m[2] else ''}" for ch, m in maps),
                     "span": sp, "phonemes": layer.phonemes[sp[0]:sp[1]] if sp else None,
                     "word_phonemes": layer.phonemes[win[0]:win[1]] if win else None,
                     "hypotheses": ",".join(e) if e else "", "fallback": ",".join(fb) if fb else "",
                     "status": "ok" if e else "MISMATCH (sound found nearby)" if fb else "MISMATCH"})
    return pd.DataFrame(rows)


def mapping_audit(cases: dict | None = None) -> pd.DataFrame:
    """For every golden case (or {name: ((sura, aya), (first, last), _)}), what the mapping guard did on each chunk:
    method, mismatches before/after, consistent, and the residual anchors with their phoneme context."""
    if cases is None:
        from ..eval.golden.expectations import CASES as cases
    rows = []
    for name, ((sura, aya), (a, b), _) in cases.items():
        ref = build_reference(sura, aya, pause_after=tuple(p for p in (a - 1, b) if p >= 0), phonetize=True)
        for l in ref.phonetic:
            r = l.mapping_report
            rows.append({"case": name, "chunk": f"{l.first_word}-{l.last_word}",
                         "method": getattr(r, "method", ""), "before": getattr(r, "mismatches_before", None),
                         "after": getattr(r, "mismatches_after", None), "anchors": getattr(r, "n_anchors", None),
                         "consistent": getattr(r, "consistent", None),
                         "residual": " ".join(f"{c}@{i}:{sp}~{ctx}" for i, c, sp, ctx in getattr(r, "residual", ()))})
    return pd.DataFrame(rows)
