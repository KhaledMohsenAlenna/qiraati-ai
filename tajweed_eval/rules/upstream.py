"""quran-transcript's own tajweed tags, mapped onto our 44 rules (M1), and a cross-check against our tagger.

Upstream rule pivots are taken in phoneme space and mapped back to Uthmani characters through *our repaired*
character -> phoneme mappings (text/mapping_check.py), so a drift in quran-transcript's mapping cannot move a rule
onto a neighbouring letter. Where the phoneme pivot has no surviving character (a deleted letter, a zero-width
waqf tag), upstream's own Uthmani pivot is used and the span is marked `uth_fallback`."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..text.reference import PhoneticLayer, Reference
from .catalog import CATALOG, rules_for_upstream
from .types import MEASURE, Rule


@dataclass(frozen=True)
class UpstreamSpan:
    type_name: str
    rules: tuple            # candidate Rules (catalog)
    units: tuple            # [start, end) unit range in the ayah
    word: int
    source: str             # "repaired_ph" | "uth_fallback"

    @property
    def measures(self) -> tuple: return tuple(sorted({MEASURE[r].value for r in self.rules}))


def _chars_for_ph(layer: PhoneticLayer, p0: int, p1: int) -> tuple[int, int] | None:
    p1 = max(p1, p0 + 1)
    hit = [c for c, (s, e, deleted) in enumerate(layer.mappings) if not deleted and s < p1 and e > p0]
    return (min(hit), max(hit) + 1) if hit else None


def _ph_to_char(layer: PhoneticLayer, p: int) -> int:
    for c, (s, e, deleted) in enumerate(layer.mappings):
        if not deleted and e > p:
            return c
    return len(layer.mappings)


def _units_for_chars(ref: Reference, c0: int, c1: int) -> tuple[int, int] | None:
    us = [u.idx for u in ref.units if u.char_span[0] < max(c1, c0 + 1) and u.char_span[1] > c0]
    return (min(us), max(us) + 1) if us else None


def upstream_spans(ref: Reference, layer: PhoneticLayer) -> list[UpstreamSpan]:
    out = []
    uth = {(n, p0, p1): None for n, p0, p1 in layer.tajweed_rules_ph}
    by_type_uth = {}
    for n, c0, c1 in layer.tajweed_rules:
        by_type_uth.setdefault(n, []).append((c0, c1))
    for n, p0, p1 in layer.tajweed_rules_ph:
        ch = _chars_for_ph(layer, p0, p1) if p1 > p0 else None      # zero-width: a deleted sound, use uth pivot
        src = "repaired_ph"
        if ch is None:
            cands = by_type_uth.get(n, [])
            if not cands:
                continue
            ch = min(cands, key=lambda c: abs(c[0] - layer.char_offset - _ph_to_char(layer, p0)))
            src = "uth_fallback"
        else:
            ch = (ch[0] + layer.char_offset, ch[1] + layer.char_offset)
        us = _units_for_chars(ref, *ch)
        if us is None:
            continue
        out.append(UpstreamSpan(n, rules_for_upstream(n), us, ref.units[us[0]].word, src))
    del uth
    return out


def cross_check(ref: Reference, first: int, last: int, stop: bool = True, slots=None) -> pd.DataFrame:
    """Per upstream rule type: how many spans upstream tags in the chunk, and how many overlap one of our slots of a
    rule the catalog maps that type to (`matched`). Our tagger stays the source of truth; this table is the
    cross-check (low agreement on a type points at one side's bug)."""
    from .extended import tag_all
    layer = next((l for l in ref.phonetic if l.first_word == first and l.last_word == last), None)
    if layer is None:
        return pd.DataFrame(columns=["type", "rules", "n_upstream", "matched", "agreement"])
    ours = slots if slots is not None else tag_all(ref, first, last, stop)
    rows = {}
    for sp in upstream_spans(ref, layer):
        hit = any(s.rule in sp.rules and s.units[0] < sp.units[1] + 1 and sp.units[0] < s.units[1] + 1 for s in ours)
        r = rows.setdefault(sp.type_name, {"type": sp.type_name, "rules": ",".join(x.value for x in sp.rules),
                                           "n_upstream": 0, "matched": 0, "uth_fallback": 0})
        r["n_upstream"] += 1; r["matched"] += int(hit); r["uth_fallback"] += int(sp.source == "uth_fallback")
    df = pd.DataFrame(list(rows.values()))
    if len(df):
        df["agreement"] = (df.matched / df.n_upstream).round(3)
    return df


def catalog_table() -> pd.DataFrame:
    """The 44 rules: measure, family, tier ceiling, hypotheses and upstream types."""
    return pd.DataFrame([{"rule": r.value, "name_ar": i.name_ar, "measure": i.measure.value, "family": i.family,
                          "tier_ceiling": i.tier_ceiling, "phoneme_identity": i.phoneme_identity,
                          "alternatives": ",".join(i.alternatives), "upstream": ",".join(i.upstream)}
                         for r, i in CATALOG.items()])
