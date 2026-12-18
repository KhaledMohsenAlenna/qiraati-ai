"""Context tagger: derive every rule slot from the Uthmani letters and their context (Hafs).
It never reads run lengths of the phoneme string and never relies on quran_transcript's tajweed tags; the dabt marks
on tanween are ignored too (Tanzil uses the same mark before idgham, ikhfa and iqlab)."""
from __future__ import annotations

import re

from ..text.alphabet import (DAGGER_ALIF, HAMZAT_WASL, IDGHAM_GHUNNA_LETTERS, IKHFA_LETTERS, QALQALA_LETTERS,
                             SMALL_WAW, SMALL_YAA)
from ..text.reference import Reference
from .context import ChunkContext
from .muqattaat import tag_muqattaat
from .profiles import HAFS_SHATIBIYYA, Profile
from .types import MEASURE, Rule, Slot


class _Emitter:
    def __init__(self, ref: Reference, ctx: ChunkContext, profile: Profile):
        self.ref, self.ctx, self.profile, self.slots = ref, ctx, profile, []

    def add(self, rule: Rule, units: tuple[int, int], note: str = "", at_pause: bool = False):
        u = self.ref.units[units[0]]
        self.slots.append(Slot(
            id=f"{self.ref.key}:w{u.word}:u{units[0]}:{rule.value}", rule=rule, measure=MEASURE[rule],
            sura=self.ref.sura, aya=self.ref.aya, word=u.word, units=units,
            allowed=self.profile.allowed_for(rule, at_pause), expected=self.profile.expected_for(rule, at_pause),
            at_pause=at_pause, note=note))


# --------------------------------------------------------------------------------------------------- madd
def _madd_kind(ctx: ChunkContext, i: int) -> str | None:
    U = ctx.U
    u = U[i]
    if not ctx.pronounced(i) or not u.bare or u.is_hamza:   # an alif with the tasheel sign is a hamza
        return None
    if u.char == DAGGER_ALIF or (u.char == "ى" and u.dagger):
        return "alif"
    p = ctx.prv_in_word(i)
    if p is None:
        return None
    pv, pc = U[p].vowel, U[p].char
    if u.char in "اى" and pv == "a":
        return "alif"
    if u.char == "و" and pv == "u":
        return "waw"
    if u.char in "يى" and pv == "i":
        return "yaa"
    if u.char == SMALL_WAW and pv == "u":
        return "silah" if pc == "ه" else "waw"
    if u.char == SMALL_YAA and pv == "i":
        return "silah" if pc == "ه" else "yaa"
    return None


_JALALAH = re.compile(r"^[وفأ]?[بتل]?لله(?:م)?$")


def _is_jalalah_lam(ctx: ChunkContext, i: int) -> bool:
    """The doubled lam of the Name (ٱللَّه, لِلَّه, وَٱللَّه, بِٱللَّه, ٱللَّهُمَّ): its alif is not written but is a
    natural madd. Matched on the whole word's letters (hamzat al-wasl dropped), not on neighbouring units alone."""
    U = ctx.U
    u = U[i]
    if not (u.char == "ل" and u.shadda and u.vowel == "a" and i + 1 < len(U) and U[i + 1].char == "ه"
            and U[i + 1].word == u.word):
        return False
    a, b = ctx.ws[u.word]
    return bool(_JALALAH.match("".join(x.char for x in U[a:b] if x.char != HAMZAT_WASL)))


def _classify_madd(ctx: ChunkContext, i: int, kind: str) -> tuple[Rule | None, bool]:
    """-> (rule, at_pause). None when the madd is not said (dropped before a sakin, silah at a stop)."""
    U = ctx.U
    w = U[i].word
    pause = ctx.at_pause(w)
    if i == ctx.last_pronounced(w):                       # the madd letter ends the word
        if pause:
            return (None, True) if kind == "silah" else (Rule.MADD_TABII, True)
        nxt_first = ctx.first_of_next_word(w)
        if nxt_first is None:                             # chunk ends without a stop: next word unknown
            return (Rule.MADD_SILAH_SUGHRA if kind == "silah" else Rule.MADD_TABII), False
        if nxt_first.char == HAMZAT_WASL:                 # two sakins meet: the madd is dropped
            return None, False
        if nxt_first.is_hamza:
            return (Rule.MADD_SILAH_KUBRA if kind == "silah" else Rule.MADD_MONFASEL), False
        if kind == "silah":
            return (Rule.MADD_SILAH_SUGHRA if nxt_first.vowel not in (None, "sukun") else None), False
        return _badal_or_tabii(ctx, i), False
    n = ctx.nxt(i)
    nu = U[n]
    if nu.is_hamza:
        return Rule.MADD_MUTTASIL, pause and n == ctx.stop_sakin(w)
    if nu.shadda:
        return Rule.MADD_LAZIM_KALIMI_MUTHAQQAL, False
    if nu.vowel == "sukun":
        return Rule.MADD_LAZIM_KALIMI_MUKHAFFAF, False
    if pause and n == ctx.stop_sakin(w):
        return Rule.MADD_AARED, True
    return _badal_or_tabii(ctx, i), False


def _badal_or_tabii(ctx: ChunkContext, i: int) -> Rule:
    p = ctx.prv_in_word(i)
    return Rule.MADD_BADAL if p is not None and ctx.U[p].is_hamza else Rule.MADD_TABII


def _tag_madd(e: _Emitter):
    ctx, U = e.ctx, e.ctx.U
    for i in ctx.units_in_chunk():
        if _is_jalalah_lam(ctx, i):
            e.add(Rule.MADD_TABII, (i, i + 1), note="lafz al-jalalah: unwritten alif")
            continue
        kind = _madd_kind(ctx, i)
        if kind is not None:
            rule, at_pause = _classify_madd(ctx, i, kind)
            if rule is not None:
                e.add(rule, (i, i + 1), note="silah of ha al-kinaya" if kind == "silah" else "", at_pause=at_pause)
            continue
        u = U[i]                                          # leen: و/ي sakin after fatha, only before a stop
        if u.char in "وي" and u.vowel == "sukun" and ctx.pronounced(i):
            p = ctx.prv_in_word(i)
            if p is not None and U[p].vowel == "a" and ctx.nxt(i) is not None and ctx.nxt(i) == ctx.stop_sakin(u.word):
                e.add(Rule.MADD_LEEN, (i, i + 1), at_pause=True)
    for w in range(ctx.first, ctx.last + 1):              # tanween fath read as an alif at a stop
        if ctx.ends_in_iwad(w):
            j = ctx.last_pronounced(w)
            carrier = j + 1 if j + 1 < ctx.ws[w][1] and ctx.is_tanween_carrier(j + 1) else j
            # quran-transcript turns the tanween (on letter j) into fatha + alif and deletes the written carrier, so the
            # realised madd belongs to j's tanween mark: the slot covers both units
            e.add(Rule.MADD_IWAD, (j, carrier + 1), at_pause=True)


# ------------------------------------------------------------------------------------------------- ghunna
def _sakin_or_hidden(u) -> bool:
    return not u.shadda and u.vowel in (None, "sukun")


def _tag_ghunna(e: _Emitter):
    ctx, U = e.ctx, e.ctx.U
    consumed: set[int] = set()     # doubled letters already covered by an idgham slot
    for i in ctx.units_in_chunk():
        u = U[i]
        if u.silent:
            continue
        noon = u.char == "ن" and _sakin_or_hidden(u)
        tanween = u.vowel in ("an", "un", "in")
        if noon or tanween:
            if ctx.at_pause(u.word) and i == ctx.last_pronounced(u.word):
                continue                                  # a stop removes the tanween / ends on the noon
            n = ctx.nxt(i)
            if n is None:
                continue
            L, same_word = U[n].char, U[n].word == u.word
            if L in IKHFA_LETTERS:
                e.add(Rule.IKHFA, (i, i + 1), note="tanween" if tanween else "")
            elif L == "ب":
                e.add(Rule.IQLAB, (i, i + 1), note="tanween" if tanween else "")
            elif L in IDGHAM_GHUNNA_LETTERS and not same_word:
                e.add(Rule.IDGHAM_GHUNNA, (i, n + 1), note="tanween" if tanween else "")
                if U[n].shadda:
                    consumed.add(n)
            continue
        if u.char == "م" and _sakin_or_hidden(u) and not (ctx.at_pause(u.word) and i == ctx.last_pronounced(u.word)):
            n = ctx.nxt(i)
            if n is not None and U[n].char == "م":
                e.add(Rule.IDGHAM_SHAFAWI, (i, n + 1)); consumed.add(n)
            elif n is not None and U[n].char == "ب":
                e.add(Rule.IKHFA_SHAFAWI, (i, i + 1))
    for i in ctx.units_in_chunk():
        u = U[i]
        if u.shadda and i not in consumed and ctx.pronounced(i):
            if u.char == "ن":
                e.add(Rule.NOON_MOSHADDADAH, (i, i + 1))
            elif u.char == "م":
                e.add(Rule.MEEM_MOSHADDADAH, (i, i + 1))


# -------------------------------------------------------------------------------------- qalqala, tashdeed
def _tag_qalqala_tashdeed(e: _Emitter):
    ctx, U = e.ctx, e.ctx.U
    for i in ctx.units_in_chunk():
        u = U[i]
        if not ctx.pronounced(i):
            continue
        if u.char in QALQALA_LETTERS:
            if i == ctx.stop_sakin(u.word):
                e.add(Rule.QALQALA_KUBRA, (i, i + 1), at_pause=True)
            elif u.vowel == "sukun":
                e.add(Rule.QALQALA_SUGHRA, (i, i + 1))
        if u.shadda and u.char not in "نم":
            e.add(Rule.TASHDEED, (i, i + 1))


def tag(ref: Reference, first_word: int = 0, last_word: int | None = None, stop: bool = True,
        profile: Profile = HAFS_SHATIBIYYA) -> list[Slot]:
    """All rule slots for words [first_word, last_word] read as one chunk ending in a stop (if `stop`).
    Hafs is tagged here directly; any other riwayah goes to the tagger it registered in rules.dispatch."""
    if ref.riwayah != profile.riwayah:
        raise ValueError(f"reference riwayah {ref.riwayah!r} does not match profile {profile.name!r}")
    if ref.riwayah != "hafs":
        from .dispatch import get_tagger
        return get_tagger(ref.riwayah).core(ref, first_word, last_word, stop, profile)
    return _tag_core(ref, first_word, last_word, stop, profile)


def _tag_core(ref: Reference, first_word: int, last_word: int | None, stop: bool, profile: Profile) -> list[Slot]:
    """The tagging body, without the riwayah guard (exposed to reading plugins as rules.dispatch.tag_core)."""
    last = len(ref.words) - 1 if last_word is None else last_word
    ctx = ChunkContext(ref, first_word, last, stop)
    e = _Emitter(ref, ctx, profile)
    handled = tag_muqattaat(e, ctx)                      # words that are letter names (الٓمٓ ...)
    _tag_madd(e); _tag_ghunna(e); _tag_qalqala_tashdeed(e)
    keep = [s for s in e.slots if s.word not in handled or s.note.startswith("harfi")]
    return sorted(keep, key=lambda s: (s.units[0], s.rule.value))


def tag_variant(ref: Reference, variant, profile: Profile = HAFS_SHATIBIYYA) -> list[Slot]:
    return tag(ref, variant.first_word, variant.last_word, variant.stop, profile)
