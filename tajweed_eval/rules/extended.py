"""v1.0 extended tagger (M1): the 19 rules beyond the 25 core ones, derived from the Uthmani letters and their
context like the core tagger. Kept separate so the core slots, their overlap groups and the frozen M0 baseline do
not change: `tag()` still returns the 25 core rules, `tag_all()` adds these.

Notes on Tanzil's Uthmani dabt this relies on: an assimilated letter is written bare and the next letter carries
shadda (قَد تَّبَيَّنَ، قُل رَّبِّ، مِن رَّبِّهِمْ); an explicit sukun on noon before ر/ل marks izhar (the sakt of
مَنْ رَاقٍ). Values marked (verify) are design defaults for the reviewer to sign off."""
from __future__ import annotations

from ..text.alphabet import (DAGGER_ALIF, HAMZAT_WASL, IMALA, ISHMAM, MADDAH, QALQALA_LETTERS, SMALL_WAW,
                             SMALL_YAA, TASHEEL, THROAT_LETTERS)
from ..text.reference import Reference
from .catalog import CATALOG
from .context import ChunkContext
from .profiles import HAFS_SHATIBIYYA, Profile
from .tagger import _is_jalalah_lam, _sakin_or_hidden, tag
from .types import MEASURE, Rule, Slot

ISTILA = set("خصضغطقظ")
SUN_LETTERS = set("تثدذرزسشصضطظلن")
MUTAJANISAIN = [set("تدط"), set("ثذظ"), set("بم")]
MUTAQARIBAIN = [set("لر"), set("قك")]
# Hafs' four saktat (sura, aya) -> word index the sakt follows; 18:1 only when reading on into 18:2
SAKT_AT = {(18, 1): -1, (36, 52): 5, (75, 27): 1, (83, 14): 1}
# ra that may be read heavy or light at a stop (jawaz al-wajhayn) (verify)
RA_BOTH_WORDS = ("فِرْقٍ", "ٱلْقِطْرِ", "مِصْرَ", "يَسْرِ", "نُذُرِ", "أَسْرِ", "فَأَسْرِ")


def _pair_rule(a: str, b: str) -> Rule | None:
    if a == b:
        return Rule.IDGHAM_MUTAMATHILAIN
    if any(a in g and b in g for g in MUTAJANISAIN):
        return Rule.IDGHAM_MUTAJANISAIN
    if any(a in g and b in g for g in MUTAQARIBAIN):
        return Rule.IDGHAM_MUTAQARIBAIN
    return None


class _Ext:
    def __init__(self, ref: Reference, ctx: ChunkContext, profile: Profile):
        self.ref, self.ctx, self.profile, self.slots = ref, ctx, profile, []

    def add(self, rule: Rule, units: tuple[int, int], note: str = "", at_pause: bool = False,
            allowed: tuple | None = None):
        alts = CATALOG[rule].alternatives
        canon = alts[0] if alts else True
        allowed = frozenset(allowed or (canon,))
        u = self.ref.units[units[0]]
        self.slots.append(Slot(id=f"{self.ref.key}:w{u.word}:u{units[0]}:{rule.value}", rule=rule,
                               measure=MEASURE[rule], sura=self.ref.sura, aya=self.ref.aya, word=u.word, units=units,
                               allowed=allowed, expected=canon, at_pause=at_pause, note=note))


def _raw_next(ctx: ChunkContext, i: int):
    """The next written unit (pronounced or not) inside the chunk."""
    return i + 1 if i + 1 < ctx.hi else None


def _next_word_starts_wasl(ctx: ChunkContext, w: int) -> bool:
    f = ctx.first_of_next_word(w)
    return f is not None and f.char == HAMZAT_WASL


def _noon_or_tanween(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    noon = u.char == "ن" and _sakin_or_hidden(u) and not u.silent
    tanween = u.vowel in ("an", "un", "in")
    if not (noon or tanween) or (ctx.at_pause(u.word) and i == ctx.last_pronounced(u.word)):
        return
    if tanween and i == ctx.last_pronounced(u.word) and _next_word_starts_wasl(ctx, u.word):
        e.add(Rule.ILTIQAA_SAKINAIN, (i, i + 1), note="tahreek: tanween voweled with kasra before hamzat al-wasl",
              allowed=("canonical",))
        return
    n = ctx.nxt(i)
    if n is None:
        return
    L = U[n].char
    if L in THROAT_LETTERS or U[n].is_hamza:
        e.add(Rule.IZHAR_HALQI, (i, i + 1), note="tanween" if tanween else "")
    elif L in "لر" and U[n].shadda and U[n].word != u.word:
        e.add(Rule.IDGHAM_BILA_GHUNNAH, (i, n + 1), note="tanween" if tanween else "")


def _meem(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    if u.char != "م" or u.vowel != "sukun" or (ctx.at_pause(u.word) and i == ctx.last_pronounced(u.word)):
        return
    n = ctx.nxt(i)
    if n is None or U[n].char in "مب":
        return
    e.add(Rule.IZHAR_SHAFAWI, (i, i + 1),
          note="watch: meem before و / ف (strongest izhar)" if U[n].char in "وف" else "")


def _ibdal_word(ctx: ChunkContext, w: int) -> bool:
    U = ctx.U; a, b = ctx.ws[w]
    return (b - a >= 3 and U[a].char == "ء" and U[a].vowel == "a" and U[a + 1].char == "ا"
            and MADDAH in U[a + 1].marks and U[a + 2].char == "ل")


def _article_lam(ctx: ChunkContext, i: int) -> bool:
    """The lam of the definite article: after hamzat al-wasl, or after the alif of ibdal (ءَآلذَّكَرَيْنِ)."""
    U = ctx.U; u = U[i]
    if u.char != "ل" or i == 0 or U[i - 1].word != u.word:
        return False
    return U[i - 1].char == HAMZAT_WASL or (_ibdal_word(ctx, u.word) and i == ctx.ws[u.word][0] + 2)


def _assimilation(e: _Ext, i: int):
    """A bare consonant swallowed by the next letter's shadda: the article's lam (shamsiya) or a consonant pair."""
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    if (not u.bare or u.dagger or u.silent or u.char in "اويىنم" or u.char in (SMALL_WAW, SMALL_YAA, HAMZAT_WASL)
            or i + 1 >= ctx.hi):
        return
    nx = U[i + 1]
    if not nx.shadda:
        return
    if _article_lam(ctx, i) and nx.word == u.word:
        e.add(Rule.LAM_SHAMSIYA, (i, i + 2), note="the Name" if (_is_jalalah_lam(ctx, i + 1) or nx.char == "ل") else "")
        return
    r = _pair_rule(u.char, nx.char)
    if r is not None:
        e.add(r, (i, i + 2), note="kamil" if not (u.char == "ط" and nx.char == "ت") else "naqis: itbaq kept")


def _lam_qamariya(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    if (u.vowel == "sukun" and _article_lam(ctx, i) and i + 1 < ctx.hi and U[i + 1].char not in SUN_LETTERS):
        e.add(Rule.LAM_QAMARIYA, (i, i + 1))


def _hamzat_wasl(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    if U[i].char != HAMZAT_WASL:
        return
    if i == ctx.lo:
        e.add(Rule.HAMZAT_WASL, (i, i + 1), note="ibtida: said with its starting vowel")
    else:
        e.add(Rule.HAMZAT_WASL, (i, i + 1), note="wasl: dropped")


def _madd_before_wasl(e: _Ext, w: int):
    """A madd letter ending a word before hamzat al-wasl is dropped (two sakins meet): فِى ٱلْأَرْضِ."""
    ctx, U = e.ctx, e.ctx.U
    j = ctx.last_pronounced(w)
    if j is None or ctx.at_pause(w) or not _next_word_starts_wasl(ctx, w):
        return
    u = U[j]
    p = ctx.prv_in_word(j)
    madd = u.bare and (u.char == DAGGER_ALIF or (p is not None and (
        (u.char in "اى" and U[p].vowel == "a") or (u.char == "و" and U[p].vowel == "u")
        or (u.char in "يى" and U[p].vowel == "i"))))
    if madd:
        e.add(Rule.ILTIQAA_SAKINAIN, (j, j + 1), note="hadhf: the madd letter is dropped in wasl",
              allowed=("canonical",))


def _waqf(e: _Ext, w: int):
    ctx, U = e.ctx, e.ctx.U
    a, b = ctx.ws[w]
    for i in range(a, b):
        if U[i].silent and U[i].char in "اوي":        # قَالُوا۟ ، أُو۟لَـٰٓئِكَ: written, never said
            e.add(Rule.WAQF_CHANGE, (i, i + 1), note="written, never said")
        if U[i].silent_in_wasl:                       # أَنَا۠ ، لَّـٰكِنَّا۠ ، ٱلظُّنُونَا۠ ...
            if ctx.at_pause(w):
                e.add(Rule.WAQF_CHANGE, (i, i + 1), note="stop: the alif is said", at_pause=True)
            else:
                e.add(Rule.WAQF_CHANGE, (i, i + 1), note="wasl: the alif is dropped")
    if ctx.at_pause(w):
        j = ctx.last_pronounced(w)
        if j is not None and U[j].char == "ة":
            e.add(Rule.WAQF_CHANGE, (j, j + 1), note="stop: ta marbuta read as ha", at_pause=True)


def _marks(e: _Ext, i: int):
    u = e.ctx.U[i]
    if TASHEEL in u.marks:
        e.add(Rule.TASHEEL, (i, i + 1), note="second hamza eased between hamza and alif")
    if IMALA in u.marks:
        e.add(Rule.IMALAH, (i, i + 1), note="fatha and alif inclined toward kasra and ya")
    if ISHMAM in u.marks:
        e.add(Rule.ISHMAM, (i, i + 1), note="lip rounding with the idgham: seen, not heard")


def _ibdal(e: _Ext, w: int):
    """ءَآلذَّكَرَيْنِ ، ءَآلْـَٔـٰنَ ، ءَآللَّهُ: the hamzat al-wasl after the question hamza is changed into a long
    alif (ibdal, 6 harakat) or eased (tasheel). Both are valid for Hafs."""
    ctx, U = e.ctx, e.ctx.U
    a, b = ctx.ws[w]
    if _ibdal_word(ctx, w):
        e.add(Rule.IBDAL, (a, a + 2), note="both readings valid: ibdal (6) or tasheel", allowed=("ibdal", "tasheel"))


def _previous_vowel(ctx: ChunkContext, i: int) -> str | None:
    j = i - 1
    while j >= ctx.lo and not ctx.pronounced(j):
        j -= 1
    if j < ctx.lo:
        return None
    u = ctx.U[j]
    if u.vowel in ("a", "u", "i"):
        return u.vowel
    if u.bare and u.char in "اى":
        return "a"
    if u.bare and u.char in ("و", SMALL_WAW):
        return "u"
    if u.bare and u.char in ("ي", SMALL_YAA):
        return "i"
    return u.vowel


def _heavy_light(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    if not ctx.pronounced(i) or IMALA in u.marks:
        return
    if _is_jalalah_lam(ctx, i):
        pv = _previous_vowel(ctx, i - 1) if i - 1 >= ctx.lo else None
        light = pv == "i"
        e.add(Rule.TARQEEQ if light else Rule.TAFKHEEM, (i, i + 1), note="lam of the Name")
        return
    if u.char == "ر":
        stop = i == ctx.stop_sakin(u.word)
        v = None if stop else u.vowel
        if v in ("a", "u", "an", "un"):
            light = False
        elif v in ("i", "in"):
            light = True
        else:                                          # sakin (or made sakin by the stop): look back
            p = ctx.prv_in_word(i)
            pv = U[p].vowel if p is not None else None
            if p is not None and U[p].char == "ي" and pv == "sukun":
                light = True                           # خَيْرٌ at a stop
            elif pv == "i" and U[p].char != HAMZAT_WASL:
                nx = ctx.nxt(i)
                light = not (nx is not None and U[nx].word == u.word and U[nx].char in ISTILA)   # قِرْطَاسٍ
            elif pv == "sukun" and p is not None:
                pp = ctx.prv_in_word(p)
                light = pp is not None and U[pp].vowel == "i"          # حِجْرٌ at a stop
            else:
                light = False
        word = ctx.ref.words[u.word]
        both = stop and any(word.startswith(x) or word == x for x in RA_BOTH_WORDS)
        allowed = ("tarqeeq", "tafkheem") if both else None
        e.add(Rule.TARQEEQ if light else Rule.TAFKHEEM, (i, i + 1), note="ra" + (" (both valid)" if both else ""),
              at_pause=stop, allowed=allowed)
        return
    if u.char in ISTILA:
        e.add(Rule.TAFKHEEM, (i, i + 1), note="isti'la letter")


def _qalqala_akbar(e: _Ext, i: int):
    ctx, U = e.ctx, e.ctx.U
    u = U[i]
    if u.char in QALQALA_LETTERS and u.shadda and i == ctx.stop_sakin(u.word):
        e.add(Rule.QALQALA_AKBAR, (i, i + 1), note="doubled qalqala letter at a stop", at_pause=True)


def _sakt(e: _Ext):
    ctx, ref = e.ctx, e.ref
    w = SAKT_AT.get((ref.sura, ref.aya))
    if w is None:
        return
    w = len(ref.words) - 1 if w == -1 else w
    reads_on = w < ctx.last or (w == ctx.last and not ctx.stop and w == len(ref.words) - 1)
    if ctx.first <= w <= ctx.last and reads_on and not ctx.at_pause(w):
        j = ctx.last_pronounced(w)
        if j is not None:
            e.add(Rule.SAKT, (j, j + 1), note="a short breathless pause (sakt) after this word")


def tag_extended(ref: Reference, first_word: int = 0, last_word: int | None = None, stop: bool = True,
                 profile: Profile = HAFS_SHATIBIYYA) -> list[Slot]:
    if ref.riwayah != profile.riwayah:
        raise ValueError(f"reference riwayah {ref.riwayah!r} does not match profile {profile.name!r}")
    if ref.riwayah != "hafs":
        from .dispatch import get_tagger
        entry = get_tagger(ref.riwayah)
        return [] if entry.extended is None else entry.extended(ref, first_word, last_word, stop, profile)
    return _tag_extended_core(ref, first_word, last_word, stop, profile)


def _tag_extended_core(ref: Reference, first_word: int, last_word: int | None, stop: bool,
                       profile: Profile) -> list[Slot]:
    """The extended tagging body, without the riwayah guard (rules.dispatch.tag_extended_core for plugins)."""
    last = len(ref.words) - 1 if last_word is None else last_word
    ctx = ChunkContext(ref, first_word, last, stop)
    e = _Ext(ref, ctx, profile)
    for i in ctx.units_in_chunk():
        if ctx.U[i].silent:
            continue
        _noon_or_tanween(e, i); _meem(e, i); _assimilation(e, i); _lam_qamariya(e, i); _hamzat_wasl(e, i)
        _marks(e, i); _heavy_light(e, i); _qalqala_akbar(e, i)
    for w in range(ctx.first, ctx.last + 1):
        _madd_before_wasl(e, w); _waqf(e, w); _ibdal(e, w)
    _sakt(e)
    seen, out = set(), []
    for s in sorted(e.slots, key=lambda s: (s.units[0], s.rule.value)):
        if s.id not in seen:
            seen.add(s.id); out.append(s)
    return out


def tag_all(ref: Reference, first_word: int = 0, last_word: int | None = None, stop: bool = True,
            profile: Profile = HAFS_SHATIBIYYA) -> list[Slot]:
    """All 44 rules: the core slots (unchanged) plus the extended ones."""
    core = tag(ref, first_word, last_word, stop, profile)
    return sorted(core + tag_extended(ref, first_word, last_word, stop, profile),
                  key=lambda s: (s.units[0], s.rule.value))
