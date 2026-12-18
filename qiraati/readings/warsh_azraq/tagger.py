"""Warsh (al-Azraq) tagger, registered for riwayah "warsh" with the core dispatch table.

It runs only on a reference built by the explicit drill mode (`text.build_warsh_drill_reference`), whose text is the
KFGQPC Warsh text mapped by dabt.py; on any other Warsh reference it refuses (so raw KFGQPC marks never reach it).

    core     tag_core (shared madd, ghunna, qalqala, tashdeed on the mapped text, WARSH_AZRAQ lengths), then:
             silat mim al-jam' instead of the munfasil the core sees; badal after naql; badal exceptions; leen mahmuz;
             noon / tanween rules dropped where the noon receives a naql vowel
    extended tag_extended_core (izhar, idgham kinds, lam, wasl, isti'la, ...), then the Hafs-only pieces are replaced:
             ra (Azraq rules), lam taghliz, taqlil / imala, naql, ibdal, two hamzas, Warsh's own idgham

Every Warsh-only slot is a ReadingRule from rules_registry.py (drill-only, no hypotheses: never judged).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from tajweed_eval.rules import Rule, Slot
from tajweed_eval.rules.dispatch import ChunkContext, register_tagger, tag_core, tag_extended_core
from tajweed_eval.rules.types import MEASURE

from . import rules_registry as R

SITES = Path(__file__).resolve().parent / "sites" / "warsh_sites.json"
_NORM: dict = {}                                  # (sura, aya, text) -> dabt.Normalised, filled by the drill mode
NOON_RULES = {Rule.IKHFA, Rule.IQLAB, Rule.IDGHAM_GHUNNA, Rule.IZHAR_HALQI, Rule.IDGHAM_BILA_GHUNNAH,
              Rule.ILTIQAA_SAKINAIN}
HAFS_ONLY_EXTENDED = {Rule.TASHEEL, Rule.IMALAH, Rule.IBDAL, Rule.SAKT}   # SAKT: Hafs's four saktat
SMALL_WAW, SMALL_YAA, WASL = "ۥ", "ۦ", "ٱ"
_JALALAH = re.compile(r"^[وفأ]?[بتل]?لله(?:م)?$")


class WarshRawText(RuntimeError):
    """The Warsh tagger was given a reference not built by the drill mode (unmapped KFGQPC dabt)."""


def remember(ref, norm) -> None:
    _NORM[(ref.sura, ref.aya, ref.uthmani)] = norm


@lru_cache(maxsize=1)
def sites() -> dict:
    return json.loads(SITES.read_text(encoding="utf-8"))["sites"]


def _norm(ref):
    norm = _NORM.get((ref.sura, ref.aya, ref.uthmani))
    if norm is None:
        raise WarshRawText(f"{ref.key}: build Warsh references with text.build_warsh_drill_reference (dabt-mapped)")
    return norm


def _unit_meta(ref, norm) -> dict[int, list[tuple[str, str]]]:
    at = {}
    for u in ref.units:
        for c in range(*u.char_span):
            at[c] = u.idx
    out: dict[int, list] = {}
    for pos, kind, value in norm.meta:
        if pos in at:
            out.setdefault(at[pos], []).append((kind, value))
    return out


def _slot(ref, rule, units, allowed=None, expected=None, note="", at_pause=False, measure=None):
    spec = R.DEFAULTS.get(rule)
    allowed = frozenset(allowed) if allowed is not None else (spec.allowed if spec else frozenset({True}))
    expected = expected if expected is not None else (spec.expected if spec else True)
    u = ref.units[units[0]]
    return Slot(id=f"{ref.key}:w{u.word}:u{units[0]}:{rule.value}", rule=rule,
                measure=measure or getattr(rule, "measure", None) or MEASURE[rule], sura=ref.sura, aya=ref.aya,
                word=u.word, units=units, allowed=allowed, expected=expected, at_pause=at_pause, note=note)


def _sk(ref, w: int) -> str:
    return R.skeleton(ref.words[w])


def _naql_receivers(ctx, meta) -> dict[int, tuple[int, str, str]]:
    """receiving unit -> (carrier unit, kind, vowel) for every naql in the chunk."""
    U, out = ctx.U, {}
    for j, kinds in meta.items():
        for kind, vowel in kinds:
            if kind not in ("naql", "naql_badal") or not (ctx.lo <= j < ctx.hi):
                continue
            w = U[j].word
            if j == ctx.ws[w][0]:                                   # across words: the previous word's last letter
                if w == ctx.first or w == 0:
                    continue
                r = ctx.last_pronounced(w - 1)
                if r is None:
                    continue
            else:                                                   # into the article's lam
                r = j - 1
            out[r] = (j, kind, vowel)
    return out


# ------------------------------------------------------------------------------------------------------- core
def warsh_core(ref, first_word, last_word, stop, profile):
    norm = _norm(ref)
    last = len(ref.words) - 1 if last_word is None else last_word
    slots = tag_core(ref, first_word, last_word, stop, profile)
    ctx = ChunkContext(ref, first_word, last, stop)
    U, meta = ctx.U, _unit_meta(ref, norm)
    receivers = _naql_receivers(ctx, meta)
    badal_units = {j for j, ks in meta.items() for k, _ in ks if k == "naql_badal"}
    # اٰتَيْنَا: the tokenizer splits the carrier alif and its dagger alif; the madd sits on the dagger unit
    badal_units |= {j + 1 for j in list(badal_units) if j + 1 < len(U) and U[j + 1].dagger}
    # ٱلُّا۟ولَىٰ، قُلُ ا۟وحِيَ: the dropped hamza was followed by a madd waw / ya -> that madd is a badal too
    badal_units |= {j + 1 for j, ks in meta.items() for k, _ in ks
                    if k == "naql" and j + 1 < len(U) and U[j + 1].char in "وي" and U[j + 1].bare}
    out = []
    for s in slots:
        i = s.units[0]
        if s.rule in NOON_RULES and i in receivers:
            continue                                                # the noon carries the naql vowel
        if s.rule in (Rule.MADD_MONFASEL, Rule.MADD_SILAH_KUBRA) and U[i].char == SMALL_WAW and i > 0 \
                and U[i - 1].char == "م" and U[i - 1].vowel == "u":
            out.append(_slot(ref, R.SILAT_MIM_JAM, s.units, note="mim al-jam' joined before hamzat al-qat'"))
            continue
        if (s.rule.value.startswith("madd_") and _hamzatain_alif(ctx, i)
                and not (i + 2 < len(U) and U[i + 1].bare and U[i + 2].shadda)):
            continue      # two hamzas in one word (warsh.hamzatain); ءَآللَّهُ keeps its madd lazim, as in Hafs
        if s.rule == Rule.MADD_TABII and i in badal_units:
            s = _badal(ref, ctx, profile, i, note="badal after naql")
        elif s.rule == Rule.MADD_BADAL:
            s = _badal(ref, ctx, profile, i, note=s.note)
        if s.rule == Rule.MADD_LEEN and _leen_mahmuz(ctx, i):
            continue                                                # replaced by leen mahmuz below
        out.append(s)
    have = {x.units[0] for x in out}
    for j in sorted(badal_units):                                   # وَإِذَ اٰتَيْنَا: naql then badal, word-initial
        if ctx.lo <= j < ctx.hi and j not in have and U[j].char == "ا" and U[j].dagger:
            out.append(_badal(ref, ctx, profile, j, note="badal after naql (across words)"))
    for i in ctx.units_in_chunk():
        if _leen_mahmuz(ctx, i):
            qasr = any(x in _sk(ref, U[i].word) for x in R.LEEN_QASR_WORDS)
            out.append(_slot(ref, R.LEEN_MAHMUZ, (i, i + 1), allowed={2} if qasr else None, expected=2 if qasr else None,
                             note="qasr word (verify)" if qasr else "", at_pause=ctx.at_pause(U[i].word)))
    return sorted(out, key=lambda s: (s.units[0], s.rule.value))


def _badal(ref, ctx, profile, i, note=""):
    U = ctx.U
    w = U[i].word
    allowed, expected = profile.allowed_for(Rule.MADD_BADAL), profile.expected_for(Rule.MADD_BADAL)
    p = ctx.prv_in_word(i)
    sk = _sk(ref, w)
    why = ""
    if any(x in sk for x in R.BADAL_QASR_WORDS):
        why = "badal exception word: qasr (verify)"
    elif p is not None and U[p].is_hamza:
        pp = ctx.prv_in_word(p)
        if pp is not None and U[pp].vowel == "sukun" and U[pp].char not in "اويى":
            why = "sakin sahih before the hamza: qasr (القرآن، الظمآن) (verify)"
    if (ref.sura, ref.aya, sk) in R.BADAL_KHULF_SITES:             # that word only, not the whole ayah
        why = "khulf site: full range kept for the reviewer (verify)"
    elif why:
        allowed, expected = frozenset({2}), 2
    return Slot(id=f"{ref.key}:w{w}:u{i}:{Rule.MADD_BADAL.value}", rule=Rule.MADD_BADAL,
                measure=MEASURE[Rule.MADD_BADAL], sura=ref.sura, aya=ref.aya, word=w, units=(i, i + 1),
                allowed=frozenset(allowed), expected=expected, note="; ".join(x for x in (note, why) if x))


def _leen_mahmuz(ctx, i) -> bool:
    U = ctx.U
    u = U[i]
    if u.char not in "ويى" or u.vowel != "sukun" or not ctx.pronounced(i):
        return False
    p = ctx.prv_in_word(i)
    if p is None or U[p].vowel != "a":
        return False
    n = i + 1
    while n < ctx.hi and U[n].word == u.word and not ctx.pronounced(n):
        n += 1
    return n < ctx.hi and U[n].word == u.word and U[n].is_hamza


# --------------------------------------------------------------------------------------------------- extended
def warsh_extended(ref, first_word, last_word, stop, profile):
    norm = _norm(ref)
    last = len(ref.words) - 1 if last_word is None else last_word
    ctx = ChunkContext(ref, first_word, last, stop)
    U, meta = ctx.U, _unit_meta(ref, norm)
    receivers = _naql_receivers(ctx, meta)
    silent_carriers = {j for j, _, _ in receivers.values()}
    out = []
    for s in tag_extended_core(ref, first_word, last_word, stop, profile):
        i = s.units[0]
        if s.rule in HAFS_ONLY_EXTENDED:
            continue
        if s.rule in (Rule.TARQEEQ, Rule.TAFKHEEM) and U[i].char == "ر":
            continue                                                # Azraq ra below
        if s.rule == Rule.WAQF_CHANGE and i in silent_carriers:
            continue                                                # the naql carrier, not a waqf alif
        if s.rule in NOON_RULES and i in receivers:
            continue
        out.append(s)
    core_starts = {s.units[0] for s in out}
    for i in ctx.units_in_chunk():
        u = U[i]
        if u.char == "ر" and ctx.pronounced(i):
            out.append(_ra(ref, ctx, i))
        elif u.char == "ل" and ctx.pronounced(i):
            s = _lam_taghliz(ref, ctx, meta, i)
            if s is not None:
                out.append(s)
        s = _hamzatain_word(ref, ctx, i)
        if s is not None:
            out.append(s)
        s = _idgham_farshi(ref, ctx, i, core_starts)
        if s is not None:
            out.append(s)
    out += _taqlil(ref, ctx, meta)
    out += _naql(ref, ctx, meta, receivers)
    out += _ibdal(ref, ctx)
    return sorted(out, key=lambda s: (s.units[0], s.rule.value))


def _prefix_kasra(ctx, p) -> bool:
    """A kasra on a one-letter prefix (بِرَبِّهِمْ، لِرَسُولِهِ) is not 'fixed': it does not make the ra light."""
    u = ctx.U[p]
    return u.char in "بل" and p == ctx.ws[u.word][0]


def _next_consonant(ctx, i):
    """The next pronounced letter in the same word, skipping madd letters."""
    U, w, j = ctx.U, ctx.U[i].word, ctx.nxt(i)
    while j is not None and U[j].word == w and U[j].bare and (U[j].char in "اويى" or U[j].dagger):
        j = ctx.nxt(j)
    return j if j is not None and U[j].word == w else None


def _ra(ref, ctx, i):
    U = ctx.U
    u = U[i]
    stop = i == ctx.stop_sakin(u.word)
    v = None if stop else u.vowel
    sk = _sk(ref, u.word)
    note, light = "ra", False
    if any(x in sk for x in R.RA_HEAVY_WORDS):
        note = "ra: foreign name, heavy (verify)"
    elif v in ("i", "in"):
        light = True
    elif v in ("a", "u", "an", "un"):
        p = ctx.prv_in_word(i)
        cond = False
        if p is not None:
            P = U[p]
            if P.char in "يى" and (P.vowel == "sukun" or P.bare):
                cond = True                                         # خَيْرًا، بَصِيرًا
            elif P.vowel == "i" and not _prefix_kasra(ctx, p) and P.char != WASL:
                cond = True                                         # Azraq: ra after a fixed kasra
            elif P.vowel == "sukun" and P.char not in R.ISTILA:
                pp = ctx.prv_in_word(p)
                cond = pp is not None and U[pp].vowel == "i" and not _prefix_kasra(ctx, pp)   # ذِكْرًا
        if cond:
            n = _next_consonant(ctx, i)
            if n is not None and U[n].char in R.ISTILA:
                note = "ra: isti'la letter follows, heavy"           # صِرَاطَ، فِرَاقُ
            elif n is not None and U[n].char == "ر":
                note = "ra: repeated ra, heavy"                      # ضِرَارًا
            else:
                light, note = True, "ra: Azraq tarqiq"
    else:                                                           # sakin, or made sakin by the stop
        p = ctx.prv_in_word(i)
        pv = U[p].vowel if p is not None else None
        pp = ctx.prv_in_word(p) if p is not None else None
        if (stop and p is not None and U[p].char == "ا" and pp is not None
                and any(k == "taqlil_or_imala" for k, _ in _unit_meta(ref, _norm(ref)).get(pp, []))):
            light, note = True, "ra at the stop after a taqlil alif: light (verify)"   # النَّارِ at a stop
        elif p is not None and U[p].char in "يى" and (pv == "sukun" or U[p].bare):
            light = True
        elif pv == "i" and U[p].char != WASL and not _prefix_kasra(ctx, p):
            n = ctx.nxt(i)
            light = not (n is not None and U[n].word == u.word and U[n].char in R.ISTILA)
        elif pv == "sukun" and p is not None:
            pp = ctx.prv_in_word(p)
            light = pp is not None and U[pp].vowel == "i"
    both = any(sk == x or sk.startswith(x) for x in R.RA_BOTH_WORDS)
    allowed = {"tarqiq", "tafkhim"} if both else {"tarqiq" if light else "tafkhim"}
    return _slot(ref, R.RA, (i, i + 1), allowed=allowed, expected="tarqiq" if light else "tafkhim",
                 note=note + ("; khulf word (verify)" if both else ""), at_pause=stop)


def _lam_taghliz(ref, ctx, meta, i):
    U = ctx.U
    u = U[i]
    if u.vowel not in ("a", "an") or _JALALAH.match("".join(x.char for x in U[ctx.ws[u.word][0]:ctx.ws[u.word][1]]
                                                 if x.char != WASL)):
        return None
    p = ctx.prv_in_word(i)
    if p is None:
        return None
    allowed, note = None, ""
    if U[p].char in R.TAGHLIZ_BEFORE and U[p].vowel in ("a", "sukun"):
        allowed, note = {"taghliz"}, "lam after a heavy letter with fatha / sukun"
    elif U[p].char == "ا" and U[p].bare:
        pp = ctx.prv_in_word(p)
        if pp is not None and U[pp].char in R.TAGHLIZ_BEFORE and U[pp].vowel == "a":
            allowed, note = {"taghliz", "tarqiq"}, "alif between: both readings (طَالَ، فِصَالًا)"
    if allowed is None:
        return None
    if i == ctx.stop_sakin(u.word):
        allowed, note = {"taghliz", "tarqiq"}, note + "; stop on the lam: both"
    n = i + 1
    if n < len(U) and U[n].word == u.word and any(k == "taqlil_or_imala" for k, _ in meta.get(i, [])):
        allowed, note = {"taghliz", "tarqiq"}, note + "; with taqlil: tarqiq goes with it (verify)"
    return _slot(ref, R.LAM_TAGHLIZ, (i, i + 1), allowed=allowed, expected="taghliz", note=note,
                 at_pause=i == ctx.stop_sakin(u.word))


def _taqlil(ref, ctx, meta):
    U, out, done = ctx.U, [], set()
    for k, kinds in meta.items():
        if not (ctx.lo <= k < ctx.hi) or not any(x == "taqlil_or_imala" for x, _ in kinds):
            continue
        w = U[k].word
        end = min(k + 2, ctx.ws[w][1])
        if (ref.sura, ref.aya, w) == (20, 1, 0):
            allowed, expected, note = {"imala"}, "imala", "imala kubra (طه)"
        elif U[k].char == "ر":
            allowed, expected, note = {"taqlil"}, "taqlil", "dhawat al-ra"
        elif k + 2 < ctx.ws[w][1] and U[k + 2].char == "ر" and U[k + 2].vowel in ("i", "in"):
            allowed, expected, note = {"taqlil"}, "taqlil", "alif before a ra with kasra"
        elif ref.sura in R.RUUS_AL_AY_SURAS and w == len(ref.words) - 1:
            allowed, expected, note = {"taqlil"}, "taqlil", "ra's al-ay (verify)"
        else:
            allowed, expected, note = {"fath", "taqlil"}, "taqlil", "dhawat al-ya: khulf (verify)"
        out.append(_slot(ref, R.TAQLIL, (k, end), allowed=allowed, expected=expected, note=note,
                         at_pause=ctx.at_pause(w)))
        done.add(w)
    for i in ctx.units_in_chunk():                                  # dhawat al-ya with no sign in the printed dabt
        u = U[i]
        w = u.word
        split = u.char == "ٰ" and i > 0 and U[i - 1].word == w and U[i - 1].char in "يى"   # ضُحَيٰهَا
        if w in done or not (u.char in "ىي" or split) or not u.bare or not ctx.pronounced(i):
            continue
        if u.char == "ي" and not u.dagger:
            continue
        p = ctx.prv_in_word(i - 1 if split else i)
        if p is None or U[p].vowel != "a" or R.is_no_taqlil_particle(_sk(ref, w)):
            continue
        if i == ctx.last_pronounced(w) and not ctx.at_pause(w):
            f = ctx.first_of_next_word(w)
            if f is not None and f.char == WASL:
                continue                                            # dropped before the next sakin
        ruus = ref.sura in R.RUUS_AL_AY_SURAS and w == len(ref.words) - 1
        out.append(_slot(ref, R.TAQLIL, (p, i + 1), allowed={"fath", "taqlil"}, expected="fath",
                         note=("ra's al-ay, " if ruus else "") + "no taqlil sign printed (verify)",
                         at_pause=ctx.at_pause(w)))
        done.add(w)
    return out


def _naql(ref, ctx, meta, receivers):
    U, out = ctx.U, []
    for r, (j, kind, vowel) in receivers.items():
        if ctx.at_pause(U[r].word) and U[r].word != U[j].word:
            continue                                                # a stop between them: no naql
        out.append(_slot(ref, R.NAQL, (r, j + 1), note=f"naql of the hamza's {vowel or '?'}"
                         + (" then badal" if kind == "naql_badal" else "")))
    for j, kinds in meta.items():                                   # the hamza said: ayah start, or a chunk start
        if not (ctx.lo <= j < ctx.hi):
            continue
        for kind, vowel in kinds:
            if kind == "naql_ibtida" or (kind in ("naql", "naql_badal") and j == ctx.ws[U[j].word][0]
                                         and U[j].word == ctx.first and U[j].word > 0):
                out.append(_slot(ref, R.NAQL, (j, j + 1), allowed={"tahqiq"}, expected="tahqiq",
                                 note="ibtida: the hamza is said" + ("" if kind == "naql_ibtida"
                                                                     else f" (restore it: chunk starts here; "
                                                                          f"vowel {vowel or 'a'})")))
    for j, kinds in meta.items():
        for kind, vowel in kinds:
            if kind == "hamzatain" and ctx.lo <= j < ctx.hi and U[j].word != ctx.first:
                out.append(_slot(ref, R.HAMZATAIN, (j, j + 1), note=f"second of two hamzas across words ({vowel or 'sakin'})"))
    return out


def _hamzatain_alif(ctx, k) -> bool:
    """ءَآنذَرْتَهُمْ: an alif with maddah right after a voweled hamza, before a sakin (or bare, hidden) letter, is
    the second hamza of the word written with ibdal; it is not a badal."""
    U = ctx.U
    if not (0 < k < ctx.hi - 1) or U[k].char != "ا" or not U[k].maddah:
        return False
    h, n = U[k - 1], U[k + 1]
    return (h.is_hamza and h.vowel in ("a", "u", "i") and h.word == U[k].word == n.word
            and (n.vowel == "sukun" or (n.vowel is None and not n.shadda)))


def _hamzatain_word(ref, ctx, i):
    U = ctx.U
    u = U[i]
    if not u.is_hamza or u.vowel not in ("a", "u", "i") or i + 1 >= ctx.hi or U[i + 1].word != u.word:
        return None
    n = U[i + 1]
    if _hamzatain_alif(ctx, i + 1):
        return _slot(ref, R.HAMZATAIN, (i, i + 2), note="two hamzas in one word, written with ibdal (ءَآنذَرْتَهُمْ)")
    if n.char in "أإؤئ" and n.vowel in ("a", "u", "i"):
        return _slot(ref, R.HAMZATAIN, (i, i + 2), allowed={"tashil"}, expected="tashil",
                     note="two hamzas in one word (verify)")
    return None


def _idgham_farshi(ref, ctx, i, core_starts):
    U = ctx.U
    u = U[i]
    if (i in core_starts or not u.bare or u.dagger or u.silent or u.char in "اويىنم" or u.char in (SMALL_WAW, SMALL_YAA,
                                                                                                    WASL)
            or i != ctx.ws[u.word][1] - 1 or ctx.at_pause(u.word)):
        return None
    j = i + 1
    if j >= ctx.hi or not U[j].shadda or U[j].word == u.word:
        return None
    return _slot(ref, R.IDGHAM_FARSHI, (i, j + 1), note=f"{u.char} into {U[j].char}")


def _ibdal(ref, ctx):
    U, out = ctx.U, []
    for site in sites().get(f"{ref.sura}:{ref.aya}", []):
        if site["kind"] != "ibdal" or not (ctx.first <= site["w"] <= ctx.last):
            continue
        a, b = ctx.ws[site["w"]]
        letters = [k for k in range(a, b) if U[k].char not in (SMALL_WAW, SMALL_YAA, "ء", "ـ")]
        if site["pos"] >= len(letters):
            continue
        k = letters[site["pos"]]
        if U[k].char not in "اوي":
            continue                                                # the table and the text disagree: skip
        out.append(_slot(ref, R.IBDAL, (k, k + 1), note=f"hamza ({site['hamza_vowel'] or '?'}) -> {U[k].char}"
                         + (" (dotted in the dabt)" if site.get("tashil_dot") else "")))
    return out


def register() -> None:
    """Register the Warsh reading rules, taggers, hypotheses and scorer families (idempotent; called by the drill
    mode). Hypotheses and families only ask questions of the audio; no rule's drill-only status changes."""
    from . import hypotheses
    R.register_all()
    register_tagger("warsh", core=warsh_core, extended=warsh_extended, replace=True)
    hypotheses.register()


__all__ = ["WarshRawText", "register", "remember", "sites", "warsh_core", "warsh_extended"]
