"""WarshPhonetizer: the dabt-mapped Warsh text -> the phoneme sequence a reader is expected to produce, in
quran_transcript's phonetic alphabet (the acoustic model's CTC vocabulary), for forced alignment / Viterbi.

How it works: the sequence is driven by the tagged slots, never by acoustic guesses. `phonemes()` walks the chunk's
units with the core's ChunkContext (what is pronounced, what a stop changes) and takes every length and ghunna
decision from the slots the Warsh tagger produced (madd lengths from the slots' expected values: WARSH_AZRAQ
lengths and the Warsh rules' defaults). The same function, fed Hafs slots, reproduces quran_transcript's Hafs output
(`scripts/warsh_phonetizer_check.py` measures that), which is how the shared conventions are verified.

Warsh transformations ACTIVE (they change which sounds the aligner expects):
  naql            the carrier alif of the dropped hamza is silent and the receiving consonant carries the vowel
                  (قَدَ ا۟فْلَحَ -> قَدَفلَحَ، ٱلَا۟رْضِ -> لَرض); at ibtida the hamza is said (dabt R10s / chunk start)
  ibdal           the hamza is replaced by the letter the Warsh text writes (يُومِنُونَ -> يُۥۥمِنُۥۥنَ; مُوَ۬جَّلًا ->
                  مُوَججَلَن): never a glottal stop, never a tashil token
  silat mim       mim al-jam' + damma + waw of 6 before hamzat al-qat' (عَلَيْهِمُۥٓ ءَ -> عَلَيهِمُۥۥۥۥۥۥءَ)
  Warsh lengths   muttasil / munfasil / silah kubra 6, badal at its expected (tawassut 4), leen mahmuz 4, as the slots say

Transformations DEFERRED until Warsh audio calibration (the written / default sound is emitted, so the alignment
still fits a reader who applies them; the judgement of the quality is what waits):
  taqlil / imala  plain fatha / alif (the model's FATHA_MOMALA / ALIF_MOMALA tokens are not used yet: taqlil sits
                  between fath and imala and needs per-speaker formant evidence)
  lam taghliz, ra tarqiq / tafkhim
                  no phoneme change (heaviness is a sifa, judged by the sifa heads and F2, later)
  two hamzas      the wajh the text writes (ءَآنذَرْتَهُمْ: ibdal, a madd of 6); tashil (HAMZA_MOSAHALA) is not emitted
  badal wajh      one length per sitting (the expected 4); qasr / ishba' readings are alternatives for the judge
"""
from __future__ import annotations

from tajweed_eval.rules import Rule
from tajweed_eval.rules.dispatch import ChunkContext
from tajweed_eval.text import PhoneticLayer

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
VOWEL_MARK = {"a": FATHA, "u": DAMMA, "i": KASRA, "an": FATHA, "un": DAMMA, "in": KASRA}
QALQALA, NOON_MOKHFAH, MEEM_MOKHFAH = "ڇ", "ں", "۾"
MADD_TOKEN = {"alif": "ا", "waw": "ۥ", "yaa": "ۦ"}
WASL, DAGGER, SMALL_WAW, SMALL_YAA, SMALL_HIGH_YAA = "ٱ", "ٰ", "ۥ", "ۦ", "ۧ"
HAMZAS = set("ءأإؤئ")
GHUNNA_LEN = 3                                      # quran_transcript: a hidden noon / meem is 3 tokens


def _madd_token(u, prev_vowel) -> str:
    if u.char in ("ا", "ى", DAGGER) or u.dagger:
        return MADD_TOKEN["alif"] if prev_vowel != "i" or u.char != "ى" else MADD_TOKEN["yaa"]
    if u.char in ("و", SMALL_WAW):
        return MADD_TOKEN["waw"]
    return MADD_TOKEN["yaa"]


def phonemes(ref, first: int, last: int, stop: bool, ibtida: str, slots) -> tuple[str, list[tuple[int, int, bool]]]:
    """(phonemes, per-character mappings over ref.uthmani[chunk]) for one chunk, from its slots."""
    ctx = ChunkContext(ref, first, last, stop)
    U = ctx.U
    at: dict[int, list] = {}
    for s in slots:
        at.setdefault(s.units[0], []).append(s)
    rules = {i: {s.rule.value for s in v} for i, v in at.items()}

    def has(i, *names):
        return bool(rules.get(i, set()) & set(names))

    def length(i):
        for s in at.get(i, []):
            v = s.rule.value
            if (v.startswith("madd_") or v in ("warsh.silat_mim_jam", "warsh.leen_mahmuz")) and v != "madd_iwad":
                return s.expected if isinstance(s.expected, int) else 2
        return None

    dropped = {s.units[0] for s in slots if s.rule == Rule.ILTIQAA_SAKINAIN and "hadhf" in s.note}
    tahreek = {s.units[0] for s in slots if s.rule == Rule.ILTIQAA_SAKINAIN and "tahreek" in s.note}
    jalalah = {s.units[0] for s in slots if s.rule == Rule.MADD_TABII and s.note.startswith("lafz al-jalalah")}
    idgham_into = {}                                   # target unit -> kind, for noon / tanween / meem idgham
    for s in slots:
        if s.rule in (Rule.IDGHAM_GHUNNA, Rule.IDGHAM_BILA_GHUNNAH, Rule.IDGHAM_SHAFAWI):
            idgham_into[s.units[1] - 1] = s.rule
    # قُل لَّكَ، قَد تَّبَيَّنَ، فَقَد ضَّلَّ: the first letter of a letter-pair idgham goes into the doubled one
    # ءَآنذَرْتَهُمْ: the second hamza written with ibdal is a madd of 6 before the sakin (the written wajh)
    hamzatain_madd = {s.units[0] + 1 for s in slots if s.rule.value == "warsh.hamzatain"
                      and s.units[1] - s.units[0] == 2 and U[s.units[0] + 1].char == "ا" and U[s.units[0] + 1].maddah}
    # naql onto a tanween (لِنَفْسٍ اَن): the hamza's vowel is said on the tanween's noon
    naql_vowel = {s.units[0]: s.note.split("hamza's ")[1][:1] for s in slots
                  if s.rule.value == "warsh.naql" and "naql" in s.allowed and "hamza's " in s.note}
    # a chunk that starts on a naql word (the reader stopped just before it): the hamza is said again
    restore = {s.units[0]: s.note.rsplit("vowel ", 1)[1][:1] for s in slots
               if s.rule.value == "warsh.naql" and "restore it" in s.note and "vowel " in s.note}
    swallowed = {s.units[0] for s in slots
                 if s.rule.value in ("idgham_mutamathilain", "idgham_mutajanisain", "idgham_mutaqaribain",
                                     "warsh.idgham_farshi") and not s.note.startswith("naqis")}
    out: list[str] = []
    for i in ctx.units_in_chunk():
        u = U[i]
        w = u.word
        last_here = ctx.at_pause(w) and i == ctx.last_pronounced(w)
        if u.char == WASL:
            out.append((ibtida or "ءَ") if i == ctx.lo else "")
            continue
        if i in restore:
            out.append("ء" + VOWEL_MARK.get(restore[i], FATHA))
            continue
        if not ctx.pronounced(i) or i in dropped or i in swallowed:
            out.append("")
            continue
        p = ctx.prv_in_word(i)
        pv = U[p].vowel if p is not None else None
        n = length(i)
        if i in hamzatain_madd:
            out.append(MADD_TOKEN["alif"] * 6)
            continue
        if n is not None and u.bare and (u.char in ("ا", "ى", "و", "ي", DAGGER, SMALL_WAW, SMALL_YAA) or u.dagger):
            out.append(_madd_token(u, pv) * n)
            continue
        if u.bare and (u.char in ("ا", "ى", DAGGER, SMALL_WAW, SMALL_YAA) or u.dagger):
            out.append("")                              # written madd letter that is not said here
            continue
        if u.char == "و" and u.bare and i + 1 < len(U) and U[i + 1].char == DAGGER and U[i + 1].word == w:
            out.append("")                              # ٱلصَّلَوٰةَ: the waw is written, the dagger alif is said
            continue
        # consonant
        c = "ء" if u.char in HAMZAS else ("ي" if u.char == "ى" else u.char)
        if c == "ة":
            c = "ه" if last_here else "ت"
        if u.char in "ويى" and n is not None and u.vowel == "sukun":          # leen, lengthened (stop / mahmuz): شَىْءٍ
            core = c * n
        elif has(i, "ikhfa", "ikhfa_shafawi", "iqlab") and not u.vowel in ("an", "un", "in"):
            core = (MEEM_MOKHFAH if has(i, "iqlab", "ikhfa_shafawi") else NOON_MOKHFAH) * GHUNNA_LEN
        elif has(i, "idgham_bighunnah", "idgham_bila_ghunnah", "idgham_shafawi") and u.vowel not in ("an", "un", "in"):
            core = ""                                   # the noon / meem goes into the next letter
        elif u.shadda and u.char in "نم" and i not in idgham_into:
            core = c * 4                                # doubled with its ghunna
        elif u.shadda:
            core = c * 2
        else:
            core = c
        if i in idgham_into and idgham_into[i] != Rule.IDGHAM_BILA_GHUNNAH:
            core = c * (3 if c in "وي" else 4)          # idgham with ghunna: the ghunna sits on the target letter
        if i == ctx.lo and u.shadda:
            core = c                                    # مَّا at an ayah start: the shadda came from the connection
        if has(i, "qalqala_sughra", "qalqala_kubra"):
            core += QALQALA
        v = u.vowel
        tail = ""
        if v in ("a", "u", "i"):
            tail = "" if last_here else VOWEL_MARK[v]
        elif v in ("an", "un", "in"):
            if last_here:
                tail = FATHA + MADD_TOKEN["alif"] * 2 if v == "an" and u.char != "ة" else ""
            elif i in tahreek:
                tail = VOWEL_MARK[v] + "ن" + KASRA
            elif has(i, "ikhfa"):
                tail = VOWEL_MARK[v] + NOON_MOKHFAH * GHUNNA_LEN
            elif has(i, "iqlab"):
                tail = VOWEL_MARK[v] + MEEM_MOKHFAH * GHUNNA_LEN
            elif has(i, "idgham_bighunnah", "idgham_bila_ghunnah"):
                tail = VOWEL_MARK[v]
            else:
                tail = VOWEL_MARK[v] + "ن"
                if naql_vowel.get(i) in VOWEL_MARK:
                    tail += VOWEL_MARK[naql_vowel[i]]
        if i in jalalah:
            tail += MADD_TOKEN["alif"] * (length(i) or 2)  # the Name's unwritten alif
        nxt_start = U[i + 1].char_span[0] if i + 1 < len(U) else len(ref.uthmani)
        if SMALL_HIGH_YAA in ref.uthmani[u.char_span[1]:nxt_start]:
            tail += MADD_TOKEN["yaa"] * 2               # إِبْرَٰهِـۧمَ: the small ya on a kashida (dropped by tokenize)
        out.append(core + tail)
    return _layer_maps(ref, ctx, out)


def _layer_maps(ref, ctx, per_unit):
    """Per-character mappings: each unit's phonemes on its base character; marks, spaces, pause signs deleted."""
    U = ctx.U
    a = ref.tokens.word_char_spans[ctx.first][0]
    b = ref.tokens.word_char_spans[ctx.last][1]
    by_char = {}
    for k, i in enumerate(ctx.units_in_chunk()):
        by_char[U[i].char_span[0]] = per_unit[k]
    maps, pos, ph = [], 0, []
    for c in range(a, b):
        s = by_char.get(c)
        if s:
            maps.append((pos, pos + len(s), False)); ph.append(s); pos += len(s)
        else:
            maps.append((pos, pos, True))
    return "".join(ph), maps


class WarshPhonetizer:
    """Phonetizer protocol for riwayah "warsh". Built per ayah by text.build_warsh_drill_reference(...,
    phonetize=True): it tags each pause variant with the Warsh tagger and phonetizes it from those slots."""
    riwayah = "warsh"

    def __init__(self, sura: int, aya: int, norm, profile=None, pause_after: tuple[int, ...] = ()):
        from tajweed_eval.rules import WARSH_AZRAQ
        self.sura, self.aya, self.norm = sura, aya, norm
        self.profile = profile or WARSH_AZRAQ
        self.pause_after = pause_after

    def phonetize(self, text, tokens, variant) -> PhoneticLayer:
        from tajweed_eval.rules.dispatch import get_tagger
        from tajweed_eval.text import build_reference
        from .tagger import remember
        ref = build_reference(self.sura, self.aya, uthmani=text, riwayah="warsh", pause_after=self.pause_after,
                              phonetize=False)
        remember(ref, self.norm)
        entry = get_tagger("warsh")                      # what tag_all does for a registered riwayah
        args = (ref, variant.first_word, variant.last_word, variant.stop, self.profile)
        slots = sorted(entry.core(*args) + (entry.extended(*args) if entry.extended else []),
                       key=lambda s: (s.units[0], s.rule.value))
        ph, maps = phonemes(ref, variant.first_word, variant.last_word, variant.stop, variant.ibtida_prefix, slots)
        a = tokens.word_char_spans[variant.first_word][0]
        b = tokens.word_char_spans[variant.last_word][1]
        return PhoneticLayer(variant.first_word, variant.last_word, text[a:b], a, ph, (), tuple(maps))


__all__ = ["DEFERRED", "WarshPhonetizer", "phonemes"]

DEFERRED = {  # rule -> why its sound is not encoded yet (emitted as written / default)
    "warsh.taqlil": "taqlil / imala: needs per-speaker formant evidence; FATHA_MOMALA / ALIF_MOMALA not emitted yet",
    "warsh.lam_taghliz": "heaviness is a sifa (sifa heads, F2), no phoneme change",
    "warsh.ra": "heaviness is a sifa (sifa heads, F2), no phoneme change",
    "warsh.hamzatain": "the written wajh (ibdal) is emitted; tashil (HAMZA_MOSAHALA) deferred",
}
