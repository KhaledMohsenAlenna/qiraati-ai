"""KFGQPC Warsh dabt -> the core's Tanzil conventions, as a table of named rules.

`normalise(text, hints)` is a pure function: it returns the converted text, a map from every output character back to
the verbatim KFGQPC text (so a slot can always be shown on the original), the Warsh information the core has no mark
for (meta: linking vowel of a wasl, taqlil/imala, naql, two hamzas across words), and which rule fired where.

It is used only in the explicit Warsh drill mode (`text.build_warsh_drill_reference`). `SIGNED` records the reviewer
sign-off of DABT.md: until it is True every Warsh slot built on this mapping is drill-only (see rules_registry.py).

Rules (ids are what the coverage report and the golden tests use):

  R1  wasl_marked     word-initial alif carrying a sila dot (U+06EC / U+06EA), with or without a vowel
                      -> U+0671; the vowel is the LINKING vowel of the previous word -> meta "wasl_link"
  R1b wasl_zero       word-initial alif with a vowel + U+06DF (اُ۟عْبُدُواْ) -> U+0671, meta "wasl_link"
  R2  wasl_prefix     unmarked alif after one or two prefix letters with vowels (و ف ب ل ك), before lam or a
                      letter with sukun or shadda (بِالْغَيْبِ، وَبِالْيَوْمِ، وَادْعُواْ، فَاتَّقُواْ) -> U+0671
  R3  silent_alif     alif + sukun (كَفَرُواْ، مِاْئَةَ) -> alif + U+06DF (Tanzil's never-pronounced alif)
  R3b silent_waw      waw + sukun right after a damma (أُوْلَٰٓئِكَ) -> waw + U+06DF
  R4  tanween         U+065E / U+0657 / U+0656 -> U+064C / U+064B / U+064D
  R4b tanween_carrier tanween written after its alif / alif maqsura carrier -> before it (مَرَضًا، هُدًى، سَمِيعًۢا)
  R4c tanween_iqlab   iqlab tanween written as vowel + small meem on the last letter (صُمُّۢ، كَافِرِۢ) -> tanween + meem
  R5  final_ya        U+06D2 -> U+0649 (Tanzil writes فِى، شَىْءٍ with alif maqsura)
  R6  tashil_dot      U+06EC on a non-alif letter: kept (it is the core's TASHEEL mark)
  R7  taqlil_or_imala U+06EA on a letter is written in place of the fatha: it becomes a fatha (Tanzil mark order),
                      the sign itself is kept as meta "taqlil_or_imala" (never core IMALA)
  R8  doubled_lam     the doubled lam the Warsh dabt leaves unmarked: relative pronouns (اَ۬لذِينَ، اَ۬لتِے، لِلذِينَ),
                      اَ۬ليْل, and the Name after a prefix (لِلهِ، وَلِلهِ) -> lam + shadda + fatha (pronunciation unchanged).
                      Not النبيء / النبوءة / لما: those are Nafi' readings, not dabt.
  R10a naql_damma     word-initial alif with a bare U+06DF after a word ending in a sakin or tanween (فَقَدُ ا۟وتِيَ)
  R10b naql           word-initial alif with a vowel only, same context (قَدَ اَفْلَحَ، خَلَوِ اِلَىٰ)
                      -> both: the alif is the dropped hamza's carrier -> alif + U+06DF (silent), meta "naql"
  R10c naql_badal     word-initial alif with a dagger alif (وَإِذَ اٰتَيْنَا): hamza dropped, the badal madd stays;
                      text kept, meta "naql_badal"
  R10d naql_article   naql into the article's lam (اِ۬لَارْضِ، وَبِالَاخِرَةِ): the alif after the voweled lam is the
                      hamza's carrier (silent, meta "naql") or, where the hint says so, the badal madd that followed the
                      hamza (kept, meta "naql_badal"). The text alone cannot tell الَاخِرة from الَامَٰنَٰت: hints come
                      from sites/warsh_sites.json.
  R10s naql_ibtida    the same alifs at the START of an ayah: an ayah read on its own starts with the hamza, so it
                      is restored (أَ / إِ / أُ / ءَا), meta "naql_ibtida"
  R11 hamzatain       a word-initial alif (vowel, zero or bare) after a word that ends in a hamza (جَآءَ اَجَلُهُمْ،
                      جَآءَ امْرُنَا): the second of two hamzas across words (tashil / ibdal / isqat by case); text kept,
                      meta "hamzatain"

  R12 hamza_compose   a hamza written as ya / final ya / waw + combining hamza (U+0654 / U+0655: أَنۢبِئْهُم،
                      يَسْتَهْزِۓُ) -> the precomposed ئ / ؤ the core recognises as a hamza; kashida + hamza below ->
                      kashida + hamza above (the core reads that pair as ء)

Unclassified (counted, left unchanged): U_bare_initial_alif, a word-initial alif with no mark at all elsewhere.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field

SIGNED = False                      # flips only with the reviewer sign-off recorded in DABT.md
ENABLED = False                     # kept for compatibility: the mapping is used only by the explicit drill mode

ALIF, WASL, MAQSURA, YA_BARREE = "ا", "ٱ", "ى", "ے"
FATHA, DAMMA, KASRA, SUKUN, SHADDA = "َ", "ُ", "ِ", "ْ", "ّ"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
DOT_HIGH, DOT_LOW, ZERO, DAGGER, IQLAB_MEEM = "۬", "۪", "۟", "ٰ", "ۢ"
VOWELS = {FATHA: "a", DAMMA: "u", KASRA: "i"}
VOWEL_MARK = {v: k for k, v in VOWELS.items()}
TANWEEN = {"ٞ": DAMMATAN, "ٗ": FATHATAN, "ٖ": KASRATAN}
TANWEEN_OUT = {FATHATAN, DAMMATAN, KASRATAN}
PREFIXES = set("وفبلك")
HAMZAS = set("ءأإؤئ")
HAMZA_MARKS = {"ٔ", "ٕ"}
DOUBLED_LAM_REST = {"ذين", "ذي", "ذى", "تي", "تى", "يل", "ه", "هم", "ذان", "تان", "تين", "ذين"}
RULES = ("R1", "R1b", "R2", "R3", "R3b", "R4", "R4b", "R4c", "R5", "R6", "R7", "R8",
         "R10a", "R10b", "R10c", "R10d", "R10s", "R11", "R12")
UNCLASSIFIED = ("U_bare_initial_alif",)


@dataclass(frozen=True)
class Normalised:
    text: str
    src: tuple[int, ...]                     # src[k] = index in the verbatim text of output character k
    meta: tuple[tuple[int, str, str], ...]   # (output index, kind, value)
    hits: Counter = field(default_factory=Counter)


def _is_mark(c: str) -> bool:
    return unicodedata.category(c) == "Mn"


def _clusters(word: list) -> list[list]:
    """[[base, src], [mark, src], ...] per letter: a base followed by its combining marks."""
    out: list[list] = []
    for c, i in word:
        if _is_mark(c) and out:
            out[-1].append((c, i))
        else:
            out.append([(c, i)])
    return out


def _initial_alif(cl, hits, pending, prev) -> None:
    """R1 / R1b wasl; otherwise R10a/b/c naql, R10s at the ayah start, R11 after a hamza."""
    base, src = cl[0][0]
    marks = [c for c, _ in cl[0][1:]]
    if DOT_HIGH in marks or DOT_LOW in marks:
        cl[0] = [(WASL, src)]
        hits["R1"] += 1
        pending.append((0, "wasl_link", next((VOWELS[m] for m in marks if m in VOWELS), "")))
        return
    if ZERO in marks and any(m in VOWELS for m in marks):
        cl[0] = [(WASL, src)]
        hits["R1b"] += 1
        pending.append((0, "wasl_link", next(VOWELS[m] for m in marks if m in VOWELS)))
        return
    if ZERO in marks:
        kind, vowel = "R10a", "u"
    elif DAGGER in marks:
        kind, vowel = "R10c", "a"
    elif marks and all(m in VOWELS for m in marks):
        kind, vowel = "R10b", VOWELS[marks[0]]
    elif not marks:
        kind, vowel = None, ""
    else:
        return
    if (prev is not None and prev[0] in HAMZAS                      # R11: second of two hamzas across words
            and not any(m in TANWEEN_OUT or m == SUKUN for m in prev[1])):   # (a tanween / sakin receives naql)
        hits["R11"] += 1
        pending.append((0, "hamzatain", vowel))
        return
    if kind is None:
        hits["U_bare_initial_alif"] += 1
        return
    if prev is None:                                                 # R10s: an ayah read alone starts on the hamza
        hits["R10s"] += 1
        if kind == "R10c":
            cl[0] = [("ء", src), (FATHA, src), (ALIF, src)]
        else:
            cl[0] = [("إ" if vowel == "i" else "أ", src), (VOWEL_MARK[vowel], src)]
        pending.append((0, "naql_ibtida", vowel))
        return
    hits[kind] += 1
    if kind == "R10c":
        pending.append((0, "naql_badal", vowel))
    else:
        cl[0] = [(ALIF, src), (ZERO, src)]
        pending.append((0, "naql", vowel))


def _word(word: list, hits: Counter, meta: list, base_out: int, prev, hint: str | None) -> list:
    cl = _clusters(word)
    pending = []                              # (cluster index, kind, value)
    if cl and cl[0][0][0] == ALIF:
        _initial_alif(cl, hits, pending, prev)
    # R2: one or two prefix letters, each with a vowel (وَ، بِ، وَبِ، فَلِ ...), then a bare alif, then lam / sakin
    for p in (1, 2):
        if (len(cl) >= p + 2 and all(cl[j][0][0] in PREFIXES and any(c in VOWELS for c, _ in cl[j][1:])
                                     for j in range(p))
                and len(cl[p]) == 1 and cl[p][0][0] == ALIF
                and (cl[p + 1][0][0] == "ل" or any(m in (SUKUN, SHADDA) for m, _ in cl[p + 1][1:])
                     or (len(cl[p + 1]) == 1 and cl[p + 1][0][0] not in "اويى"))):   # bare = hidden sakin
            cl[p] = [(WASL, cl[p][0][1])]
            hits["R2"] += 1
            break
    # R10d: naql into the article's lam: ٱ + lam WITH a vowel + alif
    w = next((j for j, c in enumerate(cl) if c[0][0] == WASL), None)
    if (w is not None and w + 2 < len(cl) and cl[w + 1][0][0] == "ل"
            and any(m in VOWELS for m, _ in cl[w + 1][1:]) and cl[w + 2][0][0] == ALIF
            and not any(m == DAGGER for m, _ in cl[w + 2][1:])):
        vowel = next(VOWELS[m] for m, _ in cl[w + 1][1:] if m in VOWELS)
        asrc = cl[w + 2][0][1]
        hits["R10d"] += 1
        if hint == "naql_badal":
            cl[w + 2] = [(ALIF, asrc)]
            pending.append((w + 2, "naql_badal", vowel))
        else:
            cl[w + 2] = [(ALIF, asrc), (ZERO, asrc)]
            pending.append((w + 2, "naql", vowel))
    for k, c in enumerate(cl):
        base, bsrc = c[0]
        marks = c[1:]
        if base == ALIF and any(m == SUKUN for m, _ in marks):                       # R3
            marks = [(ZERO, s) if m == SUKUN else (m, s) for m, s in marks]
            hits["R3"] += 1
        elif (base == "و" and k > 0 and any(m == SUKUN for m, _ in marks)            # R3b
              and (any(m == DAMMA for m, _ in cl[k - 1][1:])
                   or (k == 1 and cl[0][0][0] == ALIF and any(m == ZERO for m, _ in cl[0][1:])))):   # كُفَّارٌ ا۟وْلَٰٓئِكَ
            marks = [(ZERO, s) if m == SUKUN else (m, s) for m, s in marks]
            hits["R3b"] += 1
        if any(m in TANWEEN for m, _ in marks):                                       # R4
            marks = [(TANWEEN.get(m, m), s) for m, s in marks]
            hits["R4"] += sum(1 for m, _ in c[1:] if m in TANWEEN)
        if base in ("ي", YA_BARREE, MAQSURA, "و", "ـ") and any(m in HAMZA_MARKS for m, _ in marks):   # R12
            if base == "ـ":                         # the core reads kashida + hamza ABOVE as ء: below -> above
                marks = [("ٔ", s) if m == "ٕ" else (m, s) for m, s in marks]
            else:
                base = "ؤ" if base == "و" else "ئ"
                marks = [(m, s) for m, s in marks if m not in HAMZA_MARKS]
            hits["R12"] += 1
        elif base == YA_BARREE:                                                       # R5
            base = MAQSURA
            hits["R5"] += 1
        if base not in (ALIF, WASL) and any(m == DOT_HIGH for m, _ in marks):        # R6
            hits["R6"] += 1
        if base not in (ALIF, WASL) and any(m == DOT_LOW for m, _ in marks):         # R7
            has_vowel = any(m in VOWELS or m in TANWEEN_OUT for m, _ in marks)
            sign = next(s for m, s in marks if m == DOT_LOW)
            marks = [(m, s) for m, s in marks if m != DOT_LOW]
            if not has_vowel:                                 # Tanzil order: shadda, then the vowel, then the dagger
                at = next((j + 1 for j, (m, _) in enumerate(marks) if m == SHADDA), 0)
                marks = [*marks[:at], (FATHA, sign), *marks[at:]]
            hits["R7"] += 1
            pending.append((k, "taqlil_or_imala", ""))
        cl[k] = [(base, bsrc), *marks]
    # R4b: tanween after its carrier (alif / alif maqsura) moves onto the letter before the carrier
    for k in range(1, len(cl)):
        base = cl[k][0][0]
        if base not in (ALIF, MAQSURA):
            continue
        marks = cl[k][1:]
        tan = [(m, s) for m, s in marks if m in TANWEEN_OUT]
        if not tan and base == ALIF and [m for m, _ in marks][:2] == [FATHA, IQLAB_MEEM]:
            tan = [(FATHATAN, marks[0][1]), marks[1]]                       # سَمِيعاَۢ -> fathatan + meem
            rest = marks[2:]
        else:
            rest = [(m, s) for m, s in marks if m not in TANWEEN_OUT]
        if tan:
            cl[k - 1] = [*cl[k - 1], *tan]
            cl[k] = [cl[k][0], *rest]
            hits["R4b"] += 1
    # R4c: iqlab tanween written as a vowel + small meem on the word's last letter (صُمُّۢ، كَافِرِۢ) -> tanween + meem
    last = cl[-1] if cl else None
    if last and last[0][0] not in (ALIF, MAQSURA) and any(m == IQLAB_MEEM for m, _ in last[1:]):
        to_tan = {FATHA: FATHATAN, DAMMA: DAMMATAN, KASRA: KASRATAN}
        if any(m in to_tan for m, _ in last[1:]) and not any(m in TANWEEN_OUT for m, _ in last[1:]):
            cl[-1] = [last[0], *((to_tan.get(m, m), s) for m, s in last[1:])]
            hits["R4c"] += 1
    # R8: the unmarked doubled lam (relative pronouns, الليل, the Name after a prefix)
    for k in range(1, len(cl) - 1):
        if cl[k][0][0] != "ل" or len(cl[k]) != 1:
            continue
        before = cl[k - 1]
        after_article = before[0][0] == WASL
        after_li = before[0][0] == "ل" and any(m == KASRA for m, _ in before[1:]) and all(
            c[0][0] in PREFIXES for c in cl[:k - 1])
        rest = "".join(c[0][0] for c in cl[k + 1:])
        if (after_article or after_li) and rest in DOUBLED_LAM_REST:
            lsrc = cl[k][0][1]
            cl[k] = [cl[k][0], (SHADDA, lsrc), (FATHA, lsrc)]
            hits["R8"] += 1
            break
    flat: list = []
    starts = []
    for c in cl:
        starts.append(len(flat))
        flat.extend(c)
    for k, kind, value in pending:
        meta.append((base_out + starts[k], kind, value))
    return flat


def _last_base(flat: list):
    """(base letter, its marks) of the last letter of a converted word, pause marks skipped."""
    bases = [(c, j) for j, (c, _) in enumerate(flat) if not _is_mark(c) and unicodedata.category(c) != "Mn"
             and not ("ۖ" <= c <= "ۜ")]
    if not bases:
        return None
    c, j = bases[-1]
    marks = "".join(m for m, _ in flat[j + 1:] if _is_mark(m))
    if c == "ـ" and "ٔ" in marks:                 # a hamza carried by a kashida
        c = "ء"
    return c, marks


def normalise(text: str, hints: dict[int, str] | None = None) -> Normalised:
    """Convert one ayah (or any span starting at an ayah start) of KFGQPC Warsh text. Spaces are kept, so word
    indices do not move. `hints`: word index -> "naql_badal" (from sites/warsh_sites.json) for R10d."""
    hits: Counter = Counter()
    meta: list = []
    out: list = []
    word: list = []
    prev = None
    n = 0
    for i, c in enumerate(text + " "):
        if c.isspace():
            if word:
                flat = _word(word, hits, meta, len(out), prev, (hints or {}).get(n))
                out.extend(flat)
                prev = _last_base(flat)
                word = []
                n += 1
            if i < len(text):
                out.append((c, i))
        else:
            word.append((c, i))
    return Normalised("".join(c for c, _ in out), tuple(i for _, i in out), tuple(meta), hits)


def coverage(texts) -> Counter:
    """Rule and unclassified counts over many ayat: the reviewer's overview of what the mapping does."""
    total: Counter = Counter()
    for t in texts:
        total.update(normalise(t).hits if isinstance(t, str) else normalise(*t).hits)
    return total


__all__ = ["ENABLED", "Normalised", "RULES", "SIGNED", "UNCLASSIFIED", "coverage", "normalise"]
