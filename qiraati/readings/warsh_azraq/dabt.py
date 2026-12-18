"""KFGQPC Warsh dabt -> the core's Tanzil conventions, as a table of named rules. SWITCHED OFF until signed.

`normalise(text)` is a pure function: it returns the converted text, a map from every output character back to the
verbatim KFGQPC text (so a slot can always be shown on the original), the Warsh information the core has no mark for
(linking vowel of a wasl, taqlil/imala, a naql site), and which rule fired where. Nothing in the pipeline calls it
while `ENABLED` is False; `text.build_warsh_reference` only switches to it once the reviewer signs DABT.md.

Rules (ids are what the coverage report and the golden tests use):

  R1  wasl_marked     word-initial alif carrying a sila dot (U+06EC / U+06EA), with or without a vowel
                      -> U+0671; the vowel is the LINKING vowel of the previous word -> meta "wasl_link"
  R1b wasl_zero       word-initial alif with a vowel + U+06DF (اُ۟عْبُدُواْ) -> U+0671, meta "wasl_link"
  R2  wasl_prefix     unmarked alif after one or two prefix letters with vowels (و ف ب ل ك), before lam or a
                      letter with sukun or shadda (بِالْغَيْبِ، وَبِالْيَوْمِ، وَادْعُواْ، فَاتَّقُواْ) -> U+0671 (a madd
                      alif before a sukun or a doubled letter always carries the maddah sign in this dabt)
  R3  silent_alif     alif + sukun (كَفَرُواْ، مِاْئَةَ) -> alif + U+06DF (Tanzil's never-pronounced alif)
  R3b silent_waw      waw + sukun right after a damma (أُوْلَٰٓئِكَ) -> waw + U+06DF
  R4  tanween         U+065E / U+0657 / U+0656 -> U+064C / U+064B / U+064D
  R4b tanween_carrier tanween written after its alif / alif maqsura carrier (مَرَضاٗ، هُدىٗ، رَغَداً) -> before it
                      (مَرَضًا، هُدًى); fatha + iqlab meem after the carrier (سَمِيعاَۢ) -> fathatan + meem before it
  R5  final_ya        U+06D2 -> U+0649 (Tanzil writes فِى، شَىْءٍ with alif maqsura)
  R6  tashil_dot      U+06EC on a non-alif letter: kept (it is the core's TASHEEL mark)
  R7  taqlil_or_imala U+06EA on a letter: written in place of the fatha, so it becomes a fatha (unless a vowel is
                      already written); the core would read U+06EA as Hafs imala, so the sign itself is kept only
                      as meta "taqlil_or_imala" for the Warsh rules registry to resolve

Known gaps (measured by scripts/warsh_dabt_crosscheck.py; proposals in DABT.md, not implemented):
  lafz al-jalala after a prefix written without shadda (لِلهِ); noon sakin / tanween before idgham written with
  sukun, and the next letter with shadda (مَنْ يَّقُولُ), where the core reads an explicit sukun on noon as izhar.

Unclassified (counted, left unchanged, for the reviewer): a bare U+06DF on a word-initial alif (ا۟وْلَٰٓئِكَ),
a word-initial alif with a vowel only (likely a naql site: meta "naql_site?"), a word-initial alif with U+0670.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field

ENABLED = False                     # flips with the reviewer sign-off recorded in DABT.md

ALIF, WASL, MAQSURA, YA_BARREE = "ا", "ٱ", "ى", "ے"
FATHA, DAMMA, KASRA, SUKUN, SHADDA = "َ", "ُ", "ِ", "ْ", "ّ"
FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
DOT_HIGH, DOT_LOW, ZERO, DAGGER, IQLAB_MEEM = "۬", "۪", "۟", "ٰ", "ۢ"
VOWELS = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWEEN = {"ٞ": DAMMATAN, "ٗ": FATHATAN, "ٖ": KASRATAN}
TANWEEN_OUT = {FATHATAN, DAMMATAN, KASRATAN}
PREFIXES = set("وفبلك")
RULES = ("R1", "R1b", "R2", "R3", "R3b", "R4", "R4b", "R5", "R6", "R7")
UNCLASSIFIED = ("U1_bare_zero_initial_alif", "U2_vowel_only_initial_alif", "U3_dagger_initial_alif")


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


def _word(word: list, hits: Counter, meta: list, base_out: int) -> list:
    cl = _clusters(word)
    pending_meta = []                         # (cluster index, kind, value)
    # R1 / R1b / unclassified initial alifs
    if cl and cl[0][0][0] == ALIF:
        marks = [c for c, _ in cl[0][1:]]
        if DOT_HIGH in marks or DOT_LOW in marks:
            vowel = next((VOWELS[m] for m in marks if m in VOWELS), "")
            cl[0] = [(WASL, cl[0][0][1])]
            hits["R1"] += 1
            pending_meta.append((0, "wasl_link", vowel))
        elif ZERO in marks and any(m in VOWELS for m in marks):
            vowel = next(VOWELS[m] for m in marks if m in VOWELS)
            cl[0] = [(WASL, cl[0][0][1])]
            hits["R1b"] += 1
            pending_meta.append((0, "wasl_link", vowel))
        elif ZERO in marks:
            hits["U1_bare_zero_initial_alif"] += 1
        elif DAGGER in marks:
            hits["U3_dagger_initial_alif"] += 1
        elif marks and all(m in VOWELS for m in marks):
            hits["U2_vowel_only_initial_alif"] += 1
            pending_meta.append((0, "naql_site?", VOWELS[marks[0]]))
    # R2: one or two prefix letters, each with a vowel (وَ، بِ، وَبِ، فَلِ ...), then a bare alif, then lam
    for p in (1, 2):
        if (len(cl) >= p + 2 and all(cl[j][0][0] in PREFIXES and any(c in VOWELS for c, _ in cl[j][1:])
                                     for j in range(p))
                and len(cl[p]) == 1 and cl[p][0][0] == ALIF
                and (cl[p + 1][0][0] == "ل" or any(m in (SUKUN, SHADDA) for m, _ in cl[p + 1][1:]))):
            cl[p] = [(WASL, cl[p][0][1])]
            hits["R2"] += 1
            break
    for k, c in enumerate(cl):
        base, bsrc = c[0]
        marks = c[1:]
        # R3: alif + sukun -> alif + rounded zero
        if base == ALIF and any(m == SUKUN for m, _ in marks):
            marks = [(ZERO, s) if m == SUKUN else (m, s) for m, s in marks]
            hits["R3"] += 1
        # R3b: waw + sukun right after a damma is the silent waw of أُوْلَٰٓئِكَ / أُوْلُواْ (a madd waw is bare here)
        elif (base == "و" and k > 0 and any(m == SUKUN for m, _ in marks)
              and any(m == DAMMA for m, _ in cl[k - 1][1:])):
            marks = [(ZERO, s) if m == SUKUN else (m, s) for m, s in marks]
            hits["R3b"] += 1
        # R4: Maghribi tanween forms
        if any(m in TANWEEN for m, _ in marks):
            marks = [(TANWEEN.get(m, m), s) for m, s in marks]
            hits["R4"] += sum(1 for m, _ in c[1:] if m in TANWEEN)
        # R5: final ya
        if base == YA_BARREE:
            base = MAQSURA
            hits["R5"] += 1
        # R6 / R7
        if base not in (ALIF, WASL) and any(m == DOT_HIGH for m, _ in marks):
            hits["R6"] += 1
        if base not in (ALIF, WASL) and any(m == DOT_LOW for m, _ in marks):
            # the Warsh dabt writes the taqlil / imala sign IN PLACE OF the fatha (أَبْصٰ۪رِهِمْ، مُوس۪ىٰ): the letter's
            # vowel is a fatha (inclined), so the fatha comes back when no other vowel is written
            has_vowel = any(m in VOWELS or m in TANWEEN_OUT for m, _ in marks)
            sign = next(s for m, s in marks if m == DOT_LOW)
            marks = [(m, s) for m, s in marks if m != DOT_LOW]
            if not has_vowel:                                 # Tanzil order: shadda, then the vowel, then the dagger
                at = next((j + 1 for j, (m, _) in enumerate(marks) if m == SHADDA), 0)
                marks = [*marks[:at], (FATHA, sign), *marks[at:]]
            hits["R7"] += 1
            pending_meta.append((k, "taqlil_or_imala", ""))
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
    flat: list = []
    starts = []
    for c in cl:
        starts.append(len(flat))
        flat.extend(c)
    for k, kind, value in pending_meta:
        meta.append((base_out + starts[k], kind, value))
    return flat


def normalise(text: str) -> Normalised:
    """Convert one ayah (or any span) of KFGQPC Warsh text. Spaces are kept, so word indices do not move."""
    hits: Counter = Counter()
    meta: list = []
    out: list = []
    word: list = []
    for i, c in enumerate(text + " "):
        if c.isspace():
            if word:
                out.extend(_word(word, hits, meta, len(out)))
                word = []
            if i < len(text):
                out.append((c, i))
        else:
            word.append((c, i))
    return Normalised("".join(c for c, _ in out), tuple(i for _, i in out), tuple(meta), hits)


def coverage(texts) -> Counter:
    """Rule and unclassified counts over many ayat: the reviewer's overview of what the mapping does."""
    total: Counter = Counter()
    for t in texts:
        total.update(normalise(t).hits)
    return total


__all__ = ["ENABLED", "Normalised", "RULES", "UNCLASSIFIED", "coverage", "normalise"]
