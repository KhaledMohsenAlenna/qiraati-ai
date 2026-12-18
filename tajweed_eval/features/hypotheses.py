"""Hypotheses as edits of the reference's own tokens inside a slot's phoneme span (one token per character)."""
from __future__ import annotations

from ..acoustic.vocab import FATHA, DAMMA, KASRA, MADD_TOKENS, MEEM_MOKHFAH, NOON_MOKHFAH, QALQALA
from ..rules.spec import DURATION_CANDIDATES
from ..rules.types import Rule, Slot

JALALAH_LOOKAHEAD = 3   # the Name's unwritten alif is phonetized after the doubled lam's own span: the one place a
                        # madd may sit past its mapped span (quran-transcript's AddAlifIsmAllah). Nothing else may.
LEEN_RULES = {Rule.MADD_LEEN, Rule.MADD_LEEN_HARFI}
STRICT_GHUNNA = {Rule.IKHFA: {NOON_MOKHFAH}, Rule.IQLAB: {MEEM_MOKHFAH}, Rule.IKHFA_SHAFAWI: {MEEM_MOKHFAH},
                 Rule.IDGHAM_GHUNNA: {"ن", "م", "ي", "و"}, Rule.IDGHAM_SHAFAWI: {"م"},
                 Rule.NOON_MOSHADDADAH: {"ن"}, Rule.MEEM_MOSHADDADAH: {"م"}}


def _runs(s: str):
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        yield i, j, s[i]
        i = j


def _longest_run(s: str, chars) -> tuple[int, int, str] | None:
    best = None
    for a, b, c in _runs(s):
        if c in chars and (best is None or b - a > best[1] - best[0]):
            best = (a, b, c)
    return best


_READING_HYPOTHESES: dict = {}      # ReadingRule id -> fn(slot, phonemes, span, unit_vowel, letter) -> edits


def register_reading_hypotheses(rule_id: str, fn) -> None:
    """Hypotheses for a reading's own rule (a ReadingRule id such as 'warsh.naql'). Core Rule values are refused:
    the Hafs branches below are never replaced."""
    if rule_id in {r.value for r in Rule}:
        raise ValueError(f"{rule_id!r} is a core Rule: its hypotheses are built in")
    if "." not in rule_id:
        raise ValueError(f"{rule_id!r} is not a namespaced reading rule id")
    _READING_HYPOTHESES[rule_id] = fn


def reading_edits(slot: Slot, phonemes: str, span, unit_vowel=None, letter=None) -> dict:
    """The registered hypotheses of a reading rule, or {} (no hypotheses: the slot is never scored)."""
    fn = _READING_HYPOTHESES.get(getattr(slot.rule, "value", ""))
    return fn(slot, phonemes, span, unit_vowel, letter) if fn is not None and span is not None else {}


def slot_edits(slot: Slot, phonemes: str, span: tuple[int, int], unit_vowel: str | None = None,
               letter: str | None = None) -> dict:
    """label -> (start, end, replacement) in phoneme indices. The first entry is the canonical reading (no-op edit).
    Strict: the slot's own sound must lie inside its mapped span [a, b), with no look-ahead (except the Name's
    madd). Ikhfa needs the nasal ں, iqlab and ikhfa shafawi ۾, tashdeed its own letter doubled. Empty dict when it
    does not: the slot is then not judged ('reference_mismatch'), never patched from a neighbouring window."""
    if not isinstance(slot.rule, Rule):                  # a reading's own rule: only its registered hypotheses
        return reading_edits(slot, phonemes, span, unit_vowel, letter)
    a, b = span
    b = min(len(phonemes), b)
    r = slot.rule
    if r.value.startswith("madd_"):
        end = min(len(phonemes), b + JALALAH_LOOKAHEAD) if "jalalah" in (slot.note or "") else b
        run = _longest_run(phonemes[a:end], MADD_TOKENS)
        if run is None and r in LEEN_RULES:
            # quran-transcript writes a leen madd of n harakat as the glide repeated n - 1 times (يْ -> ييي for 4)
            g = _longest_run(phonemes[a:end], {"ي", "و"})
            if g is None:
                return {}
            s, e, c = a + g[0], a + g[1], g[2]
            canon = e - s + 1
            out = {f"len_{canon}": (s, e, c * (canon - 1))}
            out.update({f"len_{n}": (s, e, c * (n - 1)) for n in DURATION_CANDIDATES if n != canon and n >= 2})
            return out
        if run is None:
            return {}
        s, e, c = a + run[0], a + run[1], run[2]
        canon = e - s
        out = {f"len_{canon}": (s, e, c * canon)}
        out.update({f"len_{n}": (s, e, c * n) for n in DURATION_CANDIDATES if n != canon})
        return out
    if r == Rule.TASHDEED:
        run = _longest_run(phonemes[a:b], {letter} if letter else set(phonemes[a:b]) - MADD_TOKENS)
        if run is None or run[1] - run[0] < 2:
            return {}
        s, e, c = a + run[0], a + run[1], run[2]
        return {"doubled": (s, e, c * (e - s)), "single": (s, e, c)}
    if r in (Rule.QALQALA_SUGHRA, Rule.QALQALA_KUBRA):
        k = phonemes.find(QALQALA, a, b)
        if k < 0:
            return {}
        vowel = {"a": FATHA, "u": DAMMA, "i": KASRA}.get(unit_vowel or "", KASRA)
        return {"qalqala": (k, k + 1, QALQALA), "none": (k, k + 1, ""), "full_vowel": (k, k + 1, vowel)}
    run = _longest_run(phonemes[a:b], STRICT_GHUNNA.get(r, set()))
    if run is None:
        return {}
    s, e, c = a + run[0], a + run[1], run[2]
    L = e - s
    if r in (Rule.IKHFA, Rule.IQLAB, Rule.IKHFA_SHAFAWI):
        plain = "م" if r == Rule.IKHFA_SHAFAWI else "ن"
        return {r.value.split("_")[0]: (s, e, c * L), "izhar": (s, e, plain)}
    if r in (Rule.IDGHAM_GHUNNA, Rule.IDGHAM_SHAFAWI):
        plain = "م" if r == Rule.IDGHAM_SHAFAWI else "ن"
        return {"idgham": (s, e, c * L), "izhar": (s, e, plain + c), "no_ghunna": (s, e, c)}
    if r in (Rule.NOON_MOSHADDADAH, Rule.MEEM_MOSHADDADAH):
        if L < 2:
            return {}
        return {"ghunna_complete": (s, e, c * L), "ghunna_partial": (s, e, c * max(1, L // 2)), "no_ghunna": (s, e, c)}
    return {}


def apply_edits(phonemes: str, edits: list[tuple[int, int, str]]) -> str | None:
    """Apply non-overlapping edits; None if any two overlap."""
    out, pos = [], 0
    for s, e, rep in sorted(edits):
        if s < pos:
            return None
        out.append(phonemes[pos:s]); out.append(rep); pos = e
    out.append(phonemes[pos:])
    return "".join(out)


_ANCHOR_CHARS = {Rule.IKHFA: {NOON_MOKHFAH}, Rule.IQLAB: {MEEM_MOKHFAH}, Rule.IKHFA_SHAFAWI: {MEEM_MOKHFAH},
                 Rule.IDGHAM_GHUNNA: {"ن", "م", "ي", "و"}, Rule.IDGHAM_SHAFAWI: {"م"},
                 Rule.NOON_MOSHADDADAH: {"ن"}, Rule.MEEM_MOSHADDADAH: {"م"}}


def anchored_edits(slot: Slot, phonemes: str, window: tuple[int, int], letter: str,
                   unit_vowel: str | None = None) -> dict:
    """Fallback when the mapped span holds no expected pattern: look for the slot's own sound in a wider window
    (its word, plus the next word's onset for cross-word ghunna), nearest to the window start, then build the usual
    hypotheses on that run. Tashdeed looks for its own letter doubled, ghunna rules for their nasal tokens."""
    a, b = max(0, window[0]), min(len(phonemes), window[1])
    r = slot.rule
    if r == Rule.TASHDEED:
        chars, min_len = {letter}, 2
    elif r in _ANCHOR_CHARS:
        chars, min_len = _ANCHOR_CHARS[r], 2 if r in (Rule.NOON_MOSHADDADAH, Rule.MEEM_MOSHADDADAH) else 1
    elif r.value.startswith("madd_"):
        chars, min_len = MADD_TOKENS, 1
    elif r in (Rule.QALQALA_SUGHRA, Rule.QALQALA_KUBRA):
        k = phonemes.find(QALQALA, a, b)
        return slot_edits(slot, phonemes, (k, k + 1), unit_vowel) if k >= 0 else {}
    else:
        return {}
    for s, e, c in _runs(phonemes[a:b]):
        if c in chars and e - s >= min_len:
            return slot_edits(slot, phonemes, (a + s, a + e), unit_vowel)
    return {}
