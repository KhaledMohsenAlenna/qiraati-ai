"""Guard on quran-transcript's character -> phoneme mappings.

Observed on qdat (5:109, words 7-14): every mapping after a point drifted by a constant -4 phonemes, so ikhfa on
أَنتَ pointed at كَء and the tashdeed of عَلَّـٰمُ at تَع. Whatever rewrite step loses the positions, the symptom is
generic and checkable: a consonant's mapped span must start with a phoneme that letter can become.

check_mappings() anchors every unambiguous consonant, finds the most likely offset per consonant with a Viterbi pass
over offsets (a constant offset is cheap to keep, a change costs CHANGE), and returns repaired mappings plus a report.
A drift that cannot be explained by offsets is reported, never patched silently."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("tajweed_eval.mapping")

NOON_MOKHFAH, MEEM_MOKHFAH, HAMZA_MOSAHALA = "ں", "۾", "ٲ"
# what a written letter may start as in the phonemes (assimilation, nasalisation, tasheel, ta marbuta)
SHAMSI = set("تثدذرزسشصضطظلن")
REALIZE = {"ن": set("نںم۾يولر") | {NOON_MOKHFAH, MEEM_MOKHFAH}, "م": {"م", MEEM_MOKHFAH, "ب"},
           "ل": SHAMSI,                                   # the article's lam assimilates into a sun letter
           "ت": {"ت", "ط", "د"}, "د": {"د", "ت"}, "ذ": {"ذ", "ظ"}, "ث": {"ث", "ذ"},   # idgham mutajanisayn
           "ء": {"ء", HAMZA_MOSAHALA}, "أ": {"ء", HAMZA_MOSAHALA}, "إ": {"ء"}, "ؤ": {"ء"}, "ئ": {"ء"},
           "ة": {"ت", "ه"}}
SKIP = set("اوىيٱـ ")          # letters that may be madd tokens, silent, or inserted: not anchors
CONSONANTS = set("بتثجحخدذرزسشصضطظعغفقكلمنهءأإؤئة")
OFFSETS = np.arange(-8, 9)
CHANGE, MISS = 3.0, 1.0


@dataclass(frozen=True)
class MappingReport:
    n_anchors: int
    mismatches_before: int
    mismatches_after: int
    offsets: tuple                 # (char index where an offset starts, offset) for each non-zero run (viterbi)
    repaired: bool
    consistent: bool               # after repair, mismatches are at most max(1, 15%) of anchors
    method: str = "none"           # none | lengths (positions rebuilt from per-char lengths) | offsets | lengths+offsets
    residual: tuple = ()           # (char index, char, mapped span, phonemes around it) for anchors still mismatched

    @property
    def summary(self) -> str:
        res = " ".join(f"{c}@{i}:{sp}~{ctx}" for i, c, sp, ctx in self.residual[:6])
        return (f"anchors={self.n_anchors} mismatches {self.mismatches_before}->{self.mismatches_after} "
                f"method={self.method} offsets={list(self.offsets)} repaired={self.repaired} "
                f"consistent={self.consistent}" + (f" residual: {res}" if res else ""))


def _ok(ch: str, ph: str, k: int) -> bool:
    return 0 <= k < len(ph) and ph[k] in REALIZE.get(ch, {ch})


def _anchors(text: str, maps) -> list:
    return [i for i, ch in enumerate(text)
            if ch in CONSONANTS and ch not in SKIP and i < len(maps) and not maps[i][2] and maps[i][1] > maps[i][0]]


def _miss(text, phonemes, maps, anchors) -> list:
    return [i for i in anchors if not _ok(text[i], phonemes, maps[i][0])]


def from_lengths(maps, n: int):
    """Positions rebuilt as a running sum of each character's mapped length. Valid when the lengths tile the phoneme
    string exactly (sum == n). This undoes a displaced block, which shows up as an overlap where it starts and a gap
    where it ends; quran-transcript showed exactly that on 5:109 after a doubled noon."""
    lens = [e - s for s, e, _ in maps]
    if any(l < 0 for l in lens) or sum(lens) != n:
        return None
    out, pos = [], 0
    for (s, e, d), l in zip(maps, lens):
        out.append((pos, pos + l, d)); pos += l
    return out


def _viterbi(text, phonemes, maps, anchors):
    cost = np.array([[0.0 if _ok(text[i], phonemes, maps[i][0] + d) else MISS for d in OFFSETS] for i in anchors])
    D = len(OFFSETS); z = int(np.where(OFFSETS == 0)[0][0])
    acc = cost[0] + np.where(np.arange(D) == z, 0.0, CHANGE); back = np.zeros((len(anchors), D), int)
    for t in range(1, len(anchors)):
        jump = np.full(D, acc.min() + CHANGE)
        back[t] = np.where(acc <= jump, np.arange(D), int(acc.argmin()))
        acc = np.minimum(acc, jump) + cost[t]
    path = [int(acc.argmin())]
    for t in range(len(anchors) - 1, 0, -1):
        path.append(back[t][path[-1]])
    off = OFFSETS[np.array(path[::-1])]
    runs, prev = [], 0
    for i, d in zip(anchors, off):
        if d != prev:
            runs.append((i, int(d))); prev = d
    if not np.any(off != 0):
        return None, ()
    per_char = np.zeros(len(maps), int); j = 0
    for c in range(len(maps)):
        while j + 1 < len(anchors) and anchors[j + 1] <= c:
            j += 1
        per_char[c] = off[j] if anchors[0] <= c else off[0]
    n = len(phonemes)
    return [(min(n, max(0, s + int(d))), min(n, max(0, e + int(d))), dl) for (s, e, dl), d in zip(maps, per_char)], tuple(runs)


def check_mappings(text: str, phonemes: str, mappings) -> tuple[tuple, MappingReport]:
    """Try: the original positions; positions rebuilt from lengths; a piecewise-constant offset repair on either.
    Keep the candidate with the fewest anchor mismatches (the original wins ties). Log every repair, and log an
    error with the residual anchors when even the best candidate is inconsistent."""
    maps = [tuple(m) for m in mappings]
    anchors = _anchors(text, maps)
    if not anchors:
        return tuple(maps), MappingReport(0, 0, 0, (), False, True)
    before = len(_miss(text, phonemes, maps, anchors))
    cands = [("none", maps, ())]
    lm = from_lengths(maps, len(phonemes))
    if lm is not None:
        cands.append(("lengths", lm, ()))
    for name, base, _ in list(cands):
        if len(_miss(text, phonemes, base, anchors)):
            vm, runs = _viterbi(text, phonemes, base, anchors)
            if vm is not None:
                cands.append(("offsets" if name == "none" else "lengths+offsets", vm, runs))
    scored = [(len(_miss(text, phonemes, m, anchors)), k, name, m, runs) for k, (name, m, runs) in enumerate(cands)]
    after, _, method, best, runs = min(scored)
    limit = max(1, int(0.15 * len(anchors)))
    repaired = method != "none" and after < before and after <= limit    # never apply a repair that still fails
    if not repaired:
        method, best, runs, after = "none", maps, (), before
    consistent = after <= limit
    residual = tuple((i, text[i], best[i][:2], phonemes[max(0, best[i][0] - 2):best[i][0] + 3])
                     for i in _miss(text, phonemes, best, anchors))
    rep = MappingReport(len(anchors), before, after, runs, repaired, consistent, method, residual)
    if repaired:
        log.warning("phoneme mapping repaired: %s | %s", text, rep.summary)
    if not consistent:
        log.error("phoneme mapping inconsistent: %s | %s", text, rep.summary)
    return tuple(best), rep
