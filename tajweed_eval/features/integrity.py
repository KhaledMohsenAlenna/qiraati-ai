"""Reading-integrity gate (M2): was each word read as written (letters and harakat), before any tajweed is judged?

A word that was not read as written (a letter or haraka changed, a part skipped, a syllable repeated) is lahn jali.
Its tajweed slots are then `not_judged` with reason `lahn_jali`: we never paint a red tajweed mark on a word whose
letters were wrong, and the slot never enters a calibration pool.

Per word, three pieces of evidence:
  heard    the greedy CTC string over the word's frames, compared with the reference on the *skeleton* (letters +
           short vowels; madd length, ghunna, qalqala echo and gemination length are tajweed, not integrity);
           quran-transcript's explain_error classifies the difference when it is installed;
  confirm  a likelihood-ratio test on the same frames: log P(frames | heard word) - log P(frames | reference word)
           must exceed LJ_MARGIN nats (greedy CTC alone is too noisy to accuse a reader);
  inserted the insertion path of acoustic.ctc.viterbi_insertions: frames absorbed by garbage after the previous
           word (repetitions, added words) beyond INS_MIN_FRAMES.
LJ_MARGIN and INS_MIN_FRAMES are design values; the M2 gate measures false flags on qdat adult words (target <= 1%)
and detection on synthetic splices (target >= 90%)."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..acoustic.ctc import log_likelihood, viterbi_insertions
from ..acoustic.vocab import FATHA_MOMALA, HAMZA_MOSAHALA, MADD_TOKENS, MEEM_MOKHFAH, NOON_MOKHFAH, QALQALA, SAKT

LJ_MARGIN = 4.0          # nats: the heard word must explain the frames this much better than the written word
INS_MIN_FRAMES = 4       # garbage frames before a word that count as an inserted / repeated sound
CONTEXT = 1              # reference tokens of context on each side of the word window
BLEED_PAD_FRAMES = (2, 4)  # frames a word's window is widened by when its edge sound fell just outside (verify on M2)
OK, LAHN_JALI, NOT_ASSESSED = "ok", "lahn_jali", "not_assessed"
_TAJWEED_ONLY = {QALQALA: "", SAKT: "", NOON_MOKHFAH: "ن", MEEM_MOKHFAH: "م", FATHA_MOMALA: "َ", "ـ": "ا",
                 HAMZA_MOSAHALA: "ء", "ۥ": "و", "ۦ": "ي"}


@dataclass
class WordIntegrity:
    word: int
    status: str
    heard: str = ""
    expected: str = ""
    dll: float = float("nan")
    inserted_frames: int = 0
    kind: str = ""                  # substitution | deletion | insertion | haraka
    errors: list = field(default_factory=list)   # explain_error summaries when available


def skeleton(ph: str) -> str:
    """Letters and short vowels only: tajweed variations (lengths, ghunna, echo, imalah, tasheel) are removed, and
    runs of a token collapse to one (so a short madd or a missing gemination is not an integrity error)."""
    s = "".join(_TAJWEED_ONLY.get(c, c) for c in ph)
    out = []
    for c in s:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


_HARAKAT = "َُِ"


def _tajweed_vowels_removed(exp: str, heard: str) -> str:
    """The heard string without vowels that are tajweed, not letters: a full vowel in place of (or after) a
    qalqala echo (the judge's full_vowel hypothesis) and a final vowel where the reference stops on a sakin (a waqf
    form). Both are scored as tajweed; neither makes the word lahn jali."""
    qal = {exp[i - 1] for i in range(1, len(exp)) if exp[i] == QALQALA}
    out = [c for i, c in enumerate(heard) if not (c in _HARAKAT and i > 0 and heard[i - 1] in qal)]
    if out and out[-1] in _HARAKAT and exp and exp[-1] not in _HARAKAT:
        out = out[:-1]
    return "".join(out)


def same_word(exp: str, heard: str) -> bool:
    return skeleton(_tajweed_vowels_removed(exp, heard)) == skeleton(exp)


def _kind(exp: str, got: str) -> str:
    if len(got) > len(exp) + 1:
        return "insertion"
    if len(got) < len(exp) - 1:
        return "deletion"
    cons = lambda x: "".join(c for c in x if c not in "َُِا")
    return "substitution" if cons(exp) != cons(got) else "haraka"


def greedy_span(post, f0: int, f1: int) -> str:
    ids = np.asarray(post.phonemes[max(0, f0):min(post.n_frames, f1)]).argmax(1)
    toks, prev = [], None
    for i in ids:
        if i != prev and i != post.vocab.blank:
            toks.append(post.vocab.id2tok[int(i)])
        prev = i
    return "".join(toks)


@lru_cache(maxsize=256)
def _upstream_mappings(text: str):
    from quran_transcript import quran_phonetizer  # type: ignore
    from ..text.reference import default_moshaf
    return quran_phonetizer(text, default_moshaf(), remove_spaces=True)


def _confirm(post, al, phon: str, a: int, b: int, heard: str) -> float:
    """log P(frames | heard word) - log P(frames | written word), with CONTEXT reference tokens on both sides and
    the frames those tokens were aligned to (plus 2 frames of slack)."""
    lo, hi = max(0, a - CONTEXT), min(len(phon), b + CONTEXT)
    s0, s1 = al.hard_span(lo, lo), al.hard_span(hi - 1, hi - 1)
    hs = al.hard_span(a, b - 1)
    g0 = max(0, min(x[0] for x in (s0, hs) if x) - 2)
    g1 = min(post.n_frames, max(x[1] for x in (s1, hs) if x) + 2)
    lp = post.phonemes[g0:g1]
    try:
        ll_ref = log_likelihood(lp, post.vocab.ids(phon[lo:a] + phon[a:b] + phon[b:hi]), post.vocab.blank)
        ll_alt = log_likelihood(lp, post.vocab.ids(phon[lo:a] + heard + phon[b:hi]), post.vocab.blank)
    except KeyError:
        return float("nan")
    if not np.isfinite(ll_ref):
        return float("inf") if np.isfinite(ll_alt) else float("nan")
    return float(ll_alt - ll_ref)


def strip_bleed(heard: str, exp: str, prev_tail: str, next_head: str, most: int = 2) -> str | None:
    """Greedy decoding over a word's frames can catch the neighbouring word's adjacent sound (a CTC spike that falls
    just past the Viterbi boundary: وَمَآ heard as «وَمَااااء» before أُنزِلَ). When dropping at most `most` tokens at
    either edge, each matching the neighbour's adjacent phonemes, leaves the written word, return what remains;
    else None (a real substitution / insertion stays for the likelihood test)."""
    for pre in range(most + 1):
        for suf in range(most + 1):
            if not pre and not suf or pre + suf >= len(heard):
                continue
            if pre and not prev_tail.endswith(heard[:pre]):
                continue
            if suf and not next_head.startswith(heard[len(heard) - suf:]):
                continue
            h = heard[pre:len(heard) - suf]
            if same_word(exp, h):
                return h
    return None


def _move_stutters(out: dict, words: list) -> None:
    """Extra sounds heard at the end of word k that repeat the start of word k+1 belong to k+1 (a stutter)."""
    for i, w in enumerate(words[:-1]):
        r, nx = out.get(w), out.get(words[i + 1])
        if r is None or nx is None or r.status != LAHN_JALI:
            continue
        he, ex, nxt = skeleton(r.heard), skeleton(r.expected), skeleton(nx.expected)
        if len(he) <= len(ex):
            continue
        tail = he[len(ex):]
        same_head = sum(x == y for x, y in zip(he, ex)) >= len(ex) - 1    # the word itself was read (one slip)
        if same_head and len(tail) >= 2 and nxt.startswith(tail[:2]):
            nx.status, nx.kind, nx.dll = LAHN_JALI, "insertion", r.dll
            nx.heard = tail + nx.heard
            r.status, r.kind = OK, ""


def explain(layer, heard_chunk: str) -> list:
    """quran-transcript's explain_error on the chunk's greedy heard string: (uthmani_pos, type, expected, heard) of
    letter and haraka errors only (tajweed-type errors belong to the judge). [] when the library is missing."""
    try:
        from quran_transcript import explain_error  # type: ignore
        out = _upstream_mappings(layer.text)
        errs = explain_error(layer.text, out.phonemes, heard_chunk, out.mappings)
    except Exception:
        return []
    return [(tuple(e.uthmani_pos), e.error_type, e.speech_error_type, e.expected_ph, e.preditected_ph)
            for e in errs if e.error_type in ("normal", "tashkeel")]


def word_integrity(ref, layer, post, al, word_spans: dict | None = None, margin: float = LJ_MARGIN,
                   use_upstream: bool = True) -> dict[int, WordIntegrity]:
    """word -> WordIntegrity for every word of the chunk. word_spans: word -> (a, b) phoneme range (computed from
    the layer when not given)."""
    from .extract import span_in_layer
    phon = layer.phonemes
    spans = word_spans or {w: span_in_layer(ref, layer, ref.word_spans[w])
                           for w in range(layer.first_word, layer.last_word + 1)}
    words = [w for w in sorted(spans) if spans[w] is not None]
    out: dict[int, WordIntegrity] = {}
    inserted = {}
    try:                                                   # insertion path: garbage after each word but the last
        lasts = [spans[w][1] - 1 for w in words[:-1]]
        _, frames, _ = viterbi_insertions(post.phonemes, post.vocab.ids(phon), post.vocab.blank, lasts)
        inserted = {words[i + 1]: int(f) for i, f in enumerate(frames)}
    except (KeyError, IndexError, ValueError):
        pass
    for w in words:
        a, b = spans[w]
        hs = al.hard_span(a, b - 1)
        if hs is None:
            out[w] = WordIntegrity(w, NOT_ASSESSED); continue
        f0, f1 = hs
        heard, exp = greedy_span(post, f0, f1), phon[a:b]
        ins = inserted.get(w, 0)
        if same_word(exp, heard) and ins < INS_MIN_FRAMES:
            out[w] = WordIntegrity(w, OK, heard, exp, 0.0, ins); continue
        if ins < INS_MIN_FRAMES:
            # boundary bleed both ways: a neighbour's sound inside the window, or the word's own edge sound just
            # outside it (the same spike shift): widen by a few frames, drop neighbour sounds, compare again
            kept = None
            for pad in (0,) + BLEED_PAD_FRAMES:
                h = heard if not pad else greedy_span(post, max(0, f0 - pad), min(post.n_frames, f1 + pad))
                kept = h if pad and same_word(exp, h) else strip_bleed(h, exp, phon[max(0, a - 2):a], phon[b:b + 2])
                if kept is not None:
                    break
            if kept is not None:
                out[w] = WordIntegrity(w, OK, kept, exp, 0.0, ins); continue
        if ins >= INS_MIN_FRAMES:                         # a repetition sits just before the word: hear it too
            heard = greedy_span(post, max(0, f0 - ins - 1), f0) + heard
        if not same_word(exp, heard):
            heard = _tajweed_vowels_removed(exp, heard)
        dll = _confirm(post, al, phon, a, b, heard)
        bad = (np.isfinite(dll) and dll > margin) or dll == np.inf
        out[w] = WordIntegrity(w, LAHN_JALI if bad else OK, heard, exp, float(dll), ins,
                               _kind(skeleton(exp), skeleton(heard)) if bad else "")
    _move_stutters(out, words)
    if use_upstream and any(r.status == LAHN_JALI for r in out.values()):
        heard_chunk = greedy_span(post, 0, post.n_frames)
        errs = explain(layer, heard_chunk)
        for (u0, u1), etype, stype, e_ph, p_ph in errs:
            c = u0 + layer.char_offset
            w = next((k for k, (x, y) in enumerate(ref.tokens.word_char_spans) if x <= c < max(y, x + 1)), None)
            if w in out and out[w].status == LAHN_JALI:
                out[w].errors.append({"type": etype, "speech": stype, "expected": e_ph, "heard": p_ph})
    return out


def flagged_words(result: dict[int, WordIntegrity]) -> set[int]:
    return {w for w, r in result.items() if r.status == LAHN_JALI}
