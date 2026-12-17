"""Synthetic splices for the reading-integrity gate (M2): clean readings and readings with one stutter (a repeated
syllable), skip (a dropped syllable or word), letter substitution or haraka substitution, as CTC posteriors with
frame noise and competing-token spikes. Measures detection on the spliced word and false flags on clean words.
These numbers check the gate's logic; the false-flag rate that matters is the one on real adult qdat words."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..acoustic.ctc import Alignment
from ..acoustic.synth import make_vocab, synthesize
from ..acoustic.vocab import HARAKAT, MADD_TOKENS
from ..features.integrity import LAHN_JALI, word_integrity

# 5:109 words 7-14 as quran-transcript phonetizes them (Hafs, monfasel 4), plus a few more for variety
WORDS = ("قَاالُۥۥ", "لَاا", "عِلڇمَ", "لَنَاااا", "ءِننَكَ", "ءَںںںتَ", "عَللَاامُ", "لغُيُۥۥب",
         "يَومَ", "يَجڇمَعُ", "فَيَقُۥۥلُ", "مَاذَاا", "ءُجِبڇتُم", "حَرَاامَن", "صِرَااطَ", "ظَلَمُۥۥ")
CONFUSABLE = {"ق": "ك", "ح": "ه", "ط": "ت", "ص": "س", "ذ": "ز", "ع": "ء", "ض": "د", "ظ": "ز", "ث": "س",
              "ك": "ق", "ت": "ط", "س": "ص", "ه": "ح", "ء": "ع", "د": "ض", "ز": "ذ", "ل": "ن", "ن": "ل", "م": "ن",
              "ب": "م", "ي": "ء", "ج": "ي", "ف": "ث", "ر": "ل", "غ": "خ", "خ": "غ"}
VOWEL_SWAP = {"َ": "ِ", "ِ": "ُ", "ُ": "َ"}
KINDS = ("clean", "substitution", "haraka", "skip", "stutter")


@dataclass
class _Layer:            # the minimum word_integrity needs when spans are given
    phonemes: str
    first_word: int
    last_word: int
    text: str = ""
    char_offset: int = 0


def _frames(tokens: str, rng) -> list[int]:
    out = []
    for i, t in enumerate(tokens):
        n = int(rng.integers(4, 7)) if t in MADD_TOKENS else int(rng.integers(2, 4)) if t in HARAKAT else int(rng.integers(2, 4))
        if i and tokens[i - 1] == t:
            n = max(n, 2)
        out.append(n)
    return out


def _consonants(w: str) -> list[int]:
    return [i for i, c in enumerate(w) if c not in HARAKAT and c not in MADD_TOKENS and c in CONFUSABLE]


def splice(words: list[str], kind: str, rng) -> tuple[list[str], int]:
    """(what is said per word, index of the altered word or -1)."""
    said = list(words)
    if kind == "clean":
        return said, -1
    k = int(rng.integers(1, len(words) - 1))
    w = words[k]
    if kind == "substitution":
        c = _consonants(w)
        i = c[int(rng.integers(len(c)))]
        said[k] = w[:i] + CONFUSABLE[w[i]] + w[i + 1:]
    elif kind == "haraka":
        v = [i for i, ch in enumerate(w) if ch in VOWEL_SWAP]
        if not v:
            return splice(words, "substitution", rng)
        i = v[int(rng.integers(len(v)))]
        said[k] = w[:i] + VOWEL_SWAP[w[i]] + w[i + 1:]
    elif kind == "skip":
        if rng.random() < 0.5:
            said[k] = ""                                      # the whole word
        else:
            c = _consonants(w)
            i = c[len(c) // 2] if c else 0
            said[k] = w[:i] + w[i + 2:]                       # a consonant and its vowel
    elif kind == "stutter":
        said[k] = w[:2] + w                                   # first syllable repeated
    return said, k


def run(n_per_kind: int = 60, n_words: int = 6, seed: int = 0, noise: float = 0.3, distract: float = 0.15) -> pd.DataFrame:
    """One row per (clip, word): kind, altered, flagged, dll."""
    rng = np.random.default_rng(seed)
    vocab = make_vocab("".join(WORDS) + "".join(CONFUSABLE.values()))
    rows = []
    for kind in KINDS:
        for c in range(n_per_kind * (2 if kind == "clean" else 1)):
            idx = rng.choice(len(WORDS), n_words, replace=False)
            ref_words = [WORDS[i] for i in idx]
            said, k = splice(ref_words, kind, rng)
            toks = "".join(said)
            post = synthesize(toks, _frames(toks, rng), vocab=vocab, seed=int(rng.integers(1 << 30)))
            T, V = post.phonemes.shape
            lp = post.phonemes.astype(float) + rng.normal(0, noise, (T, V))
            spikes = rng.random(T) < distract                 # competing tokens: the model's confusions
            lp[spikes, rng.integers(1, V, spikes.sum())] += 5.0
            lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
            post.heads["phonemes"] = lp.astype(np.float32)
            phon = "".join(ref_words)
            spans, pos = {}, 0
            for w, x in enumerate(ref_words):
                spans[w] = (pos, pos + len(x)); pos += len(x)
            layer = _Layer(phon, 0, len(ref_words) - 1)
            al = Alignment.fit(post.phonemes, phon, vocab, post.fps)
            res = word_integrity(None, layer, post, al, word_spans=spans, use_upstream=False)
            for w in range(len(ref_words)):
                r = res.get(w)
                rows.append({"clip": f"{kind}_{c}", "kind": kind, "word": w, "altered": w == k,
                             "flagged": bool(r and r.status == LAHN_JALI), "dll": r.dll if r else np.nan,
                             "edge": w in (0, len(ref_words) - 1)})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> dict:
    """detection on altered words (stutter: the repeated word or its predecessor), false flags on clean clips."""
    alt = df[df.altered]
    det = {k: float(g.flagged.mean()) for k, g in alt.groupby("kind")}
    clean = df[df.kind == "clean"]
    clip_det = []
    for clip, g in df[df.kind != "clean"].groupby("clip"):
        k = int(g[g.altered].word.iloc[0])
        clip_det.append(bool(g[g.word.isin([k - 1, k, k + 1])].flagged.any()))
    return {"detection": float(alt.flagged.mean()), "detection_by_kind": det,
            "detection_word_or_neighbour": float(np.mean(clip_det)),
            "false_flag_clean_words": float(clean.flagged.mean()), "n_clean_words": int(len(clean)),
            "n_altered": int(len(alt))}
