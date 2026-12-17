"""Synthetic audio + posteriors for tests: each token gets frames, a CTC spike, and a waveform of its sound class."""
from __future__ import annotations

import numpy as np

from .model import Posteriors
from .padding import SR
from .vocab import HARAKAT, MADD_TOKENS, PLOSIVE_TOKENS, QALQALA, Vocab

FPS = 25.0
VOICED_CONS = set("لمنرويں۾عغ")


def make_vocab(extra: str = "") -> Vocab:
    toks = sorted(set("ءابتثجحخدذرزسشصضطظعغفقكلمنهوي") | MADD_TOKENS | HARAKAT | {QALQALA, "ں", "۾"} | set(extra))
    return Vocab({"[PAD]": 0, **{t: i + 1 for i, t in enumerate(toks)}}, 0, {"ghonna": (1, 2), "qalqla": (1, 2)})


def _tone(n, f0, amp):
    t = np.arange(n) / SR
    return amp * (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(4 * np.pi * f0 * t) + 0.25 * np.sin(6 * np.pi * f0 * t))


def synthesize(tokens: str, frames: list[int], f0: float = 150.0, vocab: Vocab | None = None, lead: int = 10,
               trail: int = 10, seed: int = 0, ghunna_tokens: str = "نمں۾", fade_end_s: float = 0.0) -> Posteriors:
    """`frames[k]`: frames for token k (identical neighbours need >= 2 frames each so a blank fits between)."""
    vocab = vocab or make_vocab(tokens)
    rng = np.random.default_rng(seed); spf = int(SR / FPS)
    T = lead + sum(frames) + trail; V = len(vocab.tok2id)
    ph = rng.normal(0, 0.3, (T, V)); ph[:, vocab.blank] += 5
    gh = rng.normal(0, 0.2, (T, 3)); gh[:, 0] += 4; ql = rng.normal(0, 0.2, (T, 3)); ql[:, 0] += 4
    w = rng.normal(0, 0.002, T * spf).astype(np.float32)
    f = lead
    for tok, n in zip(tokens, frames):
        spike = f + n // 2
        ph[spike, vocab.tok2id[tok]] += 9
        gh[spike, 1 if tok in ghunna_tokens else 2] += 6
        if tok == QALQALA:
            ql[spike, 1] += 6
        a, b = f * spf, (f + n) * spf
        if tok in MADD_TOKENS or tok in HARAKAT:
            w[a:b] += _tone(b - a, f0, 0.25)
        elif tok in PLOSIVE_TOKENS:
            c = max(0, b - a - 240)                                    # closure, then a 5 ms burst + 10 ms release
            w[a + c:a + c + 80] += rng.normal(0, 0.4, 80)
            w[a + c + 80:b] += rng.normal(0, 0.1, b - a - c - 80) * np.linspace(1, 0, b - a - c - 80)
        elif tok == QALQALA:
            k = min(b - a, int(0.03 * SR)); w[a:a + k] += rng.normal(0, 0.15, k) * np.linspace(1, 0, k)
        elif tok in VOICED_CONS:
            w[a:b] += _tone(b - a, f0, 0.12)
        else:
            w[a:b] += rng.normal(0, 0.06, b - a)
        f += n
    lsm = lambda x: (x - np.logaddexp.reduce(x, axis=1, keepdims=True)).astype(np.float32)
    if fade_end_s > 0:                         # a natural offset: the last sound decays before the audio ends
        e = (T - trail) * spf; n = int(fade_end_s * SR)
        w[max(0, e - n):e] *= np.linspace(1, 0, min(n, e))
    return Posteriors({"phonemes": lsm(ph), "ghonna": lsm(gh), "qalqla": lsm(ql)}, vocab, FPS, lead / FPS,
                      (T - lead - trail) / FPS, w)
