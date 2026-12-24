"""Which part of the ayah was recited, and where the reader stopped: CTC scoring of candidate chunks plus pauses
detected in the audio. Replaces any reliance on the greedy transcript's length."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ctc import log_likelihood, log_likelihood_batch  # noqa: F401
from .signal import SpeakerSignal


@dataclass(frozen=True)
class PassageScore:
    key: tuple                 # (first_word, last_word)
    ll: float
    ll_per_frame: float


def select_passage(lp: np.ndarray, vocab, candidates: dict) -> list[PassageScore]:
    """`candidates`: (first_word, last_word) -> phoneme string of that chunk (its own ibtida and waqf applied).
    All candidates explain the same audio, so total CTC log-likelihoods are comparable. Best first."""
    T = lp.shape[0]
    keys, seqs = [], []
    for key, toks in candidates.items():
        try:
            seqs.append(vocab.ids(toks)); keys.append(key)
        except KeyError:
            continue
    lls = log_likelihood_batch(lp, seqs, vocab.blank)          # all candidates in one pass
    return sorted((PassageScore(k, float(ll), float(ll) / T) for k, ll in zip(keys, lls)), key=lambda s: -s.ll)


def detect_pauses(sig: SpeakerSignal, min_pause_s: float = 0.25, rel: float = 0.05) -> list[tuple[float, float]]:
    """Silent, unvoiced stretches of at least `min_pause_s` strictly between the first and last speech frames."""
    if not len(sig.rms):
        return []
    quiet = (sig.rms < rel * np.percentile(sig.rms, 95)) & ~sig.voiced
    speech = np.where(~quiet)[0]
    if len(speech) < 2:
        return []
    a, b = speech[0], speech[-1]
    out, start = [], None
    for k in range(a, b + 1):
        if quiet[k] and start is None:
            start = k
        elif not quiet[k] and start is not None:
            if (k - start) * sig.hop >= min_pause_s:
                out.append((start * sig.hop, k * sig.hop))
            start = None
    return out


def assign_pauses(pauses: list[tuple[float, float]], word_ends: dict[int, float], tol_s: float = 0.30) -> tuple[int, ...]:
    """Map each pause to the word whose aligned end is closest to the pause's start (within tol). The result is
    `pause_after` for build_reference, which rebuilds the chunks with stop and start rules applied."""
    out = set()
    for t0, t1 in pauses:
        if not word_ends:
            break
        w, te = min(word_ends.items(), key=lambda kv: abs(kv[1] - t0))
        if abs(te - t0) <= tol_s:
            out.add(w)
            continue
        # aligned against the joined (wasl) reading, a word's wasl-only tail (silah, tanween) is stretched across the
        # silence of a stop, so its end lands inside the pause, not at its start: that is still a stop after it
        inside = [(te, w) for w, te in word_ends.items() if t0 < te <= t1 + tol_s]
        if inside:
            out.add(min(inside)[1])
    return tuple(sorted(out))
