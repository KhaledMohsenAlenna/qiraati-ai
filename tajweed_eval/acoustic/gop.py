"""Goodness of Pronunciation (GoP) on the CTC phoneme head, from the forced alignment the rest of Stage 2 uses.

For token k of the expected sequence, with frames F_k where the Viterbi path sits on k itself (not the blanks):

    GoP_k = mean_{t in F_k} [ log p(expected_k | t) - max_{v != blank} log p(v | t) ]      (<= 0; 0 = the best token)

This is the posterior-ratio GoP of Witt & Young (2000) adapted to CTC (the blank is excluded from the competitor set:
CTC puts most frames on the blank, so including it would score every spike as poor). A word's GoP is the mean over
its tokens; `gop_score` maps it to 0-100 as 100 * exp(GoP), the geometric-mean ratio of the expected token's
posterior to the best competitor's.

These numbers are descriptive and uncalibrated: they rank words by how clearly the expected sounds were heard. They
never turn a slot red; the calibrated judge does that."""
from __future__ import annotations

import numpy as np


def token_gop(lp: np.ndarray, path: np.ndarray, ids, blank: int) -> np.ndarray:
    """GoP per expected token (NaN for a token the best path skips)."""
    lp = np.asarray(lp)
    comp = lp.copy()
    comp[:, blank] = -np.inf
    best = comp.max(1)
    out = np.full(len(ids), np.nan)
    path = np.asarray(path)
    for k, tid in enumerate(ids):
        f = np.where(path == 2 * k + 1)[0]
        if len(f):
            out[k] = float(np.mean(lp[f, tid] - best[f]))
    return out


def gop_score(gop: float) -> float:
    """0-100 from a (mean) GoP in nats."""
    if gop is None or not np.isfinite(gop):
        return float("nan")
    return float(100.0 * np.exp(min(0.0, gop)))


def span_times(al, a_tok: int, b_tok: int, frame0: int, fps: float, offset_s: float) -> tuple[float, float] | None:
    """(start, end) in seconds of the ORIGINAL audio for tokens a..b of a chunk alignment whose first frame is
    `frame0` of the full clip; None when the best path never visits them."""
    sp = al.hard_span(a_tok, b_tok)
    if sp is None:
        return None
    t0 = (frame0 + sp[0]) / fps - offset_s
    t1 = (frame0 + sp[1]) / fps - offset_s
    return max(0.0, t0), max(0.0, t1)


def word_report(ref, layer, al, lp: np.ndarray, vocab, frame0: int, fps: float, offset_s: float,
                span_fn) -> list[dict]:
    """Per word of a chunk: index, text, start / end (s, original audio), mean GoP and its 0-100 score."""
    gops = token_gop(lp, al.path, al.ids, vocab.blank)
    out = []
    for w in range(layer.first_word, layer.last_word + 1):
        sp = span_fn(ref, layer, ref.word_spans[w])
        if not sp or sp[1] <= sp[0]:
            continue
        g = gops[sp[0]:sp[1]]
        g = g[np.isfinite(g)]
        mean = float(g.mean()) if len(g) else float("nan")
        t = span_times(al, sp[0], sp[1] - 1, frame0, fps, offset_s)
        out.append({"word": int(w), "word_text": ref.words[w],
                    "t_start": None if t is None else round(t[0], 3), "t_end": None if t is None else round(t[1], 3),
                    "gop": None if not np.isfinite(mean) else round(mean, 4),
                    "gop_score": None if not np.isfinite(mean) else round(gop_score(mean), 1)})
    return out


__all__ = ["gop_score", "span_times", "token_gop", "word_report"]
