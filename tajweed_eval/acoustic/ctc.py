"""CTC on the phoneme head: forward likelihood, forward-backward state occupancy, Viterbi path (ported, vectorised)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NINF = -np.inf


def _ext(ids, blank):
    ext = np.full(2 * len(ids) + 1, blank); ext[1::2] = ids
    sk = np.zeros(len(ext), bool); sk[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    return ext, sk


def _sh(x, k):
    return np.r_[np.full(k, NINF), x[:-k]]


def _lse3(x, y, z):
    m = np.maximum(np.maximum(x, y), z)
    fin = np.isfinite(m)
    out = np.full_like(m, NINF)
    mm = m[fin]
    out[fin] = mm + np.log(np.exp(x[fin] - mm) + np.exp(y[fin] - mm) + np.exp(z[fin] - mm))
    return out


def forward(lp: np.ndarray, ids, blank: int):
    """Alpha over the interleaved states. Shifts go through preallocated buffers and the skip rule is an additive
    0 / -inf mask: no per-frame allocation (np.r_ / np.where made this 3-4x slower)."""
    ext, sk = _ext(ids, blank); e = lp[:, ext]; T, S = e.shape
    a = np.full((T, S), NINF); a[0, :min(2, S)] = e[0, :min(2, S)]
    skip = np.where(sk, 0.0, NINF)
    p1 = np.full(S, NINF); p2 = np.full(S, NINF)
    for t in range(1, T):
        p = a[t - 1]
        p1[1:] = p[:-1]
        if S > 2:
            p2[2:] = p[:-2] + skip[2:]
        a[t] = _lse3(p, p1, p2) + e[t]
    return a, e, sk


def log_likelihood_batch(lp: np.ndarray, seqs: list, blank: int) -> np.ndarray:
    """log P(seq | audio) for many token sequences at once: one loop over frames for the whole batch (sequences
    padded with unreachable states). Exactly log_likelihood for each sequence, ~B times fewer Python steps."""
    if not seqs:
        return np.zeros(0)
    B = len(seqs); exts = [_ext(np.asarray(s, int), blank) for s in seqs]
    S = max(len(x[0]) for x in exts); T = lp.shape[0]
    E = np.full((T, B, S), NINF); skip = np.full((B, S), NINF); last = np.zeros(B, int)
    for b, (ext, sk) in enumerate(exts):
        E[:, b, :len(ext)] = lp[:, ext]; skip[b, :len(ext)] = np.where(sk, 0.0, NINF); last[b] = len(ext) - 1
    a = np.full((B, S), NINF); a[:, :2] = E[0, :, :2]
    for b in range(B):
        if last[b] == 0:
            a[b, 1] = NINF
    p1 = np.full((B, S), NINF); p2 = np.full((B, S), NINF)
    for t in range(1, T):
        p1[:, 1:] = a[:, :-1]
        if S > 2:
            p2[:, 2:] = a[:, :-2] + skip[:, 2:]
        a = _lse3(a, p1, p2) + E[t]
    rows = np.arange(B)
    end1 = a[rows, last]; end2 = np.where(last >= 1, a[rows, np.maximum(last - 1, 0)], NINF)
    out = np.logaddexp(end1, end2)
    empty = [b for b, s in enumerate(seqs) if len(s) == 0]
    for b in empty:
        out[b] = float(lp[:, blank].sum())
    return out


def log_likelihood(lp: np.ndarray, ids, blank: int) -> float:
    """log P(token sequence | audio), summed over all CTC paths. -inf when the sequence cannot fit the frames."""
    if len(ids) == 0:
        return float(lp[:, blank].sum())
    a = forward(lp, ids, blank)[0]
    return float(np.logaddexp(a[-1, -1], a[-1, -2]))


def occupancy(lp: np.ndarray, ids, blank: int):
    """gamma[t, s]: posterior probability of interleaved state s (blank, tok0, blank, tok1, ...) at frame t."""
    a, e, sk = forward(lp, ids, blank); T, S = e.shape
    b = np.full((T, S), NINF); b[-1, -min(2, S):] = e[-1, -min(2, S):]
    skn = np.r_[sk[2:], False, False]
    for t in range(T - 2, -1, -1):
        n = b[t + 1]
        b[t] = np.logaddexp(np.logaddexp(n, np.r_[n[1:], NINF]), np.where(skn, np.r_[n[2:], NINF, NINF], NINF)) + e[t]
    z = np.logaddexp(a[-1, -1], a[-1, -2]) if S > 1 else a[-1, -1]
    return np.exp(a + b - e - z) if np.isfinite(z) else None


def viterbi(lp: np.ndarray, ids, blank: int) -> np.ndarray:
    """Best path as the interleaved state index per frame."""
    ext, sk = _ext(ids, blank); e = lp[:, ext]; T, S = e.shape
    d = np.full((T, S), NINF); bp = np.zeros((T, S), np.int32); d[0, :min(2, S)] = e[0, :min(2, S)]; cols = np.arange(S)
    for t in range(1, T):
        p = d[t - 1]; c = np.stack([p, _sh(p, 1), np.where(sk, _sh(p, 2), NINF)]); k = c.argmax(0)
        d[t] = c[k, cols] + e[t]; bp[t] = k
    s = S - 1 if S == 1 or d[-1, -1] >= d[-1, -2] else S - 2
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= bp[t, s]
    return path


def greedy(lp: np.ndarray, id2tok: dict, blank: int) -> str:
    ids = lp.argmax(-1); keep = np.r_[True, ids[1:] != ids[:-1]] & (ids != blank)
    return "".join(id2tok[int(i)] for i in ids[keep])


@dataclass
class Alignment:
    """Forced alignment of `tokens` (one character per token) to the phoneme head."""
    tokens: str
    ids: list
    path: np.ndarray            # interleaved state per frame
    gamma: np.ndarray | None    # soft occupancy (T, S)
    ll: float
    fps: float

    @classmethod
    def fit(cls, lp: np.ndarray, tokens: str, vocab, fps: float) -> "Alignment":
        ids = vocab.ids(tokens)
        return cls(tokens, ids, viterbi(lp, ids, vocab.blank), occupancy(lp, ids, vocab.blank),
                   log_likelihood(lp, ids, vocab.blank), fps)

    @staticmethod
    def _states(a_tok: int, b_tok: int) -> tuple[int, int]:
        return 2 * a_tok + 1, 2 * b_tok + 3          # token a .. the blank after token b

    def hard_span(self, a_tok: int, b_tok: int) -> tuple[int, int] | None:
        """[first, last+1) frames the best path spends on tokens a..b and the blanks between and after them."""
        s0, s1 = self._states(a_tok, b_tok)
        f = np.where((self.path >= s0) & (self.path < s1))[0]
        return (int(f.min()), int(f.max()) + 1) if len(f) else None

    def onset(self, tok: int) -> int | None:
        f = np.where(self.path == 2 * tok + 1)[0]
        return int(f.min()) if len(f) else None

    def soft_frames(self, a_tok: int, b_tok: int) -> float:
        """Expected number of frames on tokens a..b (and the blanks between and after them)."""
        if self.gamma is None:
            return float("nan")
        s0, s1 = self._states(a_tok, b_tok)
        return float(self.gamma[:, s0:s1].sum())

    def confidence(self, a_tok: int, b_tok: int) -> float:
        """Mean posterior of the best-path state over the frames it assigns to tokens a..b (1 = certain)."""
        sp = self.hard_span(a_tok, b_tok)
        if sp is None or self.gamma is None:
            return 0.0
        t = np.arange(sp[0], sp[1])
        return float(self.gamma[t, self.path[t]].mean())

    @property
    def ll_per_frame(self) -> float:
        return self.ll / max(1, len(self.path))


def viterbi_insertions(lp: np.ndarray, ids, blank: int, word_last: list[int], penalty: float = 2.0):
    """CTC Viterbi with an optional insertion path (M2). After the last token of each word k (token index
    word_last[k]) a garbage state may absorb any run of frames: it emits the best non-blank token minus `penalty`
    per frame, loops on itself, and exits into the blank or first token of the next word. A reader who repeats a
    syllable or adds a word spends frames there instead of stretching the reference tokens over them.
    Returns (path over interleaved states, with garbage state k encoded as -(k + 1); frames spent in each garbage
    state; log score)."""
    ext, sk = _ext(np.asarray(ids, int), blank); e = lp[:, ext]; T, S = e.shape
    G = len(word_last)
    nb = np.delete(np.arange(lp.shape[1]), blank)
    eg = lp[:, nb].max(1) - penalty
    d = np.full((T, S), NINF); dg = np.full((T, G), NINF)
    bp = np.zeros((T, S), np.int32); bpg = np.zeros((T, G), np.int32)      # predecessor: >= 0 state, < 0 garbage
    d[0, :min(2, S)] = e[0, :min(2, S)]
    cols = np.arange(S)
    for t in range(1, T):
        p = d[t - 1]
        c = np.stack([p, _sh(p, 1), np.where(sk, _sh(p, 2), NINF)]); k = c.argmax(0)
        best = c[k, cols]; pred = cols - k
        for g, last_tok in enumerate(word_last):
            for s in (2 * last_tok + 2, 2 * last_tok + 3):              # exits: blank after word, next first token
                if s < S and dg[t - 1, g] > best[s]:
                    best[s] = dg[t - 1, g]; pred[s] = -(g + 1)
        d[t] = best + e[t]; bp[t] = pred
        for g, last_tok in enumerate(word_last):
            cands = [(dg[t - 1, g], -(g + 1))] + [(p[s], s) for s in (2 * last_tok + 1, 2 * last_tok + 2) if s < S]
            v, src = max(cands, key=lambda x: x[0])
            dg[t, g] = v + eg[t]; bpg[t, g] = src
    s = S - 1 if S == 1 or d[-1, -1] >= d[-1, -2] else S - 2
    score = float(d[-1, s])
    path = np.empty(T, int); cur = s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = bp[t, cur] if cur >= 0 else bpg[t, -cur - 1]
    frames = np.array([(path == -(g + 1)).sum() for g in range(G)], int)
    return path, frames, score
