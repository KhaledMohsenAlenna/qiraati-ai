"""M3 acoustic measurements: nasal murmur of ikhfa, vowel F2 (tafkheem / tarqeeq / imalah), pre-burst closure
(qalqala akbar). Each is measured relative to the same speaker and tempo-normalised where it is a duration."""
from __future__ import annotations

import math

import numpy as np

from .padding import SR

LOWBAND_HZ = 400.0


# ------------------------------------------------------------------------------------------- low-band energy
def lowband_ratio(wave: np.ndarray, hop: float = 0.010, win: float = 0.025, cut_hz: float = LOWBAND_HZ) -> np.ndarray:
    """Per 10 ms frame: energy below cut_hz / total energy. A nasal murmur (closed oral tract, open velum) keeps its
    energy low; a vowel spreads it into F1/F2; a fricative or burst sits high."""
    n, h = int(win * SR), int(hop * SR)
    if len(wave) < n:
        return np.zeros(0)
    idx = np.arange(0, len(wave) - n + 1, h)
    fr = np.stack([wave[i:i + n] for i in idx]).astype(np.float64) * np.hanning(n)
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    low = S[:, (f >= 60) & (f < cut_hz)].sum(1)
    return low / np.maximum(S[:, f >= 60].sum(1), 1e-12)


def nasal_murmur(post, al, sig, tempo, run: tuple[int, int], lowband: np.ndarray | None = None) -> dict:
    """Tempo-normalised duration of the nasal murmur of a hidden noon/meem (ikhfa, iqlab, ikhfa shafawi).

    1. head run: from the run's aligned frames, extend while the model's ghonna head says maghnoon (P > 0.5);
    2. low-band boundaries: refine each edge (+-3 model frames) to where the low-band energy ratio crosses halfway
       between the murmur's median and the neighbouring sound's median;
    3. ratio = murmur seconds / the clip's harakah unit (ikhfa is ~2 harakat of ghunna)."""
    out = {"murmur_s": np.nan, "murmur_ratio": np.nan, "murmur_dist": np.nan, "murmur_lowband": np.nan,
           "murmur_head_mean": np.nan, "murmur_lowband_contrast": np.nan}
    hs = al.hard_span(run[0], run[1] - 1)
    lp = post.heads.get("ghonna"); ids = post.vocab.sifa.get("ghonna")
    if hs is None:
        return out
    a, b = hs
    if lp is not None and ids is not None:
        p = np.exp(lp[:, ids[0]]) / np.maximum(np.exp(lp[:, ids[0]]) + np.exp(lp[:, ids[1]]), 1e-12)
        lim0, lim1 = max(0, a - (b - a) - 5), min(len(p), b + (b - a) + 5)
        while a > lim0 and p[a - 1] > 0.5:
            a -= 1
        while b < lim1 and p[b] > 0.5:
            b += 1
        out["murmur_head_mean"] = float(p[a:b].mean()) if b > a else np.nan
    t0, t1 = a / al.fps, b / al.fps
    lb = lowband if lowband is not None else lowband_ratio(sig.wave)
    if len(lb):
        i0, i1 = int(t0 / 0.010), max(int(t0 / 0.010) + 1, int(math.ceil(t1 / 0.010)))
        i0, i1 = max(0, i0), min(len(lb), i1)
        if i1 - i0 >= 2:
            inner = float(np.median(lb[i0:i1]))
            m = max(1, int(round(3 / al.fps / 0.010)))
            outer = np.r_[lb[max(0, i0 - 2 * m):i0], lb[i1:i1 + 2 * m]]
            if len(outer):
                mid = (inner + float(np.median(outer))) / 2
                s, e = i0, i1
                while s > max(0, i0 - m) and lb[s - 1] >= mid:
                    s -= 1
                while s < min(i1 - 1, i0 + m) and lb[s] < mid:
                    s += 1
                while e < min(len(lb), i1 + m) and lb[e] >= mid:
                    e += 1
                while e > max(s + 1, i1 - m) and lb[e - 1] < mid:
                    e -= 1
                t0, t1 = s * 0.010, e * 0.010
                out["murmur_lowband_contrast"] = inner - float(np.median(outer))
            out["murmur_lowband"] = inner
    dur = max(0.0, t1 - t0)
    out["murmur_s"] = dur
    if tempo is not None and np.isfinite(tempo.unit_s) and tempo.unit_s > 0:
        out["murmur_ratio"] = dur / tempo.unit_s
        out["murmur_dist"] = abs(out["murmur_ratio"] - 2.0)
    return out


# ----------------------------------------------------------------------------------------------------- F2
def _lpc(x: np.ndarray, order: int) -> np.ndarray | None:
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    if r[0] <= 0:
        return None
    a = np.zeros(order + 1); a[0] = 1.0; e = r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]
        a[i] = k; e *= (1 - k * k)
        if e <= 0:
            return None
    return a


def formants(x: np.ndarray, sr: int = SR, n: int = 2) -> list[float]:
    """First n formants of one frame by LPC root solving (resampled to 10 kHz, order 12)."""
    from scipy.signal import resample_poly
    if len(x) < int(0.015 * sr):
        return [np.nan] * n
    y = resample_poly(np.asarray(x, np.float64), 5, 8) if sr == 16000 else np.asarray(x, np.float64)
    fs = 10000 if sr == 16000 else sr
    y = np.append(y[0], y[1:] - 0.97 * y[:-1]) * np.hamming(len(y))
    a = _lpc(y, 12)
    if a is None:
        return [np.nan] * n
    roots = [z for z in np.roots(a) if np.imag(z) > 0.01]
    f = sorted((np.angle(z) * fs / (2 * np.pi), -fs / np.pi * np.log(abs(z))) for z in roots)
    f = [fr for fr, bw in f if fr > 150 and bw < 500]
    return (f + [np.nan] * n)[:n]


def vowel_f2(wave: np.ndarray, t0: float, t1: float) -> float:
    """Median F2 over 25 ms frames (10 ms hop) in the vowel's central part."""
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 - t0 < 0.02:
        return np.nan
    c0, c1 = t0 + 0.2 * (t1 - t0), t1 - 0.2 * (t1 - t0)
    if c1 - c0 < 0.025:
        c0, c1 = t0, t1
    n, h = int(0.025 * SR), int(0.010 * SR)
    a, b = int(c0 * SR), int(c1 * SR)
    vals = [formants(wave[i:i + n])[1] for i in range(a, max(a + 1, b - n + 1), h)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.median(vals)) if vals else np.nan


def closure_ratio(closure_ms: float, tempo) -> float:
    """Pre-burst closure in harakat: a doubled qalqala letter at a stop (akbar) holds its closure ~1 harakah."""
    if tempo is None or not np.isfinite(closure_ms) or not np.isfinite(tempo.unit_s) or tempo.unit_s <= 0:
        return np.nan
    return closure_ms / 1000.0 / tempo.unit_s
