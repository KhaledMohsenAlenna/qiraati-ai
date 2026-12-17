"""Speaker-adaptive signal features: F0 range, voicing, voiced extent, 2 ms burst cues relative to the speaker."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .padding import SR

F0_SEARCH = (60.0, 700.0)


def _frames(x: np.ndarray, win: float, hop: float) -> np.ndarray:
    n, h = int(win * SR), max(1, int(hop * SR))
    if len(x) < n:
        return np.zeros((0, n), np.float32)
    return np.lib.stride_tricks.sliding_window_view(x, n)[::h]


def _autocorr_f0(fr: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: (normalised autocorrelation peak, F0 at that peak) for periods between 1/hi and 1/lo."""
    n = fr.shape[1]; w = fr * np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n, axis=1)) ** 2, axis=1)[:, :n]
    ac = ac / np.maximum(ac[:, :1], 1e-12)
    a, b = max(1, int(SR / hi)), min(n - 1, int(SR / lo))
    seg = ac[:, a:b]; k = seg.argmax(1)
    return seg[np.arange(len(seg)), k], SR / (a + k)


@dataclass
class SpeakerSignal:
    """One speaker's clip. F0 range comes from the speaker's own median F0 (no fixed child / adult split)."""
    wave: np.ndarray
    hop: float = 0.010
    win: float = 0.040
    ac_thr: float = 0.45

    def __post_init__(self):
        fr = _frames(self.wave, self.win, self.hop)
        self.rms = np.sqrt((fr.astype(np.float64) ** 2).mean(1)) if len(fr) else np.zeros(0)
        peak, f0 = _autocorr_f0(fr, *F0_SEARCH) if len(fr) else (np.zeros(0), np.zeros(0))
        loud = self.rms > 0.1 * (np.percentile(self.rms, 95) if len(self.rms) else 0)
        v = (peak > self.ac_thr) & loud
        self.median_f0 = float(np.median(f0[v])) if v.sum() >= 5 else float("nan")
        lo, hi = self.f0_bounds
        self.ac_peak, self.f0 = _autocorr_f0(fr, lo, hi) if len(fr) else (np.zeros(0), np.zeros(0))
        self.voiced = (self.ac_peak > self.ac_thr) & loud
        env = 10 * np.log10((_frames(self.wave, 0.004, 0.002).astype(np.float64) ** 2).mean(1) + 1e-10)
        self.env2ms = env
        self.noise_db = float(np.percentile(env, 10)) if len(env) else -100.0
        vt = np.repeat(self.voiced, int(round(self.hop / 0.002)))[:len(env)]
        self.voiced_db = float(np.median(env[:len(vt)][vt])) if vt.any() else float(np.percentile(env, 90))
        self.centroid_ref = self._centroid_baseline()

    @property
    def f0_bounds(self) -> tuple[float, float]:
        m = self.median_f0
        if not np.isfinite(m):
            return F0_SEARCH
        return max(60.0, 0.5 * m), min(700.0, 2.0 * m)

    def _centroid(self, x: np.ndarray) -> float:
        if len(x) < 32:
            return float("nan")
        s = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / SR)
        return float((s * f).sum() / max(s.sum(), 1e-12))

    def _centroid_baseline(self) -> float:
        """Median spectral centroid of the speaker's unvoiced loud frames (their own fricative / burst region)."""
        fr = _frames(self.wave, self.win, self.hop)
        idx = np.where(~self.voiced & (self.rms > 0.1 * (np.percentile(self.rms, 95) if len(self.rms) else 0)))[0]
        vals = [self._centroid(fr[i]) for i in idx[:200]]
        return float(np.nanmedian(vals)) if vals else float("nan")

    def voiced_extent(self, t0: float, t1: float) -> float:
        """Seconds from the first to the last voiced frame in [t0, t1): trims closures, breath and room tail."""
        if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
            return float("nan")
        i0, i1 = max(0, int(t0 / self.hop)), min(len(self.voiced), int(np.ceil(t1 / self.hop)))
        v = np.where(self.voiced[i0:i1])[0]
        return float((v[-1] - v[0] + 1) * self.hop) if len(v) else float("nan")

    def periodic_ms(self, x: np.ndarray, f: float = 0.020, hop: float = 0.004) -> float:
        fr = _frames(x, f, hop)
        if not len(fr):
            return 0.0
        peak, _ = _autocorr_f0(fr, *self.f0_bounds)
        best = run = 0
        for v in peak > self.ac_thr:
            run = run + 1 if v else 0; best = max(best, run)
        return best * hop * 1000

    def burst_features(self, t0: float, t1: float) -> dict:
        """Qalqala cues in [t0, t1) at a 2 ms hop. Levels are relative to the speaker's own noise floor and voiced
        level; the burst's spectral centroid is relative to the speaker's own unvoiced frames."""
        hs = int(0.002 * SR); a, b = max(0, int(t0 / 0.002)), min(len(self.env2ms), int(t1 / 0.002))
        out = dict(burst_jump_db=np.nan, burst_peak_rel_noise_db=np.nan, burst_peak_rel_voiced_db=np.nan,
                   closure_ms=np.nan, release_ms=np.nan, release_periodic_ms=np.nan, burst_centroid_rel=np.nan,
                   tail_ms=np.nan)
        e = self.env2ms[a:b]
        if len(e) < 10:
            return out
        jump = e[2:] - e[:-2]; i = int(np.argmax(jump)) + 2
        floor = float(np.percentile(e[:i], 20)) if i > 4 else float(e.min())
        cl = 0
        for v in (e[:i] < floor + 6)[::-1]:
            if not v and cl:
                break
            cl += int(v)
        rel = e[i:] > floor + 10; r = int(np.argmin(rel)) if not rel.all() else len(rel)
        s = (a + i) * hs
        out.update(burst_jump_db=float(jump[i - 2]), closure_ms=cl * 2.0, release_ms=r * 2.0,
                   burst_peak_rel_noise_db=float(e[i:i + 5].max() - self.noise_db),
                   burst_peak_rel_voiced_db=float(e[i:i + 5].max() - self.voiced_db),
                   release_periodic_ms=self.periodic_ms(self.wave[s:s + max(r, 1) * hs]),
                   burst_centroid_rel=self._centroid(self.wave[s:s + int(0.005 * SR)]) / self.centroid_ref
                   if np.isfinite(self.centroid_ref) and self.centroid_ref > 0 else np.nan,
                   tail_ms=(len(self.wave) - s) / SR * 1000)
        return out
