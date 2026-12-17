"""Pre-flight audio gate: cheap checks before the GPU. Blocking problems return a re-record request; softer ones
are warnings shown with the result. Thresholds are conservative defaults to tune on real traffic."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 16000
MIN_S, MAX_S = 1.0, 60.0
CLIP_LEVEL, CLIP_MAX_FRAC = 0.999, 0.01     # > 1% of samples at full scale: distorted
MIN_SNR_DB = 15.0                           # speech level (95th pct) over noise floor (10th pct) of 25 ms frames
MIN_SPEECH_FRAC = 0.10
TAIL_WARN_S, HEAD_WARN_S = 0.15, 0.05       # trailing / leading silence below these: the last sound may be cut

MESSAGES = {
    "too_short": ("التسجيل قصير جدًّا، أعد التسجيل من فضلك.", "Recording is too short."),
    "too_long": ("التسجيل أطول من المسموح، سجِّل آيةً واحدة.", "Recording is too long; record one ayah."),
    "clipping": ("الصوت مرتفع جدًّا فتشوَّه، ابتعد قليلًا عن الميكروفون.", "Audio is clipping; move back from the mic."),
    "noisy": ("الضوضاء عالية، سجِّل في مكانٍ أهدأ.", "Too much background noise."),
    "no_speech": ("لم نسمع تلاوة واضحة، أعد التسجيل.", "No clear recitation detected."),
    "tail_short": ("انتظر نصف ثانية بعد آخر حرف قبل إيقاف التسجيل.", "Keep recording ~0.5 s after the last letter."),
    "head_short": ("ابدأ التلاوة بعد لحظة من بدء التسجيل.", "Start reciting a moment after recording starts."),
    "snr_unknown": ("اترك لحظة صمت قبل التلاوة وبعدها.", "Leave a moment of silence before and after reciting."),
}
BLOCKING = {"too_short", "too_long", "clipping", "noisy", "no_speech"}


@dataclass
class Preflight:
    ok: bool
    problems: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def messages(self, lang: str = "ar") -> list[str]:
        i = 0 if lang == "ar" else 1
        return [MESSAGES[c][i] for c in self.problems + self.warnings]


def preflight(wave: np.ndarray, sr: int = SR) -> Preflight:
    w = np.asarray(wave, np.float32).ravel()
    dur = len(w) / sr
    m = {"duration_s": round(dur, 3)}
    problems, warnings = [], []
    if dur < MIN_S:
        return Preflight(False, ["too_short"], [], m)
    if dur > MAX_S:
        problems.append("too_long")
    clip = float(np.mean(np.abs(w) >= CLIP_LEVEL))             # samples at digital full scale
    m["clipped_frac"] = round(clip, 5)
    if clip > CLIP_MAX_FRAC:
        problems.append("clipping")
    hop, win = int(0.010 * sr), int(0.025 * sr)
    n = 1 + max(0, (len(w) - win) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(w, win)[::hop][:n]
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    # noise floor by minimum statistics: the quietest 100 ms window (a percentile lands inside speech when the
    # clip is trimmed tightly, and would reject clean audio as noisy)
    k = min(10, len(db))
    noise = float(np.convolve(db, np.ones(k) / k, mode="valid").min())
    speech = float(np.percentile(db, 95))
    m["snr_db"] = round(speech - noise, 1)
    active = db > noise + 0.5 * (speech - noise)
    m["speech_frac"] = round(float(active.mean()), 3)
    if active.mean() < MIN_SPEECH_FRAC:
        problems.append("no_speech")
    silence_s = 0.0
    if active.any():
        idx = np.where(active)[0]
        m["head_silence_s"] = round(float(idx[0] * hop / sr), 3)
        m["tail_silence_s"] = round(float(max(0.0, dur - (idx[-1] * hop + win) / sr)), 3)
        silence_s = m["head_silence_s"] + m["tail_silence_s"]
        if m["tail_silence_s"] < TAIL_WARN_S:
            warnings.append("tail_short")
        if m["head_silence_s"] < HEAD_WARN_S:
            warnings.append("head_short")
    quiet = db < speech - 25.0                     # real silence sits far below speech
    if quiet.sum() * hop / sr >= 0.10:
        pass                                       # a clean noise floor exists and SNR above is measured on it
    else:
        # no clear silence: the quietest window is either noise (spectrally flat) or quiet voice (harmonic)
        j = int(np.argmin(np.convolve(db, np.ones(k) / k, mode="valid")))
        seg = frames[j:j + k].astype(np.float64)
        spec = np.abs(np.fft.rfft(seg * np.hanning(win), axis=1)) ** 2 + 1e-12
        flat = float(np.mean(np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)))
        m["quiet_flatness"] = round(flat, 3)
        if flat < 0.3:
            warnings.append("snr_unknown")         # voice everywhere: cannot measure, do not block
            m["snr_db"] = None
    if m["snr_db"] is not None and m["snr_db"] < MIN_SNR_DB:
        problems.append("noisy")
    return Preflight(not problems, problems, warnings, m)
