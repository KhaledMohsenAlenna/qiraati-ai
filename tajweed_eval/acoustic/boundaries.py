"""Estimate each shared Boundary once. Plosives: the closure's start (end of the preceding vowel). Sonorants: the
steepest energy drop near the aligned onset. Vowel / fricative onsets: the alignment, with its confidence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..rules.types import SlotGroup
from ..text.reference import Reference
from .ctc import Alignment
from .signal import SpeakerSignal

SEARCH_S = 0.10


@dataclass(frozen=True)
class BoundaryEstimate:
    id: str
    t_s: float           # in the padded-audio timeline
    confidence: float    # 0..1
    method: str
    t_align_s: float


def _token_at_unit(ref: Reference, unit: int) -> int | None:
    sp = ref.phoneme_span((unit, unit + 1))
    return None if sp is None else sp[0]


def estimate_boundaries(ref: Reference, groups: tuple[SlotGroup, ...], al: Alignment, sig: SpeakerSignal,
                        token_offset: int = 0) -> dict[str, BoundaryEstimate]:
    """`token_offset`: index of the layer's first phoneme inside `al.tokens` (0 when aligning one chunk)."""
    out: dict[str, BoundaryEstimate] = {}
    for g in groups:
        for b in g.boundaries:
            if b.id in out:
                continue
            p = _token_at_unit(ref, b.unit)
            on = None if p is None else al.onset(p + token_offset)
            if on is None:
                out[b.id] = BoundaryEstimate(b.id, float("nan"), 0.0, "unaligned", float("nan")); continue
            t = on / al.fps; ac = al.confidence(p + token_offset, p + token_offset)
            e, hop = sig.env2ms, 0.002
            i0, i1 = max(0, int((t - SEARCH_S) / hop)), min(len(e), int((t + SEARCH_S) / hop))
            w = e[i0:i1]
            if b.kind == "plosive_closure" and len(w) > 5:
                # Anchor on the burst (steepest 4 ms rise), then walk back over the quiet frames just before it:
                # that run is the closure. Never "the longest quiet run": at a stop, the silence after the
                # final qalqala is longer than the closure.
                rise = int(np.argmax(w[2:] - w[:-2]))                      # last quiet frame before the burst
                k = rise
                while k >= 0 and w[k] < sig.voiced_db - 15:
                    k -= 1
                if rise - k >= 3:                                          # at least 6 ms of closure
                    depth = float(sig.voiced_db - w[k + 1:rise + 1].min())
                    out[b.id] = BoundaryEstimate(b.id, (i0 + k + 1) * hop,
                                                 float(np.clip(depth / 30, 0, 1) * (0.5 + 0.5 * ac)), "closure_onset", t)
                    continue
            if b.kind == "sonorant" and len(w) > 9:
                sm = np.convolve(w, np.ones(5) / 5, mode="same"); d = np.diff(sm)
                k = int(np.argmin(d[2:-2])) + 2; drop = float(-d[k] * 5)
                out[b.id] = BoundaryEstimate(b.id, (i0 + k) * hop, float(np.clip(drop / 10, 0, 1) * (0.5 + 0.5 * ac)),
                                             "energy_drop", t)
                continue
            out[b.id] = BoundaryEstimate(b.id, t, float(ac), "alignment", t)
    return out
