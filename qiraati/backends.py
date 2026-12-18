"""Acoustic backends for readings other than Hafs: audio -> per-frame posteriors (tajweed_eval.acoustic.Posteriors).

Hafs keeps its own, frozen path (tajweed_eval.acoustic.ModelRunner with quran-muaalem/muaalem-model-v3_2, its cache
keys and judge.json); nothing here is used by it, and no backend can be registered for Hafs. A reading picks its
backend explicitly; there is no default, so a Warsh run always says which model produced its numbers.

  MuaalemBackend    the same frozen quran-muaalem model, as an adapter: its own cache namespace and keys
                    (riwayah, backend_id, rules_version), so a Warsh run never reuses posteriors computed for Hafs.
                    The model's sifa heads take a reference sifat sequence that quran_transcript builds for Hafs only,
                    so the caller must supply `model_ref_fn` (which reference to give is decided by the Colab
                    alignment benchmark, step 3); the phoneme head ignores it.
  SyntheticBackend  posteriors synthesised from the expected phonemes (tajweed_eval.acoustic.synth): plumbing tests,
                    and fast-reader / child guardrail tests. Its numbers are never evidence.
  (a Warsh-trained model plugs in here later, under its own backend_id)

`alignment_guard` checks, before any scoring, that the audio has enough frames for CTC to fit the expected sequence
(each token one frame, plus a blank between identical neighbours: a madd of 6 needs 11). A fast reader or a short
child recording that fails it is reported as `too_fast_for_alignment`, never scored as a wrong reading.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class AcousticBackend(Protocol):
    backend_id: str
    riwayah: str

    def posteriors(self, wave: np.ndarray, ref, layer, seed: int = 0):
        """Posteriors for one recording of `ref` (a reading's Reference) whose expected phonemes are `layer`."""
        ...


def min_frames(phonemes: str) -> int:
    """Frames CTC needs for a sequence: one per token plus a blank between identical neighbours."""
    return len(phonemes) + sum(1 for a, b in zip(phonemes, phonemes[1:]) if a == b)


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    need: int
    have: int

    @property
    def frames_per_token(self) -> float:
        return self.have / max(1, self.need)


def alignment_guard(post, phonemes: str) -> GuardResult:
    need, have = min_frames(phonemes), int(post.n_frames)
    return GuardResult(have >= need, need, have)


class MuaalemBackend:
    """quran-muaalem (frozen) for a non-Hafs reading, in its own cache namespace."""
    model_version = "quran-muaalem/muaalem-model-v3_2"

    def __init__(self, riwayah: str, model_ref_fn: Callable, cache_root: str | Path = "stage2_cache",
                 device: str | None = None):
        if str(riwayah).lower() == "hafs":
            raise ValueError("Hafs uses its frozen path (tajweed_eval.acoustic.ModelRunner), not a backend")
        from tajweed_eval.pins import PINS
        self.riwayah = riwayah
        self.backend_id = f"{self.model_version}@{PINS['quran-muaalem']}"
        self.model_ref_fn = model_ref_fn
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.backend_id)
        self.cache_dir = Path(cache_root) / riwayah / slug        # never the Hafs cache directory
        self._runner = None
        self._device = device

    def _get_runner(self):
        if self._runner is None:
            from tajweed_eval.acoustic.model import ModelRunner
            self._runner = ModelRunner(self.cache_dir, device=self._device)
        return self._runner

    @property
    def vocab(self):
        return self._get_runner().vocab

    def posteriors(self, wave, ref, layer, seed: int = 0):
        return self._get_runner().run(np.asarray(wave, np.float32), self.model_ref_fn(ref, layer), seed=seed)


class SyntheticBackend:
    """Synthetic posteriors from the expected phonemes. `frames_per_token` < 1.5 simulates a reader too fast for
    the alignment; `f0` a child's pitch. For plumbing and guardrail tests only."""

    def __init__(self, riwayah: str = "warsh", frames_per_token: float = 4.0, madd_frames: int = 4,
                 f0: float = 150.0):
        self.riwayah = riwayah
        self.backend_id = f"synthetic@fpt{frames_per_token}"
        self.frames_per_token, self.madd_frames, self.f0 = frames_per_token, madd_frames, f0

    def posteriors(self, wave, ref, layer, seed: int = 0):
        from tajweed_eval.acoustic.synth import make_vocab, synthesize
        from tajweed_eval.acoustic.vocab import MADD_TOKENS
        ph = layer.phonemes
        base = max(1, int(round(self.frames_per_token)))
        frames = [self.madd_frames if t in MADD_TOKENS else base for t in ph]
        if self.frames_per_token < 1.5:                            # squeeze: fewer frames than CTC needs
            frames = [1] * len(ph)
        return synthesize(ph, frames, f0=self.f0, vocab=make_vocab(), seed=seed)


_BACKENDS: dict[str, AcousticBackend] = {}


def register_backend(backend: AcousticBackend) -> AcousticBackend:
    if not isinstance(backend, AcousticBackend):
        raise TypeError("not an AcousticBackend")
    if str(backend.riwayah).lower() == "hafs":
        raise ValueError("no backend can be registered for Hafs: its frozen path is fixed")
    _BACKENDS[backend.riwayah] = backend
    return backend


def get_backend(riwayah: str) -> AcousticBackend:
    if riwayah not in _BACKENDS:
        raise LookupError(f"no acoustic backend registered for {riwayah!r}: choose one explicitly "
                          "(MuaalemBackend, a Warsh-trained model, or SyntheticBackend for tests)")
    return _BACKENDS[riwayah]


__all__ = ["AcousticBackend", "GuardResult", "MuaalemBackend", "SyntheticBackend", "alignment_guard", "get_backend",
           "min_frames", "register_backend"]
