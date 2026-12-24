"""assess(): one recording -> verdicts, through all three stages.

    text + rules (Stage 1) -> model, alignment, passage, pauses, features (Stage 2) -> judge (Stage 3)

Stage 1 and 2 outputs are cached per audio:model:rules (+ profile), so reloading a recalibrated judge re-judges a
recording without touching the model again."""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .cache import audio_hash, cache_key, rules_version
from .judge import Judge
from .judge.gating import gate_reason
from .judge.verdict import NOT_JUDGED, REJECT, SUPPRESSED, UNCERTAIN
from .rules import HAFS_SHATIBIYYA, Profile
from .runner.stage2 import Benchmark, candidate_layers, load_wave, process_clip
from .text import build_reference


@dataclass
class Assessment:
    passage: str
    profile: str
    clip: dict
    verdicts: pd.DataFrame
    cached: bool = False
    notes: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)

    def to_api(self) -> dict:
        from .api import to_api
        return to_api(self)

    def summary(self) -> dict:
        return self.verdicts.verdict.value_counts().to_dict()

    def feedback(self) -> list[str]:
        """One line per reject (root causes only) and per withheld verdict."""
        out = []
        for r in self.verdicts.itertuples():
            word = getattr(r, "word_text", f"word {r.word}")
            if r.verdict == REJECT:
                out.append(f"{word}: {r.rule.replace('_', ' ')} needs correction")
            elif r.verdict == SUPPRESSED:
                out.append(f"{word}: {r.rule.replace('_', ' ')} not judged separately; explained by {r.root_cause}")
        return out


def _bench(passage) -> Benchmark:
    if isinstance(passage, Benchmark):
        return passage
    sura, aya, *rest = passage
    n = len(build_reference(sura, aya, phonetize=False).words)
    first, last = (rest + [None, None])[:2]
    last = n - 1 if last is None else last
    return Benchmark(name=f"{sura}:{aya}", sura=sura, aya=aya, last=last, slot_map={},
                     firsts=(first,) if first is not None else None)


def _wave(audio) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        return load_wave({"path": str(audio), "bytes": None})
    if isinstance(audio, dict):
        return load_wave(audio)
    return np.asarray(audio, np.float32)


def assess(audio, passage, profile: Profile = HAFS_SHATIBIYYA, *, judge: Judge | str | Path | None = None,
           age: float | None = None, runner=None, posteriors=None, cache_dir: str | Path | None = None,
           clip_id: str = "clip", mode: str | None = None, model_ref_fn=None) -> Assessment:
    """audio: 16 kHz samples, a file path, or a datasets audio dict. passage: (sura, aya), (sura, aya, first, last)
    or a Benchmark. judge: a fitted Judge or the path of an exported judge.json. age: the reader's age if known
    (children get the shift-robust thresholds; unknown age is judged with adult thresholds and noted).
    posteriors: a Posteriors object or a callable(wave) -> Posteriors, to skip the model (tests, offline replays).
    model_ref_fn: layer -> the quran_transcript output fed to the model's sifa input. Default: the Hafs phonetizer
    on the layer's text, which is only valid for a Hafs reference; another reading must pass its own (the phoneme
    head ignores it, the sifa heads do not)."""
    import time
    t0 = time.perf_counter()
    bench, wave = _bench(passage), _wave(audio)
    notes = []
    model_version = getattr(runner, "model_version", None) or ("posteriors" if posteriors is not None else
                                                               "quran-muaalem/muaalem-model-v3_2")
    key = cache_key(audio_hash(wave.tobytes()), model_version, rules_version()) + f":{profile.name}:{bench.name}"
    path = Path(cache_dir) / "assess" / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".pkl") if cache_dir else None
    cached = bool(path and path.exists())
    if cached:
        rows, clip = pickle.loads(path.read_bytes())
    else:
        layers = candidate_layers(bench)
        if posteriors is not None:
            post = posteriors(wave) if isinstance(posteriors, Callable) and not hasattr(posteriors, "heads") else posteriors
        else:
            if runner is None:
                from .acoustic import ModelRunner
                runner = ModelRunner(Path(cache_dir) / "model" if cache_dir else "stage2_cache")
            widest_ref, widest = layers[min(layers)]
            if model_ref_fn is None:
                if widest_ref.riwayah != "hafs":
                    raise ValueError(f"{widest_ref.riwayah} reference: pass model_ref_fn (the Hafs phonetizer cannot "
                                     "read another riwayah's text)")
                from quran_transcript import quran_phonetizer  # type: ignore
                from .text.reference import default_moshaf
                ref_out = quran_phonetizer(widest.text, default_moshaf(), remove_spaces=True)
            else:
                ref_out = model_ref_fn(widest)
            post = runner.run(wave, ref_out)
        rows, clip = process_clip(clip_id, post, layers, bench, profile)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(pickle.dumps((rows, clip)))
    t1 = time.perf_counter()
    df = pd.DataFrame(rows)
    df["age"] = age
    df["clip_tempo_tier"], df["clip_tempo_unit_s"] = clip.get("tempo_tier"), clip.get("tempo_unit_s")
    df["median_vowel_interval_s"] = clip.get("median_vowel_interval_s")
    if isinstance(judge, (str, Path)):
        judge = Judge.load(judge)
    if judge is None:
        df["gate"] = [gate_reason(f, m) for f, m in zip(df.quality_flags, df.measure)]
        df["verdict"] = np.where(df.gate != "", NOT_JUDGED, UNCERTAIN)
        df["reason"] = np.where(df.gate != "", df.gate, "no calibrated judge loaded")
        notes.append("no judge: features only, every judgeable slot is uncertain")
    else:
        fitted = judge.info.get("rules_version")
        if fitted and fitted != rules_version():
            notes.append(f"judge calibrated under rules {fitted}, running {rules_version()}: recalibrate before trusting "
                         "verdicts (Stage 1/2 changes move the scores the thresholds were set on)")
        if age is None:
            notes.append("age unknown: adult thresholds used")
        df = judge.predict(df, mode=mode)
    t2 = time.perf_counter()
    timings = {"stages_1_2_ms": round(1000 * (t1 - t0), 1), "stage_3_ms": round(1000 * (t2 - t1), 1),
               "total_ms": round(1000 * (t2 - t0), 1)}
    return Assessment(bench.name, profile.name, clip, df, cached, notes, timings)
