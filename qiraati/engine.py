"""Qiraati engine: one recording + (sura, aya) + a reading (or "auto") -> a complete, explained assessment.

    preflight -> posteriors (one shared quran-muaalem model) -> qira'ah detection (CTC likelihood of every reading's
    expected phonemes) -> Stages 1-3 on the chosen reading -> schema v1 + reading contract -> explanations

What each reading may claim is decided by the registry and qiraati.schema, never here: Hafs keeps its calibrated
judge (red only where a rule holds conformal pools); Warsh and Shu'bah are `uncalibrated_drill_only`, so their items
are hints (likely correct / likely needs correction), never graded and never red.

Numbering: Hafs and Shu'bah use the Kufan count (6236 ayat); Warsh uses its own Madani count (6214), so a Warsh
request names a Warsh ayah. Auto-detect works in Kufan numbering and includes Warsh only where the Warsh ayah and the
Hafs ayah are the same words (a 1:1 entry of the numbering map).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ahkam, madd_norm

log = logging.getLogger("qiraati.engine")

HAFS, WARSH, SHUBA = "hafs_shatibiyya", "warsh_azraq", "shuba_shatibiyya"
READINGS = (HAFS, WARSH, SHUBA)
AUTO = "auto"
DETECT_TEMPERATURE = 3.0        # nats: softmax temperature of the reading posterior (verify on labelled readings)
UNDERSHOOT_MARGIN = 1.5         # harakat from the nearest allowed length before an uncalibrated madd gets a hint
OVERSHOOT_MARGIN = 2.5          # ... past the longest allowed length (verify against reviewer labels)
MAX_DETECT_POINTS = 12
MISMATCH_ACCURACY = 30.0        # % of words found below which the recording is reported as another ayah
SEVERITY = {"needs_correction": 4, "lahn": 4, "likely_needs_correction": 3, "practice": 3, "uncertain": 1,
            "correct": 0, "likely_correct": 0}


class EngineError(ValueError):
    """A request the engine cannot serve (bad ayah, unsupported reading, numbering mismatch)."""


# ---------------------------------------------------------------- quran index

EN_NAMES = (
    "Al-Fatihah", "Al-Baqarah", "Aal-Imran", "An-Nisa", "Al-Ma'idah", "Al-An'am", "Al-A'raf", "Al-Anfal", "At-Tawbah",
    "Yunus", "Hud", "Yusuf", "Ar-Ra'd", "Ibrahim", "Al-Hijr", "An-Nahl", "Al-Isra", "Al-Kahf", "Maryam", "Ta-Ha",
    "Al-Anbiya", "Al-Hajj", "Al-Mu'minun", "An-Nur", "Al-Furqan", "Ash-Shu'ara", "An-Naml", "Al-Qasas", "Al-'Ankabut",
    "Ar-Rum", "Luqman", "As-Sajdah", "Al-Ahzab", "Saba", "Fatir", "Ya-Sin", "As-Saffat", "Sad", "Az-Zumar", "Ghafir",
    "Fussilat", "Ash-Shura", "Az-Zukhruf", "Ad-Dukhan", "Al-Jathiyah", "Al-Ahqaf", "Muhammad", "Al-Fath",
    "Al-Hujurat", "Qaf", "Adh-Dhariyat", "At-Tur", "An-Najm", "Al-Qamar", "Ar-Rahman", "Al-Waqi'ah", "Al-Hadid",
    "Al-Mujadilah", "Al-Hashr", "Al-Mumtahanah", "As-Saff", "Al-Jumu'ah", "Al-Munafiqun", "At-Taghabun", "At-Talaq",
    "At-Tahrim", "Al-Mulk", "Al-Qalam", "Al-Haqqah", "Al-Ma'arij", "Nuh", "Al-Jinn", "Al-Muzzammil", "Al-Muddaththir",
    "Al-Qiyamah", "Al-Insan", "Al-Mursalat", "An-Naba", "An-Nazi'at", "'Abasa", "At-Takwir", "Al-Infitar",
    "Al-Mutaffifin", "Al-Inshiqaq", "Al-Buruj", "At-Tariq", "Al-A'la", "Al-Ghashiyah", "Al-Fajr", "Al-Balad",
    "Ash-Shams", "Al-Layl", "Ad-Duha", "Ash-Sharh", "At-Tin", "Al-'Alaq", "Al-Qadr", "Al-Bayyinah", "Az-Zalzalah",
    "Al-'Adiyat", "Al-Qari'ah", "At-Takathur", "Al-'Asr", "Al-Humazah", "Al-Fil", "Quraysh", "Al-Ma'un", "Al-Kawthar",
    "Al-Kafirun", "An-Nasr", "Al-Masad", "Al-Ikhlas", "Al-Falaq", "An-Nas",
)


@lru_cache(maxsize=1)
def surahs() -> list[dict]:
    """114 surahs: Arabic name and Kufan ayah count from quran_transcript, Madani (Warsh) count from the Warsh text."""
    from quran_transcript import Aya  # type: ignore
    warsh = _warsh_counts()
    out = []
    for s in range(1, 115):
        g = Aya(s, 1).get()
        out.append({"number": s, "name_ar": g.sura_name, "name_en": EN_NAMES[s - 1], "ayat": int(g.num_ayat_in_sura),
                    "ayat_warsh": warsh.get(s)})
    return out


@lru_cache(maxsize=1)
def _warsh_counts() -> dict[int, int]:
    try:
        from .readings.warsh_azraq import text as wt
        out: dict[int, int] = {}
        for s, a in wt.ayat():
            out[s] = max(out.get(s, 0), a)
        return out
    except Exception as e:                                   # the Warsh text is vendored; this should not happen
        log.error("Warsh text unavailable: %s", e)
        return {}


def ayah_count(reading: str, sura: int) -> int:
    if not 1 <= int(sura) <= 114:
        raise EngineError(f"sura {sura} is not between 1 and 114")
    s = surahs()[int(sura) - 1]
    n = s["ayat_warsh"] if reading == WARSH else s["ayat"]
    if not n:
        raise EngineError(f"no {reading} text for sura {sura}")
    return int(n)


def _check_ayah(reading: str, sura: int, aya: int) -> None:
    n = ayah_count(reading, sura)
    if not 1 <= int(aya) <= n:
        raise EngineError(f"ayah {aya} is not in sura {sura} ({n} ayat in the {'Madani' if reading == WARSH else 'Kufan'}"
                          " count)")


@lru_cache(maxsize=1)
def _numbering():
    from .readings.warsh_azraq import calibration_plan as CP
    m = CP.numbering_map()
    back: dict[str, list[str]] = {}
    for wk, v in m.items():
        for hk in v.get("hafs") or []:
            back.setdefault(hk, []).append(wk)
    return m, back


def warsh_for_hafs(sura: int, aya: int) -> tuple[int, int] | None:
    """The Warsh ayah that is exactly this Hafs ayah (same words), else None."""
    m, back = _numbering()
    ws = back.get(f"{sura}:{aya}", [])
    if len(ws) == 1 and (m[ws[0]].get("hafs") or []) == [f"{sura}:{aya}"]:
        s, a = (int(x) for x in ws[0].split(":"))
        return s, a
    return None


def hafs_for_warsh(sura: int, aya: int) -> list[tuple[int, int]]:
    m, _ = _numbering()
    return [tuple(int(x) for x in k.split(":")) for k in (m.get(f"{sura}:{aya}", {}).get("hafs") or [])]


# ---------------------------------------------------------------- per-reading references

def canonical(reading: str) -> str:
    from . import registry
    if str(reading).lower() == AUTO:
        return AUTO
    by_riwayah = {s.riwayah: s.name for s in registry.assessable() if s.name in READINGS}
    try:
        spec = registry.get(by_riwayah.get(str(reading).lower(), reading))
    except KeyError:
        raise EngineError(f"unknown reading {reading!r}; choose one of {list(READINGS)} or 'auto'") from None
    if spec.name not in READINGS:
        raise EngineError(f"{spec.name} is {spec.maturity}: not assessable in this release")
    return spec.name


def display_reference(reading: str, sura: int, aya: int):
    """The Uthmani reference (no phonetic layer) the reader sees and the slots' units refer to."""
    _check_ayah(reading, sura, aya)
    if reading == HAFS:
        from tajweed_eval.text import build_reference
        return build_reference(sura, aya, phonetize=False)
    if reading == SHUBA:
        from .readings.shuba_shatibiyya.text import build_shuba_reference
        return build_shuba_reference(sura, aya, phonetize=False)
    from .readings.warsh_azraq.text import build_warsh_drill_reference
    return build_warsh_drill_reference(sura, aya, phonetize=False)


def benchmark(reading: str, sura: int, aya: int):
    """A core Benchmark for a whole-ayah reading from its first word (the reader may pause and resume inside it)."""
    from tajweed_eval.runner.stage2 import Benchmark
    _check_ayah(reading, sura, aya)
    n = len(display_reference(reading, sura, aya).words)
    if reading == HAFS:
        return Benchmark(name=f"hafs {sura}:{aya}", sura=sura, aya=aya, last=n - 1, slot_map={}, firsts=(0,))
    if reading == SHUBA:
        from .readings.shuba_shatibiyya.text import build_shuba_reference
        return Benchmark(name=f"shuba {sura}:{aya}", sura=sura, aya=aya, last=n - 1, slot_map={}, firsts=(0,),
                         build=lambda pa: build_shuba_reference(sura, aya, pa, phonetize=True))
    from .warsh_stage2 import warsh_benchmark
    return warsh_benchmark(sura, aya)


def profile_of(reading: str):
    from . import registry
    return registry.get(reading).profile


def _hafs_moshaf():
    from quran_transcript import MoshafAttributes  # type: ignore
    return MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4,
                            madd_aared_len=4)


def model_ref(reading: str, sura: int, aya: int, layer):
    """What the model's sifa input receives (its phoneme head ignores it): the reading's own text through
    quran_transcript for Hafs / Shu'bah; for Warsh the Hafs text of the Hafs ayat its words fall in (quran_transcript
    cannot read the Warsh text), the 'hafs_ayah' strategy of the Warsh alignment benchmark."""
    from quran_transcript import quran_phonetizer  # type: ignore
    if reading == SHUBA:
        from .readings.shuba_shatibiyya.phonetizer import shuba_moshaf
        return quran_phonetizer(layer.text, shuba_moshaf(), remove_spaces=True)
    if reading == WARSH:
        from tajweed_eval.text import load_uthmani
        keys = hafs_for_warsh(sura, aya) or [(sura, aya)]
        return quran_phonetizer(" ".join(load_uthmani(s, a) for s, a in keys), _hafs_moshaf(), remove_spaces=True)
    return quran_phonetizer(layer.text, _hafs_moshaf(), remove_spaces=True)


# ---------------------------------------------------------------- the engine

@dataclass
class Detection:
    reading: str
    posterior: dict              # reading -> P(reading | audio), readings with identical phonemes share one group
    log_likelihood: dict
    distinguishable: bool
    points: list                 # variation points between the two best distinct readings
    note: str = ""

    def to_dict(self) -> dict:
        return {"detected": self.reading, "posterior": {k: round(v, 4) for k, v in self.posterior.items()},
                "log_likelihood": {k: round(v, 2) for k, v in self.log_likelihood.items()},
                "distinguishable": self.distinguishable, "points": self.points, "note": self.note,
                "temperature": DETECT_TEMPERATURE}


class Engine:
    """Thread-safe; one model shared by every request. backend: 'muaalem' (the real model) or 'synthetic' (posteriors
    synthesised from the expected phonemes: plumbing and UI demos only — it never listens to the audio)."""

    def __init__(self, cache_dir: str | Path | None = None, hafs_judge: str | Path | None = None,
                 device: str | None = None, backend: str | None = None):
        self.cache_dir = Path(cache_dir or os.environ.get("QIRAATI_CACHE", "qiraati_cache"))
        self.hafs_judge_path = Path(hafs_judge or os.environ.get("QIRAATI_HAFS_JUDGE", _default_judge()))
        self.device = device or os.environ.get("QIRAATI_DEVICE") or None
        self.backend = (backend or os.environ.get("QIRAATI_BACKEND", "muaalem")).lower()
        if self.backend not in ("muaalem", "synthetic"):
            raise ValueError("backend must be 'muaalem' or 'synthetic'")
        self._runner = None
        self._runner_error: str | None = None
        self._loading = False
        self._load_lock = threading.Lock()
        self._judge = None
        self._judge_mtime = None
        self.warmup_ms: float | None = None
        self._other_judges: dict[str, tuple] = {}
        from .gate import Gate
        self.gate = Gate()

    # -- model ------------------------------------------------------------------------------------------------
    def status(self) -> dict:
        if self.backend == "synthetic":
            state = "synthetic"
        elif self._runner is not None:
            state = "ready"
        elif self._runner_error:
            state = "error"
        else:
            state = "loading" if self._loading else "idle"
        out = {"backend": self.backend, "model": state, "device": getattr(self._runner, "device", self.device),
               "error": self._runner_error, "warmup_ms": self.warmup_ms, "hafs_judge": str(self.hafs_judge_path) if self.hafs_judge_path.exists()
               else None}
        return out

    def load_model(self):
        """Load quran-muaalem once (downloads the weights on first use); safe to call from several threads."""
        if self.backend == "synthetic":
            return None
        if self._runner is not None:
            return self._runner
        with self._load_lock:
            if self._runner is None:
                self._loading, self._runner_error = True, None
                try:
                    from tajweed_eval.acoustic import ModelRunner
                    t0 = time.perf_counter()
                    self._runner = ModelRunner(self.cache_dir / "model", device=self.device)
                    log.info("model ready on %s in %.1f s", self._runner.device, time.perf_counter() - t0)
                except Exception as e:                           # reported by /api/health, retried on next request
                    self._runner_error = f"{type(e).__name__}: {e}"[:500]
                    log.exception("model failed to load")
                    raise
                finally:
                    self._loading = False
        return self._runner

    def warmup(self) -> float | None:
        """One uncached forward pass on 2 s of quiet noise, so the first learner does not pay for lazy kernel / allocator
        set-up (several seconds on CPU). Nothing is cached or returned to anyone."""
        if self.backend == "synthetic":
            return None
        runner = self.load_model()
        cands = self._candidates(1, 1, HAFS)
        s, a, lay = cands[HAFS]
        t0 = time.perf_counter()
        noise = (np.random.default_rng(0).standard_normal(2 * 16000) * 1e-3).astype(np.float32)
        runner._forward(noise, model_ref(HAFS, s, a, lay))
        self.warmup_ms = round(1000 * (time.perf_counter() - t0), 1)
        log.info("model warm-up forward: %.0f ms", self.warmup_ms)
        return self.warmup_ms

    def preload_async(self, warm: bool = True) -> None:
        if self.backend != "synthetic":
            def go():
                _quiet(self.load_model)
                if warm and self._runner is not None:
                    _quiet(self.warmup)
            threading.Thread(target=go, name="qiraati-model-load", daemon=True).start()

    def hafs_judge(self):
        from tajweed_eval.judge import Judge
        p = self.hafs_judge_path
        if not p.exists():
            return None
        m = p.stat().st_mtime_ns
        if m != self._judge_mtime:
            self._judge, self._judge_mtime = Judge.load(p), m
        return self._judge

    def judge_path_for(self, name: str) -> Path | None:
        """Hafs: the frozen / deployed judge. Other readings: <QIRAATI_JUDGE_DIR or cal dir/judges>/<registry name>,
        written by scripts/colab_calibrate.py. None when no judge is deployed (every finding stays a hint)."""
        from . import registry
        from .gate import cal_dir
        if name == HAFS:
            return self.hafs_judge_path
        try:
            fname = registry.judge_artifact(name)
        except LookupError:
            return None
        return Path(os.environ.get("QIRAATI_JUDGE_DIR") or (cal_dir() / "judges")) / fname

    def judge_for(self, name: str):
        """The loaded judge of a reading (reloaded when its file changes), or None."""
        if self.backend == "synthetic":
            return None                                   # synthetic posteriors are never graded
        if name == HAFS:
            return self.hafs_judge()
        from tajweed_eval.judge import Judge
        p = self.judge_path_for(name)
        if p is None or not p.exists():
            return None
        m = p.stat().st_mtime_ns
        hit = self._other_judges.get(name)
        if hit is None or hit[0] != m:
            hit = (m, Judge.load(p))
            self._other_judges[name] = hit
        return hit[1]

    def gate_status(self, reading: str):
        """The calibration-gate state of one reading (see qiraati.gate)."""
        from tajweed_eval.cache import rules_version
        from . import registry
        spec = registry.get(canonical(reading))
        judge = self.judge_for(spec.name)
        jp = self.judge_path_for(spec.name) if judge is not None else None
        return self.gate.status(spec.name, spec.riwayah, jp, (judge.info.get("rules_version") if judge else None),
                                rules_version())

    # -- posteriors ------------------------------------------------------------------------------------------
    def _posteriors(self, wave, reading: str, sura: int, aya: int, layer):
        if self.backend == "synthetic":
            from tajweed_eval.acoustic.synth import make_vocab, synthesize
            from tajweed_eval.acoustic.vocab import HAMZA_MOSAHALA, MADD_TOKENS, SAKT
            toks = layer.phonemes
            frames = [5 if t in MADD_TOKENS else 3 for t in toks]
            # the real model's vocabulary has sakt and tasheel too; keep every reading's string scorable
            return synthesize(toks, frames, f0=150.0, vocab=make_vocab(SAKT + HAMZA_MOSAHALA), seed=0, fade_end_s=0.03)
        runner = self.load_model()
        ref_out = model_ref(reading, sura, aya, layer)
        ns = "ref:" + hashlib.sha1(str(getattr(ref_out, "phonemes", "")).encode("utf-8")).hexdigest()[:12]
        return runner.run(np.asarray(wave, np.float32), ref_out, namespace=ns)

    # -- detection -------------------------------------------------------------------------------------------
    def _candidates(self, sura: int, aya: int, reading: str) -> dict:
        """reading -> (sura, aya in its own numbering, whole-ayah phonetic layer) for every reading comparable with
        the requested one on this ayah."""
        out = {}
        if reading == WARSH:
            pairs = {WARSH: (sura, aya)}
            h = hafs_for_warsh(sura, aya)
            if len(h) == 1 and warsh_for_hafs(*h[0]) == (sura, aya):
                pairs.update({HAFS: h[0], SHUBA: h[0]})
        else:
            pairs = {HAFS: (sura, aya), SHUBA: (sura, aya)}
            w = warsh_for_hafs(sura, aya)
            if w is not None:
                pairs[WARSH] = w
        for r, (s, a) in pairs.items():
            try:
                b = benchmark(r, s, a)
                ref = b.reference(())
                lay = next(l for l in ref.phonetic if l.first_word == 0 and l.last_word == b.last)
                out[r] = (s, a, lay)
            except Exception as e:                       # a reading that cannot be built here is left out, logged
                log.warning("detection: %s %s:%s unavailable: %s", r, s, a, e)
        return out

    def detect(self, post, candidates: dict) -> Detection | None:
        from tajweed_eval.acoustic.ctc import log_likelihood_batch
        keys, seqs, phon = [], [], {}
        for r, (_, _, lay) in candidates.items():
            try:
                seqs.append(post.vocab.ids(lay.phonemes)); keys.append(r); phon[r] = lay.phonemes
            except KeyError as e:
                log.warning("detection: %s has tokens outside the model vocabulary: %s", r, e)
        if not keys:
            return None
        lls = dict(zip(keys, (float(x) for x in log_likelihood_batch(post.phonemes, seqs, post.vocab.blank))))
        groups: dict[str, list[str]] = {}
        for r in keys:
            groups.setdefault(phon[r], []).append(r)
        glls = {p: lls[rs[0]] for p, rs in groups.items()}
        finite = {p: v for p, v in glls.items() if math.isfinite(v)}
        if not finite:
            return Detection(keys[0], {r: 1.0 / len(keys) for r in keys}, lls, False, [],
                             "the audio cannot be aligned to any reading of this ayah")
        top = max(finite.values())
        w = {p: math.exp((v - top) / DETECT_TEMPERATURE) if math.isfinite(v) else 0.0 for p, v in glls.items()}
        z = sum(w.values())
        post_r = {r: w[phon[r]] / z for r in keys}             # a group's mass is shared by its readings' label
        best_p = max(finite, key=finite.get)
        best = groups[best_p]
        distinct = len(groups) > 1
        note = ""
        if not distinct:
            note = "these readings are pronounced identically in this ayah: nothing in the audio tells them apart"
        elif len(best) > 1:
            note = f"{' and '.join(best)} read this ayah identically"
        points = self._points(post, best_p, finite, groups) if distinct else []
        return Detection(best[0], post_r, lls, distinct, points, note)

    def _points(self, post, best_p: str, finite: dict, groups: dict) -> list:
        """Variation points between the best reading and the runner-up: each differing stretch swapped into the best
        reading alone, and its log-likelihood change (positive = the audio prefers the best reading there)."""
        import difflib
        from tajweed_eval.acoustic.ctc import log_likelihood_batch
        others = sorted((p for p in finite if p != best_p), key=lambda p: -finite[p])
        if not others:
            return []
        alt_p = others[0]
        ops = [o for o in difflib.SequenceMatcher(None, best_p, alt_p, autojunk=False).get_opcodes() if o[0] != "equal"]
        ops = ops[:MAX_DETECT_POINTS]
        seqs = []
        for _, i1, i2, j1, j2 in ops:
            seqs.append(best_p[:i1] + alt_p[j1:j2] + best_p[i2:])
        try:
            ids = [post.vocab.ids(s) for s in seqs]
        except KeyError:
            return []
        lls = log_likelihood_batch(post.phonemes, ids, post.vocab.blank) if ids else []
        base = finite[best_p]
        out = []
        for (_, i1, i2, j1, j2), ll in zip(ops, lls):
            ctx0 = max(0, i1 - 4)
            out.append({"best": best_p[ctx0:i2 + 4], "other": best_p[ctx0:i1] + alt_p[j1:j2] + best_p[i2:i2 + 4],
                        "best_readings": groups[best_p], "other_readings": groups[alt_p],
                        "dll": round(float(base - ll), 2) if math.isfinite(ll) else None})
        return out

    # -- assessment ------------------------------------------------------------------------------------------
    def assess(self, wave, sura: int, aya: int, reading: str = HAFS, *, age: float | None = None,
               gender: str = "m", mode: str = "standard", policy: str = "practice",
               madd_scale: float | None = None) -> dict:
        """madd_scale: optional per-speaker madd style from earlier clips of the same reader (a previous response's
        madd_style.clip_scale); see qiraati.madd_norm. It can only withdraw uncalibrated overshoot hints."""
        from tajweed_eval.assessment import assess
        from tajweed_eval.service.feedback_ar import madd_estimate
        from tajweed_eval.api_v1 import to_api_v1
        from tajweed_eval.judge import MODES
        from tajweed_eval.service.preflight import preflight
        from . import registry
        from .gate import POLICIES, apply as apply_gate
        from .schema import with_reading
        t0 = time.perf_counter()
        if policy not in POLICIES:
            raise EngineError(f"policy must be one of {list(POLICIES)}")
        try:
            prior = madd_norm.check_prior(madd_scale)
        except ValueError as e:
            raise EngineError(str(e)) from None
        sura, aya = int(sura), int(aya)
        requested = canonical(reading)
        if mode not in MODES:
            raise EngineError(f"mode must be one of {sorted(MODES)}")
        if gender not in ("m", "f"):
            raise EngineError("gender must be 'm' or 'f'")
        base_reading = HAFS if requested == AUTO else requested
        _check_ayah(base_reading, sura, aya)
        wave, offset_s = condition_offset(np.asarray(wave, np.float32))
        pf = preflight(wave)
        base = {"schema_version": "1.0", "mode": mode, "policy": policy, "requested_reading": requested, "sura": sura, "aya": aya,
                "backend": self.backend,
                "preflight": {"ok": pf.ok, "problems": pf.problems, "warnings": pf.warnings, "metrics": pf.metrics,
                              "messages_ar": pf.messages("ar"), "messages_en": pf.messages("en")}}
        if not pf.ok:
            return {**base, "status": "rerecord", "items": [], "words": [], "metrics": {},
                    "timings_ms": {"total_ms": _ms(t0)}}

        cands = self._candidates(sura, aya, base_reading)
        if base_reading not in cands:
            raise EngineError(f"{base_reading} {sura}:{aya} could not be built")
        s0, a0, lay0 = cands[base_reading]
        t1 = time.perf_counter()
        post = self._posteriors(wave, base_reading, s0, a0, lay0)
        t2 = time.perf_counter()
        det = self.detect(post, cands) if len(cands) > 1 else None
        chosen = det.reading if requested == AUTO and det is not None else base_reading
        cs, ca, clay = cands[chosen]
        if chosen != base_reading:
            post = self._posteriors(wave, chosen, cs, ca, clay)
        spec = registry.get(chosen)
        bench = benchmark(chosen, cs, ca)
        judge = self.judge_for(chosen)                      # None for synthetic posteriors: never graded
        a = assess(wave, bench, spec.profile, judge=judge, age=age, posteriors=post, mode=mode,
                   cache_dir=None, clip_id="request")
        t3 = time.perf_counter()
        dt = judge.config.duration_target if judge is not None else None
        child = (judge.info.get("child_green_empirical") if judge is not None else None) or None
        api = to_api_v1(a, MODES[mode], gender, dt, child)
        _measured_hints(api["items"], a.verdicts)
        _variation_over_lahn(api, a.verdicts)
        madd_style = madd_norm.relax(api["items"], a.verdicts.to_dict("records"), madd_estimate,
                                     margin=OVERSHOOT_MARGIN, prior=prior)
        api = with_reading({**api, "schema_version": "1.0", "mode": mode, "preflight": base["preflight"],
                            "status": "rerecord" if api["rerecord_recommended"] else "ok"}, spec)
        shown = display_reference(chosen, cs, ca)
        explained = _explain(api, a, shown)
        _shift_times(explained["items"], offset_s)                # times in the audio the caller sent, not trimmed
        _shift_times(explained["words"], offset_s)
        detection = det.to_dict() if det is not None else None
        gate = apply_gate(explained["items"], explained["words"], explained["text"], policy, self.gate_status(chosen))
        metrics = _metrics(explained["items"], explained["words"], det, chosen)
        notes = list(api.get("notes", []))
        acc = metrics.get("overall_accuracy")
        mismatch = acc is not None and metrics["words_total"] >= 2 and acc < MISMATCH_ACCURACY
        if mismatch:
            notes.insert(0, "the recording does not match this ayah in this reading (most words were not found): check "
                            "the surah / ayah and the numbering (Warsh uses the Madani count)")
        if self.backend == "synthetic":
            notes.insert(0, "DEMO: synthetic posteriors made from the expected phonemes; the audio was not listened to")
        if gate["banner"] in ("calibrating", "unverified"):
            notes.append(f"{chosen} is {gate['status']}: findings are practice hints, never red"
                         + (" (strict mode needs a signed-off calibration)" if policy == "strict" else ""))
        if judge is None and chosen == HAFS and self.backend != "synthetic":
            notes.append("no Hafs judge found: every item is a hint, nothing is graded")
        timings = {**api.get("timings_ms", {}), "references_ms": round(1000 * (t1 - t0), 1),
                   "model_ms": round(1000 * (t2 - t1), 1), "stages_ms": round(1000 * (t3 - t2), 1),
                   "total_ms": _ms(t0)}
        return {**base, **api, "reading_used": chosen, "reading_sura": cs, "reading_aya": ca,
                "reading_info": _reading_info(spec), "detection": detection, "metrics": metrics,
                "ayah_mismatch": mismatch, "gate": gate, "madd_style": madd_style, "audio_offset_s": round(offset_s, 3),
                "text": explained["text"], "words": explained["words"], "items": explained["items"],
                "notes": notes, "timings_ms": timings}


def _default_judge() -> str:
    here = Path(__file__).resolve().parents[1] / "notebooks" / "stage3_out" / "judge.json"
    return str(here)


def _quiet(fn):
    try:
        fn()
    except Exception as e:                               # load_model logs its own traceback
        log.warning("%s failed: %s", getattr(fn, "__name__", "background task"), e)


def _ms(t0: float) -> float:
    return round(1000 * (time.perf_counter() - t0), 1)


def condition(wave: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Input conditioning before the pre-flight gate: finite samples only, DC offset removed, and very long leading /
    trailing silence trimmed to 0.5 s (the gate and the truncation checks need some silence at both ends, so it is
    never trimmed to zero). No loudness normalisation: clipping must stay visible to the gate."""
    return condition_offset(wave, sr)[0]


def condition_offset(wave: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, float]:
    """condition(), and the seconds trimmed from the start (add them back to report times in the caller's audio)."""
    w = np.nan_to_num(np.asarray(wave, np.float32).ravel())
    if not len(w):
        return w, 0.0
    w = w - float(np.mean(w))
    hop = int(0.01 * sr)
    n = len(w) // hop
    if n < 10:
        return w, 0.0
    rms = np.sqrt(np.mean(w[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    loud = np.where(rms > max(1e-4, 0.05 * float(np.percentile(rms, 95))))[0]
    if not len(loud):
        return w, 0.0
    keep = int(0.5 * sr)
    a = max(0, loud[0] * hop - keep)
    b = min(len(w), (loud[-1] + 1) * hop + keep)
    return w[a:b].astype(np.float32), a / sr


def _shift_times(rows: list[dict], offset_s: float) -> None:
    if not offset_s:
        return
    for r in rows:
        for k in ("t_start", "t_end"):
            if isinstance(r.get(k), (int, float)):
                r[k] = round(r[k] + offset_s, 3)


def _measured_hints(items: list[dict], verdicts) -> None:
    """Uncalibrated duration slots (no conformal pools: Warsh, Shu'bah, uncalibrated Hafs madds) are `uncertain` in
    schema v1. Their measured length still says something: within 0.75 harakah of an allowed length -> a 'likely
    correct' hint, UNDERSHOOT_MARGIN (OVERSHOOT_MARGIN past the longest length) or more away -> 'likely needs
    correction'. Hints only: never green, never red, never graded. Uncalibrated heavy / light hints backed by only one
    of their two cues are withdrawn to 'uncertain'."""
    from tajweed_eval.service.feedback_ar import madd_estimate
    rows = {r["slot_id"]: r for r in verdicts.to_dict("records")}
    for it in items:
        r = rows.get(it.get("slot_id")) or {}
        if it.get("measure") == "sifa" and it.get("hint") == "likely_needs_correction" and not it.get("graded"):
            # heavy / light has two cues (the model's sifa head, the vowel's F2). The head is a CTC output, not
            # frame-aligned, and on its own it misreads expert recitation (e.g. the lam of the Name): one cue is not
            # enough to tell a learner they are wrong.
            cues = [_finite(r.get("tafkheem_frac")), _finite(r.get("f2_contrast_z"))]
            if not all(cues):
                it.update(decision="uncertain", hint=None, reason_code="single_cue", feedback_ar=None)
            continue
        if it.get("decision") != "uncertain" or it.get("measure") != "duration" or it.get("guarantee_tier") != "provisional":
            continue
        if not r:
            continue
        try:
            est = float(madd_estimate(r))
            allowed = [float(x) for x in json.loads(r.get("allowed") or "[]") if not isinstance(x, bool)]
        except (TypeError, ValueError):
            continue
        if not math.isfinite(est) or not allowed:
            continue
        d = min(abs(est - x) for x in allowed)
        # holding a madd past its longest length is a common style of slow (mujawwad) recitation, and the end of a
        # long madd is the least sharp boundary: overshoot needs a wider margin than a short madd before it is flagged
        far = OVERSHOOT_MARGIN if est > max(allowed) else UNDERSHOOT_MARGIN
        if d <= 0.75:
            it.update(decision="practice_hint", hint="likely_correct", color=None, graded=False, reason_code="")
        elif d >= far:
            it.update(decision="practice_hint", hint="likely_needs_correction", color=None, graded=False,
                      reason_code="", measurement={"estimated_harakat": round(est, 2), "allowed": allowed})


def _variation_over_lahn(api: dict, verdicts) -> None:
    """A word read in another reading's form (Hafs's عَلَيْهُ where Shu'bah reads عَلَيْهِ) fails the integrity gate,
    which knows only the selected reading's letters, so the word was reported as lahn jali and the reading rule
    written for exactly that difference (shuba.farsh, warsh.naql ...) went unassessed. When that rule's own
    hypothesis test settles the word (canonical posterior <= P_HINT or >= P_GREEN), its finding replaces the lahn
    flag: a practice hint naming the other reading's form, never red. Ambiguous evidence keeps the lahn flag."""
    from tajweed_eval.api_v1 import P_GREEN, P_HINT
    rows = {r["slot_id"]: r for r in verdicts.to_dict("records")}
    explained = set()
    for it in api["items"]:
        if "." not in str(it.get("rule")) or it.get("reason_code") != "lahn_jali":
            continue
        p = _f((rows.get(it.get("slot_id")) or {}).get("p_canonical"))
        if p is None or P_HINT < p < P_GREEN:
            continue
        hint = "likely_needs_correction" if p <= P_HINT else "likely_correct"
        it.update(decision="practice_hint", hint=hint, color=None, graded=False, reason_code="reading_variant")
        explained.add(int(it.get("word_index", -1)))
    if explained:
        api["integrity"] = [x for x in api.get("integrity", []) if int(x["word_index"]) not in explained]


def _state(it: dict) -> str:
    d = it.get("decision")
    if d == "needs_correction":
        return "needs_correction"
    if d == "correct":
        return "correct"
    if d == "practice_hint":
        return "likely_correct" if it.get("hint") == "likely_correct" else "likely_needs_correction"
    return "uncertain" if d == "uncertain" else "not_assessed"


def _explain(api: dict, a, shown) -> dict:
    """Items with rule names, tips, expected vs recited, timestamps and letter ranges; words with timing / GoP; the
    ayah text as per-word segments for highlighting."""
    from tajweed_eval.service.feedback_ar import madd_estimate
    rows = {r["slot_id"]: r for r in a.verdicts.to_dict("records")}
    U = shown.units
    items = []
    for idx, it in enumerate(api["items"]):
        r = rows.get(it.get("slot_id"), {})
        h = ahkam.hukm(it.get("rule"))
        w = int(it.get("word_index", -1))
        u0, u1 = _int(r.get("unit0")), _int(r.get("unit1"))
        chars = None
        if u0 is not None and u1 is not None and 0 <= w < len(shown.words) and u1 <= len(U) and u0 < u1:
            ws = shown.tokens.word_char_spans[w][0]
            chars = [U[u0].char_span[0] - ws, U[u1 - 1].char_span[1] - ws]
        state = _state(it)
        items.append({**it, "index": idx, "state": state, "rule_name_en": h["name_en"], "rule_name_ar": h["name_ar"],
                      "category": h["category"], "category_ar": h["category_ar"], "category_en": h["category_en"],
                      "tip_ar": h["tip_ar"], "tip_en": h["tip_en"], "desc_ar": h["desc_ar"], "desc_en": h["desc_en"],
                      "expected_ar": ahkam.expected_text(r, "ar"), "expected_en": ahkam.expected_text(r, "en"),
                      "recited_ar": ahkam.recited_text(r, "ar", madd_estimate),
                      "recited_en": ahkam.recited_text(r, "en", madd_estimate),
                      "t_start": _f(r.get("t_start")), "t_end": _f(r.get("t_end")), "chars": chars,
                      "allowed": _allowed(r) if it.get("measure") == "duration" else None,
                      "note": r.get("note") if isinstance(r.get("note"), str) else ""})
    try:
        words_meta = {int(x["word"]): x for x in json.loads(a.clip.get("words") or "[]")}
    except (TypeError, ValueError):
        words_meta = {}
    lahn = {int(x["word_index"]): x for x in api.get("integrity", [])}
    words, text = [], []
    for w, word in enumerate(shown.words):
        mine = [i for i in items if i["word_index"] == w]
        meta = words_meta.get(w, {})
        worst = max((SEVERITY.get(i["state"], 0) for i in mine), default=0)
        if w in lahn:
            worst = max(worst, SEVERITY["lahn"])
        words.append({"index": w, "text": word, "t_start": meta.get("t_start"), "t_end": meta.get("t_end"),
                      # the API's integrity list is the authority (a reading variant may have cleared a flag)
                      "gop_score": meta.get("gop_score"), "integrity": "lahn_jali" if w in lahn else
                      ("ok" if meta.get("integrity") == "lahn_jali" else meta.get("integrity") or ""),
                      "letter_conf": meta.get("letter_conf"),
                      "severity": worst, "items": [i["index"] for i in mine],
                      "lahn": lahn[w] if w in lahn else None})
        text.append({"index": w, "segments": _segments(word, mine)})
    return {"items": items, "words": words, "text": text}


def _segments(word: str, items: list[dict]) -> list[dict]:
    """Split a word at the letter ranges of its flagged items; each segment carries the worst state over it."""
    marks = [(i["chars"][0], i["chars"][1], i) for i in items if i.get("chars") and i["state"] not in ("correct",
             "likely_correct", "not_assessed")]
    cuts = sorted({0, len(word), *(max(0, min(len(word), a)) for a, _, _ in marks),
                   *(max(0, min(len(word), b)) for _, b, _ in marks)})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        over = [i for s, e, i in marks if s < b and e > a]
        if over:
            top = max(over, key=lambda i: SEVERITY.get(i["state"], 0))
            out.append({"text": word[a:b], "state": top["state"], "items": [i["index"] for i in over]})
        else:
            out.append({"text": word[a:b], "state": None, "items": []})
    return out


def _metrics(items: list[dict], words: list[dict], det: Detection | None, chosen: str) -> dict:
    ok = sum(i["state"] in ("correct", "likely_correct") for i in items)
    bad = sum(i["state"] in ("needs_correction", "likely_needs_correction") for i in items)
    gops = [w["gop_score"] for w in words if w.get("gop_score") is not None]
    good_words = [w for w in words if w.get("gop_score") is not None]
    acc = [w for w in good_words if w["gop_score"] >= 50 and w.get("integrity") != "lahn_jali"]
    conf = None
    if det is not None and det.distinguishable:
        conf = det.posterior.get(chosen)
    return {
        "overall_accuracy": round(100.0 * len(acc) / len(good_words), 1) if good_words else None,
        "tajweed_compliance": round(100.0 * ok / (ok + bad), 1) if ok + bad else None,
        "gop_score": round(float(np.mean(gops)), 1) if gops else None,
        "qiraah_match_confidence": None if conf is None else round(100.0 * conf, 1),
        "items_total": len(items), "items_ok": ok, "items_flagged": bad,
        "items_needs_correction": sum(i["state"] == "needs_correction" for i in items),
        "words_total": len(words), "words_letter_errors": sum(w.get("integrity") == "lahn_jali" for w in words),
        "definitions": {
            "overall_accuracy": "words whose GoP score is >= 50 and with no letter error, over words measured",
            "tajweed_compliance": "items correct or likely correct, over items with a determination",
            "gop_score": "mean word Goodness of Pronunciation, 0-100 (uncalibrated)",
            "qiraah_match_confidence": "posterior of the reading used, among the readings that differ on this ayah"},
    }


def _reading_info(spec) -> dict:
    return {"name": spec.name, "riwayah": spec.riwayah, "tariq": spec.tariq, "qari": spec.qari, "rawi": spec.rawi,
            "maturity": spec.maturity, "notes": spec.notes}


def _allowed(r: dict) -> list[float] | None:
    try:
        v = json.loads(r.get("allowed") or "[]")
        out = [float(x) for x in v if not isinstance(x, bool)]
    except (TypeError, ValueError):
        return None
    return out or None


def _int(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return int(x) if math.isfinite(x) else None


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if math.isfinite(x) else None


def _finite(x) -> bool:
    return _f(x) is not None


__all__ = ["AUTO", "Engine", "EngineError", "HAFS", "READINGS", "SHUBA", "WARSH", "ayah_count", "benchmark",
           "canonical", "condition", "display_reference", "hafs_for_warsh", "surahs", "warsh_for_hafs"]
