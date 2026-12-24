"""Stage 2 over a benchmark: passage choice, pauses, chunking, features for every slot, diagnostic tables.
Nothing here is calibrated: Stage 3 (judge/) does that."""
from __future__ import annotations

import re

import io
import json
import os
import tempfile
import traceback
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..acoustic import (Alignment, Posteriors, SpeakerSignal, assign_pauses, detect_pauses, estimate_tempo,
                        select_passage)
from ..acoustic.padding import SR
from ..acoustic.vocab import HARAKAT
from ..acoustic.tempo import VOWEL_TO_HARAKAH, light_syllable_intervals, short_vowel_intervals
from ..features import extract_features, span_in_layer
from ..acoustic.vocab import is_consonant
from ..rules import HAFS_SHATIBIYYA, Profile, group_overlaps, tag
from ..text import Reference, build_reference


@dataclass(frozen=True)
class Benchmark:
    """One ayah with labelled clips. slot_map: label -> (word, rule or rules, which occurrence in that word).
    checks: (label, label -> positive?, features to score). baselines: label -> (AUC, what it was measured on)."""
    name: str
    sura: int
    aya: int
    last: int
    slot_map: dict
    checks: tuple = ()
    baselines: dict = field(default_factory=dict)
    firsts: tuple | None = None                      # candidate starting words; default 0..last
    build: Callable | None = None                    # pause_after -> phonetized Reference (tests inject one)

    def reference(self, pause_after: tuple[int, ...] = ()) -> Reference:
        if self.build is not None:
            return self.build(pause_after)
        return build_reference(self.sura, self.aya, pause_after=pause_after, phonetize=True)


_MADD = ["ratio_bounded", "ratio_soft", "ratio_voiced"]
EXTENDED = True              # M1-M3: tag and measure the 19 extended rules (rows marked extended=True)
INTEGRITY = True             # M2: reading-integrity gate per word (lahn jali -> slots not judged)
WAQF_SCORING = True          # M1: score waqf vs wasl at permitted stops (acoustic likelihood + pause evidence)
QDAT_5_109 = Benchmark(
    name="qdat_bench 5:109", sura=5, aya=109, last=14,
    slot_map={
        "qalo_alif_len": (7, "madd_tabii", 0), "qalo_waw_len": (7, "madd_tabii", 1),
        "laa_alif_len": (8, "madd_tabii", 0), "separate_madd": (10, ("madd_monfasel", "madd_tabii"), 0),
        "noon_moshaddadah_len": (11, "noon_moshaddadah", 0), "noon_mokhfah_len": (12, "ikhfa", 0),
        "allam_alif_len": (13, "madd_tabii", 0), "madd_aared_len": (14, ("madd_aared", "madd_tabii"), 0),
        "qalqalah": (14, "qalqala_kubra", 0)},
    checks=(
        ("separate_madd", lambda y: y >= 5, _MADD + ["dll_len_5", "dll_len_6", "jp_len_5", "jp_len_6"]),
        ("madd_aared_len", lambda y: y >= 4, _MADD + ["dll_len_4", "dll_len_6", "jp_len_2"]),
        ("noon_moshaddadah_len", lambda y: y == 1, ["ghunna_frac", "run_ratio", "dll_ghunna_partial", "dll_no_ghunna"]),
        ("noon_mokhfah_len", lambda y: y == 2, ["ghunna_frac", "run_ratio", "dll_izhar"]),
        ("qalqalah", lambda y: y == 1, ["qal_frac", "burst_jump_db", "burst_peak_rel_noise_db", "release_ms",
                                        "release_periodic_ms", "dll_none", "dll_full_vowel", "jp_qalqala"])),
    baselines={"separate_madd": (0.934, "notebook: tempo ratio"), "madd_aared_len": (0.904, "notebook: dll4"),
               "noon_moshaddadah_len": (0.968, "notebook: dll"), "noon_mokhfah_len": (0.905, "notebook: dll"),
               "qalqalah": (0.972, "notebook: fused CV classifier, not one feature")})


# ---------------------------------------------------------------- audio and passages

def load_wave(a: dict) -> np.ndarray:
    """A datasets Audio(decode=False) dict ({"bytes": ..., "path": ...}) -> mono float32 at 16 kHz.

    soundfile first (from memory, then from a temporary file named with the upload's extension, which libsndfile
    needs for an MP3 that starts with padding); librosa (audioread / ffmpeg) last. The fallback used to write
    `bytes` into a NamedTemporaryFile and reopen it by name while still open, which fails on Windows (the file is
    locked), and crashed with a TypeError when only a path was given (bytes None)."""
    from scipy.signal import resample_poly
    b, path = a.get("bytes"), a.get("path")
    if b is None and not path:
        raise ValueError("audio dict has neither bytes nor path")
    import soundfile as sf

    def _from_file(read):
        if b is None:
            return read(path)
        fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(path or "x.wav")[1] or ".wav")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b)
            return read(tmp)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    try:
        w, sr = sf.read(io.BytesIO(b) if b is not None else path, dtype="float32", always_2d=False)
    except Exception:
        try:      # from a file, libsndfile can use the extension: an MP3 with leading padding has no sniffable header
            w, sr = _from_file(lambda p: sf.read(p, dtype="float32", always_2d=False))
        except Exception:
            import librosa
            w, sr = _from_file(lambda p: librosa.load(p, sr=None, mono=True))
    w = np.asarray(w, np.float32)
    w = w.mean(1) if w.ndim > 1 else w
    if not len(w):
        raise ValueError("audio has no samples")
    return (resample_poly(w, SR, sr) if sr != SR else w).astype(np.float32)


def candidate_layers(bench: Benchmark) -> dict:
    """(first, last) -> (Reference, PhoneticLayer) for every candidate starting word, each with its own ibtida."""
    out = {}
    for first in (bench.firsts if bench.firsts is not None else range(bench.last + 1)):
        ref = bench.reference((first - 1,) if first > 0 else ())
        out[(first, bench.last)] = (ref, _layer(ref, first, bench.last))
    return out


def _layer(ref: Reference, first: int, last: int):
    try:
        return next(l for l in ref.phonetic if l.first_word == first and l.last_word == last)
    except StopIteration:
        raise LookupError(f"no phonetic layer for words {first}-{last}: is quran-transcript installed?") from None


def slice_posteriors(post: Posteriors, f0: int, f1: int) -> Posteriors:
    spf = SR / post.fps; a, b = int(f0 * spf), int(f1 * spf)
    t0 = f0 / post.fps
    off = max(0.0, post.offset_s - t0)
    end = min(post.orig_end_s, f1 / post.fps) - t0
    return Posteriors({k: v[f0:f1] for k, v in post.heads.items()}, post.vocab, post.fps, off, max(0.0, end - off),
                      post.wave[a:b])


def word_ends(ref: Reference, layer, al: Alignment) -> dict:
    """Aligned end of each word's last consonant or madd. The final short vowel is skipped: in a wasl layer it is
    there, but a reader who stops drops it, and CTC then parks it after the pause."""
    out = {}
    for w in range(layer.first_word, layer.last_word + 1):
        sp = span_in_layer(ref, layer, ref.word_spans[w])
        if not sp:
            continue
        k = sp[1] - 1
        while k > sp[0] and layer.phonemes[k] in HARAKAT:
            k -= 1
        own = np.where(np.asarray(al.path) == 2 * k + 1)[0]       # the token's own frames, not the blank after it
        if len(own):
            out[w] = (own.max() + 1) / al.fps
    return out


def _jsonable(x):
    return x if isinstance(x, (bool, int, float, str)) or x is None else str(x)


def word_letter_conf(ref: Reference, layer, al: Alignment) -> dict:
    """Mean alignment confidence of each word's consonants: low means the letters heard are not the ones expected.
    An uncalibrated screen for letter errors (lahn jali) that the judge uses only to suppress downstream verdicts."""
    out = {}
    for w in range(layer.first_word, layer.last_word + 1):
        sp = span_in_layer(ref, layer, ref.word_spans[w])
        if sp:
            ks = [k for k in range(sp[0], sp[1]) if is_consonant(layer.phonemes[k])]
            if ks:
                out[w] = float(np.mean([al.confidence(k, k) for k in ks]))
    return out


def _cut_frame(pauses, t_end: float, fps: float) -> int:
    """Cut in the middle of the pause that starts nearest the word's aligned end."""
    t0, t1 = min(pauses, key=lambda p: abs(p[0] - t_end))
    return int(round((t0 + t1) / 2 * fps))


# ---------------------------------------------------------------- one clip

def process_clip(cid: str, post: Posteriors, layers: dict, bench: Benchmark,
                 profile: Profile = HAFS_SHATIBIYYA) -> tuple[list[dict], dict]:
    sel = select_passage(post.phonemes, post.vocab, {k: l.phonemes for k, (_, l) in layers.items()})
    first, last = sel[0].key
    ref, layer = layers[(first, last)]
    al = Alignment.fit(post.phonemes, layer.phonemes, post.vocab, post.fps)
    clip_tempo = estimate_tempo(al)                  # whole passage: short chunks borrow it as their prior
    sig = SpeakerSignal(post.wave)
    pauses = detect_pauses(sig)
    ends = word_ends(ref, layer, al)
    pause_after = tuple(p for p in (assign_pauses(pauses, ends) if pauses else ()) if first <= p < last)
    waqf = []
    if WAQF_SCORING and ref.riwayah == "hafs":        # M1: a permitted stop the pause detector missed, by likelihood
        # (the permitted stops and KNOWN_MARKS are keyed by Hafs sura:aya / word indices: never applied to another
        # riwayah's reference, whose numbering and words differ)
        try:
            from ..acoustic.waqf import score_stops
            from ..text.waqf import permitted_stops
            cands = [st for st in permitted_stops(ref.tokens, (ref.sura, ref.aya)) if st.word not in pause_after]
            waqf = score_stops(post, bench, first, last, layer, ends, sig, cands) if cands else []
            added = [d.word for d in waqf if d.decision == "waqf"]
            if added:
                pauses = pauses + [(ends[w] + 0.01, ends[w] + 0.02) for w in added if (ends[w] + 0.01, ends[w] + 0.02) not in pauses]
                pause_after = tuple(sorted(set(pause_after) | set(added)))
        except Exception as ex:                      # never lose a clip to the optional stop scorer
            waqf = [{"error": f"{type(ex).__name__}: {ex}"[:200]}]
    vi = short_vowel_intervals(al)
    clip = {"id": cid, "first_word": first, "last_word": last, "passage_ll": sel[0].ll,
            "passage_margin": sel[0].ll - sel[1].ll if len(sel) > 1 else np.nan,
            "n_pauses": len(pauses), "pause_after": json.dumps(list(pause_after)),
            "median_f0": sig.median_f0, "f0_lo": sig.f0_bounds[0], "f0_hi": sig.f0_bounds[1],
            "tempo_unit_s": clip_tempo.unit_s, "tempo_tier": clip_tempo.tier, "tempo_conf": clip_tempo.confidence,
            "n_light_syll": len(light_syllable_intervals(al)),
            "median_vowel_interval_s": float(np.median(vi)) if len(vi) else np.nan,
            "align_ll_per_frame": al.ll_per_frame,
            "waqf_decisions": json.dumps([d if isinstance(d, dict) else d.to_dict() for d in waqf], ensure_ascii=False,
                                         default=float)}
    if pause_after:                                  # rebuild with the reader's own stops; split the audio there
        ref = bench.reference(tuple(sorted({first - 1, *pause_after} - {-1})))
        cuts = [0] + [_cut_frame(pauses, ends[p], post.fps) for p in pause_after] + [post.n_frames]
        chunks = [v for v in ref.pause_variants if first <= v.first_word and v.last_word <= last]
        if len(chunks) != len(cuts) - 1:
            raise RuntimeError(f"{len(chunks)} chunks for {len(cuts) - 1} audio parts")
        parts = [(v, slice_posteriors(post, cuts[i], cuts[i + 1])) for i, v in enumerate(chunks)]
        frame0 = cuts[:-1]
    else:
        parts = [(next(v for v in ref.pause_variants if v.first_word == first and v.last_word == last), post)]
        frame0 = [0]
    prior = clip_tempo if clip_tempo.tier < 3 else None
    rows, flags = [], set()
    lahn, integ_err = [], []
    words = []
    for (v, p), f0 in zip(parts, frame0):
        part_start = len(rows)
        lay = _layer(ref, v.first_word, v.last_word)
        slots = tag(ref, v.first_word, v.last_word, v.stop, profile)
        groups = group_overlaps(ref, slots)
        recs, ctx = extract_features(ref, lay, slots, groups, p, session_prior=prior,
                                     sig=sig if p is post else None)       # same audio: analyse pitch once
        flags |= set(ctx.flags)
        by_id = {s.id: s for s in slots}
        group_of = {s.id: g.id for g in groups for s in g.slots}
        letters = word_letter_conf(ref, lay, ctx.alignment)
        integ = {}
        if INTEGRITY:
            try:
                from ..features.integrity import word_integrity
                integ = word_integrity(ref, lay, p, ctx.alignment)
            except Exception as ex:                  # never lose a clip to the gate; record why
                integ_err.append(f"{type(ex).__name__}: {ex}"[:200])
        if "truncated_end" in ctx.flags and lay.last_word in integ and integ[lay.last_word].status == "lahn_jali":
            integ[lay.last_word].status = "not_assessed"     # a cut ending explains the missing sounds
        for w, wi in integ.items():
            if wi.status == "lahn_jali":
                lahn.append({"word": int(w), "word_text": ref.words[w], "kind": wi.kind, "heard": wi.heard,
                             "expected": wi.expected, "dll": round(float(wi.dll), 2) if np.isfinite(wi.dll) else None,
                             "errors": wi.errors[:3]})
        core_by_unit = {}
        for r in recs:
            s = by_id[r.slot_id]
            if s.rule.value.startswith("qalqala"):
                core_by_unit[s.units[0]] = r.values
        for r in recs:
            s = by_id[r.slot_id]
            wi = integ.get(s.word)
            qf = set(r.quality_flags) | ({"lahn_jali"} if wi is not None and wi.status == "lahn_jali" else set())
            rows.append({"id": cid, "chunk": f"{v.first_word}-{v.last_word}", "slot_id": s.id, "word": s.word,
                         "word_text": ref.words[s.word], "rule": s.rule.value, "measure": s.measure.value,
                         "unit0": s.units[0], "unit1": s.units[1], "group_id": group_of.get(s.id, s.id),
                         "allowed": json.dumps(sorted(_jsonable(a) for a in s.allowed)) if s.allowed else "[]",
                         "expected": json.dumps(_jsonable(s.expected)), "at_pause": bool(s.at_pause),
                         "profile": profile.name, "quality_flags": ",".join(sorted(qf)),
                         "usable": not qf, "word_letter_conf": letters.get(s.word, np.nan),
                         "word_integrity": wi.status if wi is not None else "", "extended": False,
                         "chunk_align_ll_per_frame": ctx.alignment.ll_per_frame,
                         **{k: v for k, v in r.values.items() if not isinstance(v, (list, dict, tuple))}})
        if EXTENDED:
            rows += _extended_rows(cid, ref, v, lay, p, ctx, profile, integ, core_by_unit, letters)
        _add_times(rows[part_start:], ref, lay, ctx.alignment, f0, post)
        try:                                         # word timing + GoP: descriptive, never blocks a clip
            from ..acoustic.gop import word_report
            rep = word_report(ref, lay, ctx.alignment, p.phonemes, p.vocab, f0, post.fps, post.offset_s,
                              span_in_layer)
            for wr in rep:
                wi = integ.get(wr["word"])
                wr.update(integrity=wi.status if wi is not None else "",
                          letter_conf=_round(letters.get(wr["word"], np.nan)), chunk=f"{v.first_word}-{v.last_word}")
            words += rep
        except Exception as ex:                      # pragma: no cover - recorded, not raised
            integ_err.append(f"gop {type(ex).__name__}: {ex}"[:200])
    clip.update({"n_chunks": len(parts), "clip_flags": ",".join(sorted(flags)),
                 "lahn_jali": json.dumps(lahn, ensure_ascii=False), "n_lahn_jali_words": len(lahn),
                 "integrity_error": ";".join(integ_err),
                 "words": json.dumps(words, ensure_ascii=False),
                 "audio_duration_s": round(float(post.orig_dur_s), 3)})
    return rows, clip


def _round(x, n: int = 4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


def _add_times(rows: list[dict], ref: Reference, lay, al: Alignment, frame0: int, post: Posteriors) -> None:
    """t_start / t_end (seconds of the original recording) for each slot row of one chunk, from its own phoneme span
    in the chunk's forced alignment. NaN when the slot has no phoneme span (a fully deleted or unmapped unit)."""
    from ..acoustic.gop import span_times
    for r in rows:
        t = None
        try:
            sp = span_in_layer(ref, lay, (int(r["unit0"]), int(r["unit1"])))
            if sp and sp[1] > sp[0]:
                t = span_times(al, sp[0], sp[1] - 1, frame0, post.fps, post.offset_s)
        except Exception:                            # timing is metadata: a slot without it is still scored
            t = None
        r["t_start"] = round(t[0], 3) if t else np.nan
        r["t_end"] = round(t[1], 3) if t else np.nan


def _extended_rows(cid, ref, v, lay, p, ctx, profile, integ, core_by_unit, letters) -> list[dict]:
    """Rows for the 19 extended rules of one chunk (M1-M3). Their own group per slot: they never join the core
    overlap groups, so core rows are identical with or without them."""
    from ..features.extended import extended_features
    from ..features.quality import TRUNCATED_END, TRUNCATED_START
    from ..rules.extended import tag_extended
    from ..rules.types import Measure
    slots = tag_extended(ref, v.first_word, v.last_word, v.stop, profile)
    if not slots:
        return []
    try:
        vals = extended_features(ref, lay, slots, p, ctx.alignment, ctx.tempo, ctx.signal, core_by_unit)
    except Exception as ex:
        vals = {s.id: {"extended": True, "extended_error": f"{type(ex).__name__}: {ex}"[:200]} for s in slots}
    out = []
    for s in slots:
        wi = integ.get(s.word)
        qf = set()
        if wi is not None and wi.status == "lahn_jali":
            qf.add("lahn_jali")
        if s.measure == Measure.NONE:
            qf.add("not_audible")
        if TRUNCATED_END in ctx.flags and s.word == lay.last_word:
            qf.add(TRUNCATED_END)
        if TRUNCATED_START in ctx.flags and s.word == lay.first_word:
            qf.add(TRUNCATED_START)
        val = vals.get(s.id, {})
        if s.measure != Measure.NONE and not np.isfinite(val.get("p_canonical", np.nan)):
            qf.add("reference_mismatch" if s.measure == Measure.IDENTITY else "no_evidence")
        out.append({"id": cid, "chunk": f"{v.first_word}-{v.last_word}", "slot_id": s.id, "word": s.word,
                    "word_text": ref.words[s.word], "rule": s.rule.value, "measure": s.measure.value,
                    "unit0": s.units[0], "unit1": s.units[1], "group_id": s.id,
                    "allowed": json.dumps(sorted(_jsonable(a) for a in s.allowed)),
                    "expected": json.dumps(_jsonable(s.expected)), "at_pause": bool(s.at_pause),
                    "profile": profile.name, "quality_flags": ",".join(sorted(qf)), "usable": not qf,
                    "word_letter_conf": letters.get(s.word, np.nan), "note": s.note,
                    "word_integrity": wi.status if wi is not None else "",
                    "tempo_unit_s": ctx.tempo.unit_s, "tempo_tier": ctx.tempo.tier,
                    **{k: x for k, x in val.items() if not isinstance(x, (list, dict, tuple))}})
    return out


def run_clips(items: Iterable, get_posteriors: Callable, layers: dict, bench: Benchmark,
              limit: int = 0, progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """items: (clip_id, payload); get_posteriors(payload, i) -> Posteriors. A failing clip is recorded, not fatal."""
    rows, clips = [], []
    it = enumerate(items)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, total=limit or None)
        except ImportError:
            pass
    for i, (cid, payload) in it:
        if limit and i >= limit:
            break
        try:
            import time
            t0 = time.perf_counter(); post = get_posteriors(payload, i); t1 = time.perf_counter()
            rr, cc = process_clip(cid, post, layers, bench)
            t2 = time.perf_counter()
            rows += rr; clips.append({**cc, "error": "", "model_ms": round(1000 * (t1 - t0), 1),
                                      "features_ms": round(1000 * (t2 - t1), 1)})
        except Exception as e:                       # keep going; the diagnostics count and show errors
            clips.append({"id": cid, "error": f"{type(e).__name__}: {e}",
                          "traceback": traceback.format_exc(limit=-3)})
    return pd.DataFrame(rows), pd.DataFrame(clips)


# ---------------------------------------------------------------- tables

def wide_table(long: pd.DataFrame, meta: pd.DataFrame, clips: pd.DataFrame, bench: Benchmark) -> pd.DataFrame:
    """One row per clip: labels from `meta`, then label__feature columns for the slot each label names."""
    rows = []
    for cid, g in (long.groupby("id") if len(long) else []):
        row = {"id": cid}
        for label, (w, rule, occ) in bench.slot_map.items():
            rules = rule if isinstance(rule, tuple) else (rule,)
            m = g[(g.word == w) & (g.rule.isin(rules))].sort_values("unit0")
            if len(m) > occ:
                for k, v in m.iloc[occ].items():
                    if k not in ("id", "slot_id", "word", "unit0"):
                        row[f"{label}__{k}"] = v
        rows.append(row)
    out = meta.merge(pd.DataFrame(rows, columns=["id"] if not rows else None), on="id", how="left")
    return out.merge(clips, on="id", how="left")


def _auc(y: np.ndarray, x: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half (no sklearn needed)."""
    from scipy.stats import rankdata
    r = rankdata(x); n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _flag_counts(s: pd.Series) -> dict:
    c = s.fillna("").astype(str).str.split(",").explode()
    return c[c != ""].value_counts().to_dict()


def diagnostic_tables(long: pd.DataFrame, clips: pd.DataFrame, wide: pd.DataFrame, bench: Benchmark) -> dict:
    T = {}
    ok = clips[clips.get("error", pd.Series("", index=clips.index)).fillna("") == ""]
    err = clips[clips.get("error", pd.Series("", index=clips.index)).fillna("") != ""]
    T["overview"] = pd.DataFrame([{
        "benchmark": bench.name, "clips": len(clips), "errors": len(err), "slots": len(long),
        "usable_share": round(float(long.usable.mean()), 3) if len(long) else np.nan,
        "median_passage_margin": round(float(ok.passage_margin.median()), 2) if len(ok) else np.nan,
        "clips_with_pauses": int((ok.n_pauses > 0).sum()) if len(ok) else 0,
        "clips_split": int((ok.n_chunks > 1).sum()) if len(ok) else 0}])
    if len(err):
        T["errors"] = err.groupby("error").id.agg(["count", "first"]).reset_index()
    if not len(ok):
        return T
    if "features_ms" in ok:
        T["latency_ms"] = pd.DataFrame([{"model_median": ok.model_ms.median(), "model_p95": ok.model_ms.quantile(.95),
                                         "features_median": ok.features_ms.median(),
                                         "features_p95": ok.features_ms.quantile(.95),
                                         "note": "model_ms is ~0 for clips served from the cache"}]).round(1)
    T["passage"] = ok.groupby(["first_word", "last_word"]).size().rename("clips").reset_index()
    T["tempo"] = ok.groupby("tempo_tier").agg(clips=("id", "size"), unit_mean=("tempo_unit_s", "mean"),
                                              unit_min=("tempo_unit_s", "min"), unit_max=("tempo_unit_s", "max"),
                                              conf_median=("tempo_conf", "median")).round(3).reset_index()
    t1 = ok[ok.tempo_tier == 1]
    scale = (t1.tempo_unit_s / t1.median_vowel_interval_s).replace([np.inf, -np.inf], np.nan).dropna()
    T["tier2_scale"] = pd.DataFrame([{"fitted_on_tier1_clips": len(scale),
                                      "median_unit_over_vowel": round(float(scale.median()), 3) if len(scale) else np.nan,
                                      "iqr": round(float(scale.quantile(.75) - scale.quantile(.25)), 3) if len(scale) else np.nan,
                                      "current_VOWEL_TO_HARAKAH": VOWEL_TO_HARAKAH}])
    f = wide[wide.id.isin(ok.id)].copy()
    f["group"] = np.where(f.age < 12, "child (<12)", "adult") if "age" in f else "all"
    T["f0"] = f.groupby("group").median_f0.agg(["size", "median", "min", "max"]).round(1).reset_index()
    T["clip_flags"] = pd.Series(_flag_counts(ok.clip_flags), dtype=int).rename("clips").rename_axis("flag").reset_index()
    rule_rows = []
    for rule, g in long.groupby("rule"):
        rule_rows.append({"rule": rule, "slots": len(g), "usable": round(float(g.usable.mean()), 3),
                          **{f"flag:{k}": v for k, v in _flag_counts(g["quality_flags"]).items()}})
    T["slots_by_rule"] = pd.DataFrame(rule_rows).fillna(0)
    auc_rows = []
    for label, pos, feats in bench.checks:
        if label not in wide or f"{label}__usable" not in wide:
            continue
        use = wide[f"{label}__usable"].astype("boolean").fillna(False).astype(bool)
        y_all = pos(wide.loc[use, label]).astype(int)
        for feat in feats:
            col = f"{label}__{feat}"
            if col not in wide:
                continue
            x = pd.to_numeric(wide.loc[use, col], errors="coerce")
            m = x.notna() & np.isfinite(x)
            y = y_all[m].to_numpy()
            if m.sum() > 10 and 0 < y.sum() < len(y):
                a = _auc(y, x[m].to_numpy())
                auc_rows.append({"label": label, "feature": feat, "n": int(m.sum()), "pos": int(y.sum()),
                                 "auc": round(a, 3), "auc_oriented": round(max(a, 1 - a), 3)})
    T["quick_auc"] = pd.DataFrame(auc_rows, columns=["label", "feature", "n", "pos", "auc", "auc_oriented"])
    if len(auc_rows):
        best = T["quick_auc"].sort_values("auc_oriented").groupby("label").tail(1).set_index("label")
        T["best_vs_baseline"] = pd.DataFrame([{
            "label": l, "best_feature": best.feature.get(l), "best_auc_oriented": best.auc_oriented.get(l),
            "baseline_auc": bench.baselines.get(l, (np.nan, ""))[0], "baseline": bench.baselines.get(l, (np.nan, ""))[1],
            "usable_clips": int(wide[f"{l}__usable"].astype("boolean").fillna(False).sum()) if f"{l}__usable" in wide else 0,
            "clips": len(wide)} for l in [c[0] for c in bench.checks] if l in best.index])
    return T


def diagnostics_text(tables: dict) -> str:
    """Plain text of every table: paste this back before Stage 3."""
    out = []
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.max_colwidth", 60):
        for name, df in tables.items():
            out.append(f"== {name} ==\n{df.to_string(index=False)}\n")
    out.append("AUCs are uncalibrated and single-feature; auc_oriented picks the direction on the same data, so it is"
               " optimistic. Usable slots only.")
    return "\n".join(out)


# ---------------------------------------------------------------- qdat_bench on the real model (Colab, GPU)

READER_ID = re.compile(r"^(s\d+)_\d+$")       # qdat original ids are '<reader>_<take>', e.g. s19_5


def reader_ids(meta: pd.DataFrame) -> tuple[pd.Series, str]:
    """(reader of each qdat_bench clip, where it came from). qdat_bench's own `original_id` is the original qdat id,
    '<reader>_<take>' (s0_1 = reader s0, take 1), so the reader needs no second download. Clips whose original id
    does not parse keep their clip id ('clip:<id>'), and the source then says how many did."""
    clip = "clip:" + meta["id"].astype(str)
    if "original_id" not in meta:
        return clip, "clip_id (no original_id column)"
    m = meta["original_id"].astype(str).str.extract(READER_ID)[0]
    bad = int(m.isna().sum())
    return m.fillna(clip), "original_id" if bad == 0 else f"original_id ({bad} of {len(meta)} unparsed: clip ids)"


def qdat_speakers(meta: pd.DataFrame, original: pd.DataFrame | None = None) -> pd.Series:
    """Reader of each clip (see reader_ids). `original` is accepted for compatibility and no longer needed: an earlier
    version looked for a `file_name` column in obadx/qdat, which that dataset does not have, so every run silently
    fell back to clip ids."""
    import logging
    spk, source = reader_ids(meta)
    log = logging.getLogger("tajweed_eval.qdat")
    if source == "original_id":
        log.info("reader ids from original_id: %d readers, %d clips", spk.nunique(), len(spk))
    else:
        log.warning("reader ids: %s", source)
    return spk


def with_readers(meta: pd.DataFrame) -> pd.DataFrame:
    """meta with `speaker` and `speaker_source` set from original_id; idempotent, so Stage 2 tables written by an
    older version (speaker = clip id) get real readers too."""
    spk, source = reader_ids(meta)
    if source.startswith("clip_id"):
        return meta if "speaker" in meta else meta.assign(speaker=meta["id"].astype(str), speaker_source=source)
    return meta.assign(speaker=spk, speaker_source=source)


def load_qdat(split: str = "train"):
    """(dataset with undecoded audio, label table with `speaker` (the qdat reader) and `speaker_source`)."""
    from datasets import Audio, load_dataset
    ds = load_dataset("obadx/qdat_bench", split=split).cast_column("audio", Audio(decode=False))
    meta = ds.remove_columns(["audio"]).to_pandas()
    meta = with_readers(meta)
    qdat_speakers(meta)                                  # logs the reader count, or why there are none
    return ds, meta


def qdat_posteriors(runner, layers: dict, bench: Benchmark = QDAT_5_109, model_first: int = 7) -> Callable:
    """audio dict, index -> Posteriors. The reference passed to the model only feeds its sifa input; the phoneme
    head ignores it, so one reference (words model_first..last) serves every clip."""
    from quran_transcript import quran_phonetizer  # type: ignore
    from ..text.reference import default_moshaf
    _, lay = layers[(model_first, bench.last)]
    model_ref = quran_phonetizer(lay.text, default_moshaf(), remove_spaces=True)
    return lambda audio, i: runner.run(load_wave(audio), model_ref, seed=i)


def run_qdat(out_dir: str = "stage2_out", limit: int = 0, cache_dir: str = "stage2_cache",
             bench: Benchmark = QDAT_5_109, model_first: int = 7, runner=None, device: str | None = None) -> dict:
    """The whole Stage 2 run. Writes stage2_long.csv, stage2_clips.csv, stage2_meta.csv (labels), stage2_wide.csv,
    stage2_diagnostics.txt. runner: a ModelRunner to reuse (else one is built on `device`, default cuda if usable)."""
    from pathlib import Path
    from ..acoustic import ModelRunner
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ds, meta = load_qdat()
    layers = candidate_layers(bench)
    get = qdat_posteriors(runner or ModelRunner(cache_dir, device=device), layers, bench, model_first)
    long, clips = run_clips(((r["id"], r["audio"]) for r in ds), get, layers, bench, limit=limit or len(ds))
    meta = meta[meta.id.isin(clips.id)]
    wide = wide_table(long, meta, clips, bench)
    tables = diagnostic_tables(long, clips, wide, bench)
    text = diagnostics_text(tables)
    long.to_csv(out / "stage2_long.csv", index=False); clips.to_csv(out / "stage2_clips.csv", index=False)
    meta.to_csv(out / "stage2_meta.csv", index=False)
    wide.to_csv(out / "stage2_wide.csv", index=False)
    (out / "stage2_diagnostics.txt").write_text(text, encoding="utf-8")
    return {"long": long, "clips": clips, "meta": meta, "wide": wide, "tables": tables, "text": text, "layers": layers}
