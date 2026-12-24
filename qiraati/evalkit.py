"""Evaluation manifest builder and evaluator, on real expert recitations (never synthesised speech).

    qiraati eval build --out runs/eval          -> runs/eval/manifest.json (+ audio/, internal_research_only)
    qiraati eval run --manifest runs/eval/manifest.json  -> runs/eval/eval_summary.json (+ eval_cases.jsonl)

Cases (every one built from a real reciter clip of EveryAyah, see qiraati.reference):

  clean          a reciter's own reading, assessed in that reading: nothing should be flagged
  detect         the same clip with reading=auto: the detected reading must be the reciter's (only where the
                 readings are pronounced differently on that ayah)
  wrong_ayah     the clip assessed as the next ayah: must be reported as an ayah mismatch
  cross_reading  a clip assessed in a reading it is NOT (Hafs audio graded as Shu'bah on a farsh ayah such as 48:10
                 عَلَيْهُ / عَلَيْهِ, Warsh audio graded as Hafs): the differing word must be flagged
  word_drop      one word cut out of the clip                   -> that word flagged
  word_swap      one word's audio replaced by another word's    -> that word flagged (a letter-substitution proxy)
  madd_short     a long madd (4-6 harakat) cut to ~1 harakah    -> that madd flagged
  madd_long      a natural madd (2) held to ~6 harakat          -> that madd flagged
  pause_mid      0.8 s of silence inside a word (a broken word / bad waqf) -> that word flagged

Edits are made at times from aligning the clean clip, with 10 ms cross-fades; neighbours of an edited word are
excluded from the negatives (alignment bleed). Faults an edit cannot honestly produce - خِ read as قِ, a light lam
of the Name, a dropped ghunnah, a missing qalqalah - need recordings of a reader making them: they are listed in the
manifest as `needs_recording` (with the ayah and word to record), reported as coverage gaps, never faked.

Public audio is `internal_research_only` (no consent from the reciters): manifests and clips stay in runs/ (git
ignored) and are never redistributed. Warsh ayat with no single Hafs-grid file (e.g. 55:63) are recorded as such and
skipped, never crash the build."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import reference as R

log = logging.getLogger("qiraati.evalkit")
SR = 16000
XF = int(0.010 * SR)                 # cross-fade

HAFS, WARSH, SHUBA = "hafs_shatibiyya", "warsh_azraq", "shuba_shatibiyya"

# (reading, sura, aya): short ayat across rule families, for the default plan. Warsh keys are Madani-numbered.
DEFAULT_PLAN = {
    "clean": [(HAFS, 112, 1), (HAFS, 112, 2), (HAFS, 112, 3), (HAFS, 112, 4), (HAFS, 1, 2), (HAFS, 1, 4),
              (HAFS, 1, 7), (HAFS, 108, 1), (HAFS, 97, 1), (HAFS, 103, 3),
              (WARSH, 112, 1), (WARSH, 112, 3), (WARSH, 108, 1), (WARSH, 2, 3), (WARSH, 1, 6), (WARSH, 103, 3),
              (WARSH, 55, 63)],                     # 55:63: no single Hafs-grid file -> recorded and skipped
    # Shu'bah clean: Hafs audio on ayat Shu'bah pronounces identically, word for word (checked at build time)
    "shuba_identical": [(112, 1), (112, 2), (112, 4), (1, 2), (108, 1)],
    # cross-reading: (audio reading, sura, aya, assessed as)
    "cross": [(HAFS, 48, 10, SHUBA), (HAFS, 18, 63, SHUBA), (WARSH, 2, 3, HAFS), (WARSH, 112, 1, HAFS)],
    "hafs_extra_reciters": [(112, 1), (112, 2), (1, 2), (108, 1)],
}
# faults that need a reader's own recording: (rule, sura, aya, word index, what to record)
NEEDS_RECORDING = [
    ("letter_kha_qaf", 1, 7, None, "read a خِ / خ as ق (e.g. خَلْقِ -> قَلْقِ) in an ayah with خ; record 10+ readers"),
    ("lam_of_allah", 112, 2, 0, "read the lam of ٱللَّهُ light (tarqiq) after a damma / fatha, where it must be heavy"),
    ("ghunnah", 108, 1, 0, "drop the ghunnah of the noon mushaddadah in إِنَّآ (2 harakat of nasalisation)"),
    ("qalqalah", 112, 1, 3, "read the dal of أَحَدٌ at a pause without qalqalah (no rebound)"),
    ("waqf_bad_start", 2, 255, None, "stop mid-phrase and restart from a place that changes the meaning (waqf qabih)"),
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------- audio edits

def _xf_join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = min(XF, len(a), len(b))
    if n == 0:
        return np.concatenate([a, b])
    r = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:] * (1 - r) + b[:n] * r, b[n:]]).astype(np.float32)


def _i(t: float) -> int:
    return int(round(t * SR))


def cut(w: np.ndarray, t0: float, t1: float) -> np.ndarray:
    return _xf_join(w[:_i(t0)], w[_i(t1):])


def replace(w: np.ndarray, t0: float, t1: float, seg: np.ndarray) -> np.ndarray:
    return _xf_join(_xf_join(w[:_i(t0)], seg), w[_i(t1):])


def insert_silence(w: np.ndarray, t: float, dur: float) -> np.ndarray:
    return _xf_join(_xf_join(w[:_i(t)], np.zeros(_i(dur), np.float32)), w[_i(t):])


def shorten(w: np.ndarray, t0: float, t1: float, keep_s: float) -> np.ndarray:
    """Keep keep_s of the span [t0, t1]: its first and last halves, the middle removed."""
    half = keep_s / 2
    return _xf_join(w[:_i(t0 + half)], w[_i(t1 - half):])


def lengthen(w: np.ndarray, t0: float, t1: float, add_s: float) -> np.ndarray:
    """Hold the vowel in [t0, t1] add_s longer by repeating a 40 ms grain from its steady middle (cross-faded)."""
    mid = (t0 + t1) / 2
    g = w[_i(mid - 0.02):_i(mid + 0.02)]
    if len(g) < 2 * XF:
        raise ValueError("span too short to lengthen")
    held = g
    while len(held) < _i(add_s):
        held = _xf_join(held, g)
    return _xf_join(_xf_join(w[:_i(mid)], held[:_i(add_s)]), w[_i(mid):])


def write_wav(path: Path, w: np.ndarray) -> Path:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".wav.tmp")
    os.close(fd)
    try:
        sf.write(tmp, np.clip(w, -1, 1), SR, subtype="PCM_16", format="WAV")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load(path: Path) -> np.ndarray:
    from tajweed_eval.runner.stage2 import load_wave
    return load_wave({"bytes": None, "path": str(path)})


# ---------------------------------------------------------------------------------------------- manifest builder

def _case(cid, kind, reading, sura, aya, audio, rec, **kw) -> dict:
    return {"id": cid, "kind": kind, "reading": reading, "sura": sura, "aya": aya, "audio": audio,
            "reciter": rec.key if rec else None, "provenance": "everyayah", "license_status": "internal_research_only",
            "consent_id": "", **kw}


def _faults(engine, w: np.ndarray, reading, s, a, rec, out: Path, stem: str) -> tuple[list[dict], list[str]]:
    """Edited copies of one clean clip, from its alignment. Returns (cases, reasons a fault type was not made)."""
    res = engine.assess(w, s, a, reading, policy="practice")
    words = [x for x in res.get("words", []) if x.get("t_start") is not None and x.get("t_end") is not None]
    items = res.get("items", [])
    cases, skipped = [], []
    nw = len(res.get("words", []))
    if res.get("ayah_mismatch") or res.get("status") != "ok" or len(words) < 3:
        return [], [f"{stem}: clean clip did not align well enough to edit ({len(words)} timed words)"]
    mids = [x for x in words if 0 < x["index"] < nw - 1] or words
    tgt = max(mids, key=lambda x: x["t_end"] - x["t_start"])          # the longest middle word: clear edit
    k = tgt["index"]

    def add(kind, wave, target_words, **kw):
        rel = f"audio/{stem}_{kind}.wav"
        write_wav(out / rel, wave)
        cases.append(_case(f"{stem}_{kind}", kind, reading, s, a, rel, rec, target_words=target_words,
                           exclude_words=sorted({i for t in target_words for i in (t - 1, t + 1)} - set(target_words)),
                           expect="flag", source_clip=f"audio/{stem}.mp3", **kw))

    add("word_drop", cut(w, tgt["t_start"], tgt["t_end"]), [k], edit={"cut": [tgt["t_start"], tgt["t_end"]]})
    other = next((x for x in sorted(words, key=lambda x: -(x["t_end"] - x["t_start"]))
                  if x["index"] != k and x["text"] != tgt["text"] and abs(x["index"] - k) > 1), None)
    if other is not None:
        seg = w[_i(other["t_start"]):_i(other["t_end"])]
        add("word_swap", replace(w, tgt["t_start"], tgt["t_end"], seg), [k],
            edit={"replace": [tgt["t_start"], tgt["t_end"]], "with_word": other["index"]})
    else:
        skipped.append(f"{stem}: word_swap needs a second distinct word not adjacent to the target")
    add("pause_mid", insert_silence(w, (tgt["t_start"] + tgt["t_end"]) / 2, 0.8), [k],
        edit={"silence_at": round((tgt["t_start"] + tgt["t_end"]) / 2, 3), "dur": 0.8})

    madds = [i for i in items if i.get("measure") == "duration" and "madd" in str(i.get("rule"))
             and i.get("t_start") is not None
             and i.get("t_end") is not None and (i.get("t_end") - i.get("t_start")) > 0.12]

    def allowed(i):
        return [float(x) for x in (i.get("allowed") or [])]
    longm = [i for i in madds if min(allowed(i) or [0]) >= 4]
    natm = [i for i in madds if allowed(i) == [2.0]]
    if longm:
        m = max(longm, key=lambda i: i["t_end"] - i["t_start"])
        d = m["t_end"] - m["t_start"]
        per = d / max(min(allowed(m)), 1)
        add("madd_short", shorten(w, m["t_start"], m["t_end"], per), [int(m["word_index"])],
            target_slot=m.get("slot_id"), edit={"span": [m["t_start"], m["t_end"]], "keep_s": round(per, 3)})
    else:
        skipped.append(f"{stem}: no aligned long madd (4-6) to shorten")
    if natm:
        m = max(natm, key=lambda i: i["t_end"] - i["t_start"])
        d = m["t_end"] - m["t_start"]
        try:
            add("madd_long", lengthen(w, m["t_start"], m["t_end"], 2.0 * d), [int(m["word_index"])],
                target_slot=m.get("slot_id"), edit={"span": [m["t_start"], m["t_end"]], "add_s": round(2 * d, 3)})
        except ValueError as e:
            skipped.append(f"{stem}: madd_long: {e}")
    else:
        skipped.append(f"{stem}: no aligned natural madd to lengthen")
    return cases, skipped


def build_manifest(out: Path, plan: Path | None = None, engine=None, faults: bool = True) -> Path:
    """Download the reference clips, align them, write edited copies and manifest.json (atomic)."""
    from . import engine as E
    from .gate import write_atomic
    out = Path(out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    P = json.loads(Path(plan).read_text("utf-8")) if plan else DEFAULT_PLAN
    eng = engine or E.Engine(cache_dir=out / "cache_build")
    cases, skipped = [], []

    def clip(rec, reading, s, a):
        k = R.file_key(reading, s, a)
        if k is None:
            skipped.append({"reading": reading, "sura": s, "aya": a, "reciter": rec.key,
                            "status": "internal_research_only", "reason": "no single Hafs-grid file holds exactly this "
                            "ayah (Madani/Kufan split or merge); not evaluated"})
            return None, None
        src = R.fetch(rec, *k)
        stem = f"{rec.key}_{s:03d}{a:03d}"
        dst = out / "audio" / f"{stem}.mp3"
        if not dst.exists():
            shutil.copyfile(src, dst)
        return dst, stem

    def nxt(reading, s, a):
        try:
            n = E.ayah_count(reading, s)
        except E.EngineError:
            return None
        return (s, a + 1) if a < n else ((s, a - 1) if a > 1 else None)

    for reading, s, a in [tuple(x) for x in P["clean"]]:
        for rec in R.RECITERS[reading][:1] + (R.EVAL_HAFS if reading == HAFS and [s, a] in
                                              [list(x) for x in P.get("hafs_extra_reciters", [])] else ()):
            try:
                path, stem = clip(rec, reading, s, a)
            except OSError as e:
                skipped.append({"reading": reading, "sura": s, "aya": a, "reciter": rec.key, "reason": str(e)})
                continue
            if path is None:
                continue
            rel = f"audio/{path.name}"
            cases.append(_case(f"{stem}_clean", "clean", reading, s, a, rel, rec, expect="no_flag"))
            hs, ha = R.file_key(reading, s, a)               # auto reads sura / ayah on the Hafs (Kufan) grid
            cases.append(_case(f"{stem}_detect", "detect", "auto", hs, ha, rel, rec, expect_reading=reading,
                               base_reading=reading))
            w_ = nxt(reading, s, a)
            if w_:
                cases.append(_case(f"{stem}_wrong_ayah", "wrong_ayah", reading, w_[0], w_[1], rel, rec,
                                   expect="mismatch", true_ayah=[s, a]))
            if faults and rec in R.RECITERS[reading][:1]:
                try:
                    fc, sk = _faults(eng, load(path), reading, s, a, rec, out, stem)
                except Exception as e:                       # one bad clip must not stop the build
                    fc, sk = [], [f"{stem}: alignment failed: {type(e).__name__}: {e}"]
                cases += fc
                skipped += [{"reading": reading, "sura": s, "aya": a, "reciter": rec.key, "reason": x} for x in sk]

    husary = R.RECITERS[HAFS][0]
    for s, a in [tuple(x) for x in P.get("shuba_identical", [])]:
        same = R.word_match(SHUBA, HAFS, s, a)
        if not same or not all(same):
            skipped.append({"reading": SHUBA, "sura": s, "aya": a, "reason": "Hafs and Shu'bah differ on this ayah: "
                            "not a valid Shu'bah clean proxy"})
            continue
        path, stem = clip(husary, HAFS, s, a)
        cases.append(_case(f"{stem}_as_shuba_clean", "clean", SHUBA, s, a, f"audio/{path.name}", husary,
                           expect="no_flag", proxy="Hafs audio on an ayah Shu'bah pronounces identically"))

    for src_reading, s, a, as_reading in [tuple(x) for x in P.get("cross", [])]:
        rec = R.RECITERS[src_reading][0]
        try:
            path, stem = clip(rec, src_reading, s, a)
        except OSError as e:
            skipped.append({"reading": src_reading, "sura": s, "aya": a, "reason": str(e)})
            continue
        if path is None:
            continue
        ts, ta = (s, a)
        if as_reading != src_reading and WARSH in (as_reading, src_reading):
            k = R.file_key(src_reading, s, a) if src_reading == WARSH else E.warsh_for_hafs(s, a)
            if k is None:
                skipped.append({"reading": as_reading, "sura": s, "aya": a, "reason": "no exact ayah in the other "
                                "numbering"})
                continue
            ts, ta = k
        same = R.word_match(as_reading, src_reading, ts, ta) if WARSH not in (as_reading, src_reading) else None
        target = [i for i, ok in enumerate(same or []) if not ok]
        cases.append(_case(f"{stem}_as_{as_reading}", "cross_reading", as_reading, ts, ta, f"audio/{path.name}", rec,
                           expect="flag" if target else "flag_any", target_words=target, audio_reading=src_reading,
                           exclude_words=sorted({i for t in target for i in (t - 1, t + 1)} - set(target))))

    gaps = [{"id": f"needs_recording_{r}", "kind": "needs_recording", "rule": r, "sura": s, "aya": a,
             "word_index": wi, "instructions": txt, "status": "needs_recording"} for r, s, a, wi, txt in NEEDS_RECORDING]
    man = {"schema": "qiraati-eval-manifest-1", "created_utc": _now(), "source": "everyayah.com (real reciters)",
           "license_status": "internal_research_only", "never_tts": True, "cases": cases, "skipped": skipped,
           "needs_recording": gaps,
           "audio_sha256": {c["audio"]: _sha(out / c["audio"]) for c in cases}}
    return write_atomic(out / "manifest.json", man)


# ---------------------------------------------------------------------------------------------- evaluator

def _flagged(res: dict) -> set[int]:
    return {int(w["index"]) for w in res.get("words", []) if (w.get("severity") or 0) >= 3}


def _score(case: dict, res: dict) -> dict:
    """Per case: pass/fail and word-level confusion counts (positives = target words)."""
    flagged = _flagged(res)
    nwords = len(res.get("words", []))
    tgt = set(case.get("target_words") or [])
    excl = set(case.get("exclude_words") or [])
    neg = set(range(nwords)) - tgt - excl
    tp, fn = len(tgt & flagged), len(tgt - flagged)
    fp = len(neg & flagged)
    kind = case["kind"]
    if kind == "clean":
        ok = not flagged and not res.get("ayah_mismatch")
    elif kind == "detect":
        det = res.get("detection") or {}
        if not det.get("distinguishable"):
            ok = None                                        # readings identical here: not a detection test
        else:
            ok = res.get("reading_used") == case["expect_reading"]
    elif kind == "wrong_ayah":
        ok = bool(res.get("ayah_mismatch"))
    elif case.get("expect") == "flag_any":
        ok = bool(flagged)
    else:
        ok = bool(tgt) and tgt <= flagged
    counted = kind not in ("wrong_ayah", "detect")
    return {"pass": ok, "tp": tp if counted else 0, "fn": fn if counted else 0, "fp": fp if counted else 0,
            "tn": (len(neg) - fp) if counted else 0, "flagged": sorted(flagged),
            "red": sum(1 for i in res.get("items", []) if i.get("state") == "needs_correction"),
            "mismatch": bool(res.get("ayah_mismatch")), "reading_used": res.get("reading_used"),
            "accuracy": (res.get("metrics") or {}).get("overall_accuracy"),
            "total_ms": (res.get("timings_ms") or {}).get("total_ms")}


def _pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {k: None if v is None else round(v, 4) for k, v in (("precision", p), ("recall", r), ("f1", f))}


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        decided = [r for r in rs if r["score"]["pass"] is not None]
        tp, fp, fn, tn = (sum(r["score"][k] for r in rs) for k in ("tp", "fp", "fn", "tn"))
        lat = [r["score"]["total_ms"] for r in rs if r.get("error") is None]
        return {"n_cases": len(rs), "n_decided": len(decided), "n_errors": sum(r.get("error") is not None for r in rs),
                "case_accuracy": round(sum(bool(r["score"]["pass"]) for r in decided) / len(decided), 4)
                if decided else None,
                "word_tp": tp, "word_fp": fp, "word_fn": fn, "word_tn": tn, **_prf(tp, fp, fn),
                "false_flag_rate_clean_words": round(fp / (fp + tn), 4) if fp + tn else None,
                "latency_ms_p50": _pct(lat, 0.5), "latency_ms_p95": _pct(lat, 0.95),
                "red_findings": sum(r["score"]["red"] for r in rs),
                "by_kind": {k: {"n": len(v), "passed": sum(bool(x["score"]["pass"]) for x in v),
                                "undecided": sum(x["score"]["pass"] is None for x in v)}
                            for k in sorted({r["case"]["kind"] for r in rs})
                            for v in [[r for r in rs if r["case"]["kind"] == k]]}}
    per = {}
    for r in rows:
        key = r["case"].get("base_reading") or r["case"]["reading"]
        per.setdefault(key, []).append(r)
    return {"overall": agg(rows), "per_reading": {k: agg(v) for k, v in sorted(per.items())}}


def _concurrency_check(eng, man_dir: Path, cases: list[dict], seq: dict) -> dict:
    """Three cases at once on the shared engine, as the web server runs them, with an empty posterior cache (so every
    request runs the model): each result must equal its sequential result, and no temporary cache file may be left
    behind."""
    picks = [c for c in cases if c["kind"] in ("clean", "word_drop") and c["id"] in seq][:3]
    if len(picks) < 2:
        return {"ran": False, "reason": "fewer than 2 cases"}
    runner = eng.load_model()
    saved = runner.cache_dir
    runner.cache_dir = Path(tempfile.mkdtemp(prefix="conc_", dir=Path(saved).parent))
    try:
        got = _concurrent(eng, man_dir, picks)
    finally:
        fresh, runner.cache_dir = runner.cache_dir, saved
    same = {}
    for k, res in got.items():
        a = [(w["index"], w.get("severity"), w.get("gop_score")) for w in res["words"]]
        b = [(w["index"], w.get("severity"), w.get("gop_score")) for w in seq[k]["words"]]
        same[k] = a == b
    leftovers = [str(p) for p in Path(fresh).rglob("*.tmp")]
    written = len(list(Path(fresh).glob("*.npz")))
    return {"ran": True, "cases": list(got), "identical_to_sequential": same, "all_identical": all(same.values()),
            "cache_files_written": written, "tmp_files_left": leftovers, "cache_clean": not leftovers}


def _concurrent(eng, man_dir: Path, picks: list[dict]) -> dict:
    with cf.ThreadPoolExecutor(len(picks)) as ex:
        futs = {c["id"]: ex.submit(eng.assess, load(man_dir / c["audio"]), c["sura"], c["aya"], c["reading"],
                                   policy="practice") for c in picks}
        return {k: f.result() for k, f in futs.items()}


def run(manifest: Path, out: Path | None = None, backend: str | None = None, limit: int | None = None,
        concurrency: bool = True) -> Path:
    from . import engine as E
    from .gate import write_atomic
    manifest = Path(manifest)
    man = json.loads(manifest.read_text("utf-8"))
    man_dir = manifest.parent
    out = Path(out) if out else man_dir / "eval_summary.json"
    cases = man["cases"][:limit] if limit else man["cases"]
    run_dir = Path(tempfile.mkdtemp(prefix="qiraati_eval_"))     # fresh posterior cache: latencies are uncached

    def factory():
        return E.Engine(cache_dir=Path(tempfile.mkdtemp(prefix="cache_", dir=run_dir)), backend=backend)
    eng = factory()
    t_load = time.perf_counter()
    if eng.backend != "synthetic":
        eng.load_model()
        eng.warmup()
    load_s = round(time.perf_counter() - t_load, 1)
    rows, results = [], {}
    log_path = out.with_name("eval_cases.jsonl")
    with open(log_path, "w", encoding="utf-8") as lf:
        for n, c in enumerate(cases, 1):
            row = {"case": c, "error": None}
            t0 = time.perf_counter()
            try:
                w = load(man_dir / c["audio"])
                res = eng.assess(w, c["sura"], c["aya"], c["reading"], policy="practice")
                results[c["id"]] = res
                row["score"] = _score(c, res)
                row["audio_s"] = round(len(w) / SR, 2)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
                row["score"] = {"pass": False, "tp": 0, "fn": len(c.get("target_words") or []), "fp": 0, "tn": 0,
                                "red": 0, "total_ms": None}
            row["wall_ms"] = round(1000 * (time.perf_counter() - t0), 1)
            rows.append(row)
            lf.write(json.dumps({"id": c["id"], **row["score"], "error": row["error"], "wall_ms": row["wall_ms"],
                                 "audio_s": row.get("audio_s")}, ensure_ascii=False) + "\n")
            lf.flush()
            log.info("[%d/%d] %s pass=%s %.0f ms", n, len(cases), c["id"], row["score"]["pass"], row["wall_ms"])
    summary = summarize(rows)
    rtf = [r["score"]["total_ms"] / 1000 / r["audio_s"] for r in rows if r.get("audio_s") and r["score"].get("total_ms")]
    doc = {"schema": "qiraati-eval-summary-1", "created_utc": _now(), "manifest": str(manifest),
           "manifest_sha256": _sha(manifest), "backend": eng.backend, "device": eng.status().get("device"),
           "threads": os.environ.get("OMP_NUM_THREADS"), "model_load_s": load_s, "warmup_ms": eng.warmup_ms,
           "policy": "practice", "flag_definition": "word severity >= 3 (likely needs correction, red, or letter error)",
           **summary, "real_time_factor_p50": _pct(rtf, 0.5), "real_time_factor_p95": _pct(rtf, 0.95),
           "coverage_gaps": [{"rule": g["rule"], "status": g["status"], "instructions": g["instructions"]}
                             for g in man.get("needs_recording", [])],
           "skipped_in_manifest": man.get("skipped", []),
           "failures": [{"id": r["case"]["id"], "kind": r["case"]["kind"], "flagged": r["score"].get("flagged"),
                         "target": r["case"].get("target_words"), "error": r["error"]}
                        for r in rows if r["score"]["pass"] is False]}
    if concurrency and eng.backend != "synthetic":
        try:
            doc["concurrency_check"] = _concurrency_check(eng, man_dir, cases, results)
        except Exception as e:
            doc["concurrency_check"] = {"ran": False, "error": f"{type(e).__name__}: {e}"}
    write_atomic(out, doc)
    shutil.rmtree(run_dir, ignore_errors=True)
    return out


__all__ = ["DEFAULT_PLAN", "NEEDS_RECORDING", "build_manifest", "cut", "insert_silence", "lengthen", "replace", "run",
           "shorten", "summarize"]
