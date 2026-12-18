"""Step 3: how well does an acoustic backend align Warsh audio? Per clip: frames vs the CTC minimum
(alignment_guard), alignment likelihood, word boundaries (against gold boundaries when given), madd durations in
harakat, and the tempo tier; summarised per cohort (age_group x tempo_tier, never pooled) with bootstrap intervals
over readers. Writes runs/warsh_azraq/<UTC>-<commit>/ (bench_clips.csv, bench_madd.csv, bench_summary.csv,
decision.md / decision.json, MANIFEST.json). Benchmark only: nothing is calibrated, no rule changes status.

Colab (frozen quran-muaalem; public audio is internal research only):
    !python scripts/colab_warsh_alignment_bench.py --manifest examples/warsh_calibration/alignment_bench_everyayah.csv \
        --backend muaalem --ref-strategy hafs_ayah --compare-ref --numbering-check
    # with hand-marked boundaries (recording_id, word_index, t_end_s): add --gold gold_boundaries.csv

Local / CI dry run (synthetic adults, children and one reader too fast to align; synthetic "gold"):
    python scripts/colab_warsh_alignment_bench.py --synthetic

Bench manifest columns: recording_id, speaker_id, ayah_key (Warsh, Madani), audio_path (file or URL), age_group,
provenance, license_status, optional kufan_file_key (for audio numbered on the Hafs grid, e.g. EveryAyah).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.backends import SyntheticBackend, alignment_guard  # noqa: E402
from qiraati.readings.warsh_azraq import calibration_plan as CP  # noqa: E402
from qiraati.readings.warsh_azraq import text as wt  # noqa: E402

BENCH_COLUMNS = ("recording_id", "speaker_id", "ayah_key", "audio_path", "age_group", "provenance", "license_status")
TIER_A = set(CP.TIERS["A"]["rules"])
SYNTH_AYAT = ("23:1", "2:5")
SYNTH_COHORTS = (  # (speaker, age_group, f0, frames per token)
    ("syn_adult_1", "adult", 120.0, 4.0), ("syn_adult_2", "adult", 150.0, 4.0), ("syn_adult_3", "adult", 180.0, 5.0),
    ("syn_child_1", "child", 280.0, 3.0), ("syn_child_2", "child", 300.0, 3.0),
    ("syn_fast_1", "adult", 140.0, 1.0))                                        # too fast: must be rejected


def validate_bench(df: pd.DataFrame) -> list[str]:
    import re
    problems = [f"missing column {c!r}" for c in BENCH_COLUMNS if c not in df.columns]
    if problems:
        return problems
    m = df.fillna("").astype(str)
    if (m["speaker_id"] == m["recording_id"]).any():
        problems.append("a speaker_id equals its recording_id: speakers are readers, not clips")
    if any(not re.fullmatch(CP._SPEAKER, s) for s in m["speaker_id"]):
        problems.append("speaker_id must be a pseudonymous code")
    if not set(m["age_group"]) <= CP.AGE_GROUPS:
        problems.append("age_group must be adult / child")
    public = m["provenance"] != "own_recording"
    if (public & (m["license_status"] != "internal_research_only")).any():
        problems.append("public audio is internal_research_only until rights holders agree")
    known = set(f"{s}:{a}" for s, a in wt.ayat())
    problems += [f"{k} is not a Warsh (Madani) ayah" for k in m["ayah_key"] if k not in known]
    return problems


def numbering_report(df: pd.DataFrame) -> list[dict]:
    """Every row whose file numbering does not hold exactly its Warsh ayah (Kufan vs Madani divergence)."""
    nmap = CP.numbering_map()
    out = []
    for r in df.fillna("").itertuples(index=False):
        kf = getattr(r, "kufan_file_key", "") or ""
        if r.provenance == "everyayah" and not kf:
            out.append({"recording_id": r.recording_id, "problem": "EveryAyah file without kufan_file_key"})
            continue
        why = CP.numbering_check(r.ayah_key, kf or None, nmap) if kf else None
        if why:
            out.append({"recording_id": r.recording_id, "problem": why})
    return out


def load_audio(path: str, cache: Path) -> np.ndarray:
    """16 kHz mono float32 from a local file or an URL (downloaded once into `cache`)."""
    if path.startswith(("http://", "https://")):
        import urllib.request
        cache.mkdir(parents=True, exist_ok=True)
        local = cache / path.rstrip("/").split("/")[-2] / path.rstrip("/").split("/")[-1]
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(path, local)
        path = str(local)
    import librosa                                                  # Colab: preinstalled; reads mp3 and wav
    wave, _ = librosa.load(path, sr=16000, mono=True)
    return wave.astype(np.float32)


def hafs_ref_fn(strategy: str):
    """Reference for quran-muaalem's sifa input (its phoneme head ignores it):
    hafs_ayah   the Hafs text of the Hafs ayat this Warsh ayah's words fall in (via the numbering map)
    hafs_other  a fixed unrelated Hafs ayah (a control: how much do the sifa heads depend on the reference?)"""
    from quran_transcript import quran_phonetizer  # type: ignore
    from tajweed_eval.text import load_uthmani
    from tajweed_eval.text.reference import default_moshaf
    nmap = CP.numbering_map()

    def fn(ref, layer):
        if strategy == "hafs_other":
            keys = ["112:1"]
        else:
            keys = nmap[f"{ref.sura}:{ref.aya}"]["hafs"] or [f"{ref.sura}:{ref.aya}"]
        text = " ".join(load_uthmani(*(int(x) for x in k.split(":"))) for k in keys)
        return quran_phonetizer(text, default_moshaf(), remove_spaces=True)
    return fn


def measure_clip(rec: dict, backend, wave, gold: dict, seed: int):
    """One clip: (clip row, madd rows, posteriors or None)."""
    from tajweed_eval.acoustic.ctc import Alignment
    from tajweed_eval.acoustic.tempo import estimate_tempo
    from tajweed_eval.cache import audio_hash, reading_cache_key
    from tajweed_eval.features.extract import span_in_layer
    from tajweed_eval.rules import WARSH_AZRAQ
    from tajweed_eval.rules.extended import tag_all
    from tajweed_eval.runner.stage2 import word_ends
    s, a = (int(x) for x in rec["ayah_key"].split(":"))
    ref = wt.build_warsh_drill_reference(s, a, phonetize=True)
    layer = ref.phonetic[0]
    post = backend.posteriors(wave, ref, layer, seed=seed)
    guard = alignment_guard(post, layer.phonemes)
    row = {**{k: rec[k] for k in ("recording_id", "speaker_id", "ayah_key", "age_group")},
           "backend_id": backend.backend_id,
           "cache_key": reading_cache_key(audio_hash(np.asarray(post.wave, np.float32).tobytes()), "warsh",
                                          backend.backend_id),
           "frames": guard.have, "frames_needed": guard.need, "frames_per_token": round(guard.frames_per_token, 3),
           "alignment_rejected": not guard.ok}
    if not guard.ok:
        return {**row, "tempo_tier": np.nan}, [], None
    al = Alignment.fit(post.phonemes, layer.phonemes, post.vocab, post.fps)
    tempo = estimate_tempo(al)
    ends = {w: t - post.offset_s for w, t in word_ends(ref, layer, al).items()}
    errs = [abs(ends[w] - t) for w, t in gold.items() if w in ends]
    row.update(align_ll_per_frame=al.ll_per_frame, tempo_tier=tempo.tier, tempo_unit_s=tempo.unit_s,
               words_aligned=len(ends), gold_words=len(gold),
               boundary_mae_s=float(np.mean(errs)) if errs else np.nan,
               boundary_within_20ms=float(np.mean([e <= 0.02 for e in errs])) if errs else np.nan)
    madd = []
    for x in tag_all(ref, profile=WARSH_AZRAQ):
        if not (x.rule.value in TIER_A or x.rule.value.startswith("madd_")):
            continue
        sp = span_in_layer(ref, layer, x.units)
        hs = al.hard_span(sp[0], sp[1] - 1) if sp else None
        if hs is None:
            continue
        dur = (hs[1] - hs[0]) / al.fps
        madd.append({"recording_id": rec["recording_id"], "speaker_id": rec["speaker_id"],
                     "age_group": rec["age_group"], "tempo_tier": tempo.tier, "rule": x.rule.value,
                     "expected": x.expected, "dur_s": dur, "harakat": dur / tempo.unit_s if tempo.unit_s else np.nan})
    return row, madd, post


def _boot_ci(values_by_speaker: dict, stat, n: int = 1000, seed: int = 0):
    spk = [k for k, v in values_by_speaker.items() if len(v)]
    if len(spk) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = rng.choice(spk, len(spk), replace=True)
        draws.append(stat(np.concatenate([values_by_speaker[s] for s in pick])))
    return tuple(float(x) for x in np.nanpercentile(draws, [2.5, 97.5]))


SUMMARY_COLUMNS = ("age_group", "tempo_tier", "clips", "speakers", "rejected", "rejection_rate",
                   "align_ll_per_frame_median", "boundary_mae_s_median", "boundary_mae_ci95", "within_20ms",
                   "madd_harakat_median")
_SUMMARY_NEEDS = ("age_group", "tempo_tier", "alignment_rejected", "speaker_id")


def summarise(clips: pd.DataFrame, madd: pd.DataFrame) -> pd.DataFrame:
    """One row per (age_group, tempo_tier): adults and children, and tempo tiers, are never pooled. Always has
    SUMMARY_COLUMNS, empty when no clip was measured (failures are reported by `decision`, not hidden here)."""
    if clips is None or clips.empty or any(c not in clips.columns for c in _SUMMARY_NEEDS):
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    madd = madd if madd is not None and {"age_group", "tempo_tier", "harakat"} <= set(madd.columns) \
        else pd.DataFrame(columns=["age_group", "tempo_tier", "harakat"])
    rows = []
    clips = clips.assign(tempo_tier=clips["tempo_tier"].fillna(-1),
                         alignment_rejected=clips["alignment_rejected"].fillna(False).astype(bool))
    for (grp, tier), g in clips.groupby(["age_group", "tempo_tier"], dropna=False):
        ok = g[~g.alignment_rejected]
        by_spk = {s: x["boundary_mae_s"].dropna().to_numpy() for s, x in ok.groupby("speaker_id")} \
            if "boundary_mae_s" in ok else {}
        mae = ok["boundary_mae_s"].dropna() if "boundary_mae_s" in ok else pd.Series(dtype=float)
        md = madd[(madd.age_group == grp) & (madd.tempo_tier == tier)] if len(madd) else madd
        rows.append({"age_group": grp, "tempo_tier": "rejected" if tier == -1 else int(tier), "clips": len(g),
                     "speakers": g.speaker_id.nunique(), "rejected": int(g.alignment_rejected.sum()),
                     "rejection_rate": float(g.alignment_rejected.mean()),
                     "align_ll_per_frame_median": float(ok["align_ll_per_frame"].median()) if len(ok) else np.nan,
                     "boundary_mae_s_median": float(mae.median()) if len(mae) else np.nan,
                     "boundary_mae_ci95": _boot_ci(by_spk, np.nanmedian) if len(mae) else (np.nan, np.nan),
                     "within_20ms": float(ok["boundary_within_20ms"].mean()) if len(mae) else np.nan,
                     "madd_harakat_median": float(md["harakat"].median()) if len(md) else np.nan})
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def decision(summary: pd.DataFrame, numbering: list, ref_cmp: dict | None, backend_id: str,
             failures: list | None = None, attempted: int = 0) -> dict:
    """The reviewer's summary. Robust to an empty or partial summary; failures are surfaced, and a run that measured
    nothing says so (status 'no_data') instead of looking like an empty result."""
    failures = failures or []
    has = lambda c: summary is not None and c in summary.columns and len(summary)        # noqa: E731
    cohorts = set(summary["age_group"].dropna()) if has("age_group") else set()
    clips_done = int(pd.to_numeric(summary["clips"], errors="coerce").fillna(0).sum()) if has("clips") else 0
    rej = int(pd.to_numeric(summary["rejected"], errors="coerce").fillna(0).sum()) if has("rejected") else 0
    measured = clips_done - rej
    notes = []
    if failures:
        first = "; ".join(f"{f['recording_id']}: {f['error']}" for f in failures[:3])
        notes.append(f"{len(failures)} of {attempted} clips FAILED (fetch / decode / alignment), e.g. {first}. "
                     "See failures in decision.json / bench_clips.csv.")
    if numbering:
        notes.append(f"{len(numbering)} clips fail the Kufan/Madani numbering check: fix or drop them first.")
    if rej:
        notes.append(f"{rej} clips too fast to align (alignment_guard): reported, never scored.")
    if measured == 0:
        notes.append("NO CLIP WAS MEASURED: no result to judge. Fix the failures above before reading anything.")
    elif "child" not in cohorts:
        notes.append("No child recordings: the adult vs child comparison is still open (do not generalise).")
    ref_note = ("Phoneme-head results (frames, alignment, boundaries, madd durations) do not depend on model_ref_fn; "
                "only the sifa heads (ghonna, qalqla) do.")
    if ref_cmp is not None:
        ref_note += (f" Mean |delta p(ghonna)| between reference strategies {ref_cmp['strategies']}: "
                     f"{ref_cmp['mean_abs_delta_ghonna']:.4f} over {ref_cmp['clips']} clips. Near zero: the sifa "
                     "heads ignore the reference and any strategy will do; clearly above zero: keep sifa-head "
                     "features out of Warsh v1 until a Warsh reference exists.")
    status = "no_data" if measured == 0 else ("partial" if failures or numbering else "ok")
    return {"backend_id": backend_id, "status": status, "attempted": attempted, "measured": measured,
            "rejected": rej, "failed": len(failures), "failures": failures, "cohorts": sorted(cohorts),
            "notes": notes, "model_ref_fn": ref_note,
            "decision": ("no decision possible: nothing was measured" if status == "no_data" else
                         "for the reviewer: go / no-go on the numbers per cohort below (no automatic threshold)")}


def _md_table(df: pd.DataFrame) -> str:
    """A Markdown table without the optional `tabulate` dependency."""
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)   # noqa: E731
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def synthetic_inputs():
    rows, gold, backends = [], {}, {}
    for spk, grp, f0, fpt in SYNTH_COHORTS:
        backends[spk] = SyntheticBackend(frames_per_token=fpt, f0=f0)
        for key in SYNTH_AYAT:
            rid = f"{spk}_{key.replace(':', '_')}"
            rows.append({"recording_id": rid, "speaker_id": spk, "ayah_key": key, "audio_path": "",
                         "age_group": grp, "provenance": "own_recording", "license_status": "consented"})
            gold[rid] = synthetic_gold(backends[spk], key)
    return pd.DataFrame(rows), gold, backends


def synthetic_gold(backend, key: str) -> dict:
    """Word ends from the synthetic construction itself (what a hand-marked boundary file would give)."""
    from tajweed_eval.acoustic.synth import FPS
    from tajweed_eval.acoustic.vocab import HARAKAT
    from tajweed_eval.features.extract import span_in_layer
    s, a = (int(x) for x in key.split(":"))
    ref = wt.build_warsh_drill_reference(s, a, phonetize=True)
    layer = ref.phonetic[0]
    frames = backend.token_frames(layer.phonemes)
    ends = np.cumsum(frames)
    out = {}
    for w in range(layer.first_word, layer.last_word + 1):
        sp = span_in_layer(ref, layer, ref.word_spans[w])
        if not sp:
            continue
        k = sp[1] - 1
        while k > sp[0] and layer.phonemes[k] in HARAKAT:
            k -= 1
        out[w] = ends[k] / FPS
    return out


def run(args) -> dict:
    from qiraati.runs import default_run_dir, run_folder
    if args.synthetic:
        man, gold, backends = synthetic_inputs()
        get_backend = lambda spk: backends[spk]                     # noqa: E731
        get_wave = lambda rec: None                                 # noqa: E731
        backend_id = "synthetic"
    else:
        man = pd.read_csv(args.manifest, dtype=str).fillna("")
        gold = {}
        if args.gold:
            g = pd.read_csv(args.gold)
            for rid, x in g.groupby("recording_id"):
                gold[str(rid)] = dict(zip(x.word_index.astype(int), x.t_end_s.astype(float)))
        if args.backend != "muaalem":
            raise SystemExit("real audio needs --backend muaalem (or a Warsh backend plugged in here)")
        from qiraati.backends import MuaalemBackend
        be = MuaalemBackend("warsh", hafs_ref_fn(args.ref_strategy), cache_root=args.cache,
                            ref_strategy=args.ref_strategy)
        get_backend = lambda spk: be                                # noqa: E731
        audio_cache = Path(args.cache) / "audio"
        get_wave = lambda rec: load_audio(rec["audio_path"], audio_cache)   # noqa: E731
        backend_id = be.backend_id
    problems = validate_bench(man)
    if problems:
        raise SystemExit("bench manifest: " + "; ".join(problems))
    numbering = numbering_report(man) if (args.numbering_check or args.synthetic) else []
    bad = {n["recording_id"] for n in numbering}
    out = Path(args.out) if args.out else default_run_dir("warsh_azraq")
    clip_rows, madd_rows, deltas = [], [], []
    with run_folder(out, job="warsh_alignment_bench", profile="warsh_azraq",
                    params={"backend": backend_id, "synthetic": bool(args.synthetic), "clips": len(man)}) as folder:
        for i, rec in enumerate(man.to_dict("records")):
            if rec["recording_id"] in bad:
                continue
            try:
                wave = get_wave(rec)
                row, madd, post = measure_clip(rec, get_backend(rec["speaker_id"]), wave,
                                               gold.get(rec["recording_id"], {}), seed=i)
                if args.compare_ref and post is not None and not args.synthetic and "ghonna" in post.heads:
                    from qiraati.backends import MuaalemBackend
                    other = "hafs_other" if args.ref_strategy != "hafs_other" else "hafs_ayah"
                    ctrl = MuaalemBackend("warsh", hafs_ref_fn(other), cache_root=args.cache, ref_strategy=other)
                    s, a = (int(x) for x in rec["ayah_key"].split(":"))
                    ref = wt.build_warsh_drill_reference(s, a, phonetize=True)
                    p2 = ctrl.posteriors(wave, ref, ref.phonetic[0], seed=i)
                    n = min(len(post.heads["ghonna"]), len(p2.heads["ghonna"]))
                    deltas.append(float(np.mean(np.abs(np.exp(post.heads["ghonna"][:n]) - np.exp(p2.heads["ghonna"][:n])))))
                clip_rows.append(row)
                madd_rows += madd
            except Exception as e:                                  # one bad clip never stops the benchmark
                clip_rows.append({"recording_id": rec["recording_id"], "speaker_id": rec["speaker_id"],
                                  "age_group": rec["age_group"], "error": f"{type(e).__name__}: {e}"[:300],
                                  "alignment_rejected": False, "tempo_tier": np.nan})
        clips = pd.DataFrame(clip_rows)
        madd = pd.DataFrame(madd_rows)
        err = clips["error"].fillna("").astype(str) if "error" in clips else pd.Series("", index=clips.index)
        ok = clips[err == ""]
        failures = [{"recording_id": r, "error": e} for r, e in zip(clips.get("recording_id", []), err) if e]
        summary = summarise(ok, madd)
        ref_cmp = ({"strategies": [args.ref_strategy, "control"], "mean_abs_delta_ghonna": float(np.mean(deltas)),
                    "clips": len(deltas)} if deltas else None)
        dec = decision(summary, numbering, ref_cmp, backend_id, failures=failures,
                       attempted=len(man) - len(bad))
        clips.to_csv(folder / "bench_clips.csv", index=False)
        madd.to_csv(folder / "bench_madd.csv", index=False)
        summary.to_csv(folder / "bench_summary.csv", index=False)
        (folder / "numbering_report.json").write_text(json.dumps(numbering, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")
        (folder / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1, default=str),
                                              encoding="utf-8")
        (folder / "decision.md").write_text(
            f"# Warsh alignment benchmark\n\n**Status**: {dec['status']} ({dec['measured']} measured, "
            f"{dec['rejected']} rejected, {dec['failed']} failed of {dec['attempted']} attempted)\n\n"
            + (_md_table(summary) if len(summary) else "_No clip was measured._") + "\n\n"
            + "\n".join(f"- {n}" for n in dec["notes"]) + f"\n\n**model_ref_fn**: {dec['model_ref_fn']}\n\n"
            + f"**Decision**: {dec['decision']}\n"
            + ("\n## Failures\n\n" + _md_table(pd.DataFrame(failures)) + "\n" if failures else ""),
            encoding="utf-8")
    return {"clips": clips, "madd": madd, "summary": summary, "decision": dec, "numbering": numbering,
            "folder": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest"); ap.add_argument("--gold")
    ap.add_argument("--synthetic", action="store_true", help="dry run: synthetic cohorts, no model, no audio")
    ap.add_argument("--backend", default="muaalem", choices=["muaalem"])
    ap.add_argument("--ref-strategy", default="hafs_ayah", choices=["hafs_ayah", "hafs_other"])
    ap.add_argument("--compare-ref", action="store_true", help="also run the control reference (sifa sensitivity)")
    ap.add_argument("--numbering-check", action="store_true", help="drop clips whose Kufan file != Warsh ayah")
    ap.add_argument("--cache", default="stage2_cache"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.synthetic and not a.manifest:
        ap.error("--manifest is required (or --synthetic)")
    res = run(a)
    sys.stdout.reconfigure(encoding="utf-8")
    d = res["decision"]
    print(f"status: {d['status']} ({d['measured']} measured, {d['rejected']} rejected, {d['failed']} failed of "
          f"{d['attempted']})")
    if len(res["summary"]):
        print(res["summary"].to_string(index=False))
    for n in d["notes"]:
        print("-", n)
    for f in d["failures"][:10]:
        print(f"  FAILED {f['recording_id']}: {f['error']}")
    print("run folder:", res["folder"])
    return res


if __name__ == "__main__":
    sys.exit(2 if main()["decision"]["status"] == "no_data" else 0)   # a run that measured nothing fails the cell
