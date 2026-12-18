"""Warsh Stage 2 (audio -> slot features) and the label join that feeds `calibrate_warsh`.

    run_warsh_stage2(manifest, backend)       recordings -> runs/warsh_azraq/<UTC>-<commit>/ (stage2_long / clips /
                                              meta CSVs + MANIFEST.json), through the core Stage 2 (process_clip) on
                                              build_warsh_drill_reference(..., phonetize=True)
    join_labels(long, clips, manifest, labels) blind labels by (recording_id, slot_id) -> labelled rows for
                                              run_stage3(rows=...) / calibrate_warsh(rows=...)
    warsh_split(manifest)                     the sealed reader split (core eval.split: children kept apart)

Contract (enforced here or in calibrate_warsh): readers, not clips, are speakers; only blind labels, `unsure` dropped;
Tier C rules and two-hamza tashil are never calibrated in v1; every recording keeps its age (adult / child are never
pooled: the core conformal strata and the Stage 3 report keep them apart) and its tempo tier; a recording too fast to
align is recorded as rejected, never scored; WAQF_SCORING never runs on Warsh (riwayah-scoped in the core).
Nothing here changes a rule's status: every Warsh rule stays drill-only until reviewed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .readings.warsh_azraq import calibration_plan as CP

PROFILE = "warsh_azraq"
CHILD_AGE = 12.0
NOT_IN_V1 = set(CP.TIERS["C"]["rules"]) | {"warsh.hamzatain"}      # deferred: never calibrated in v1


def warsh_benchmark(sura: int, aya: int):
    """A core Benchmark for one Warsh ayah read from its start (labels come from labels.csv, not slot_map)."""
    from tajweed_eval.runner.stage2 import Benchmark
    from .readings.warsh_azraq import text as wt
    n = len(wt.aya_text(sura, aya).split())
    return Benchmark(name=f"warsh {sura}:{aya}", sura=sura, aya=aya, last=n - 1, slot_map={}, firsts=(0,),
                     build=lambda pause_after: wt.build_warsh_drill_reference(sura, aya, pause_after, phonetize=True))


def _load_audio(path: str) -> np.ndarray:
    import soundfile as sf                                         # 16 kHz mono expected (CALIBRATION.md)
    wave, sr = sf.read(path, dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: {sr} Hz, expected 16000 (resample before running)")
    return wave


def run_warsh_stage2(manifest: pd.DataFrame, backend, out: str | Path | None = None, *, load_audio=None,
                     limit: int = 0) -> dict:
    """Stage 2 for every recording of a validated manifest. Returns long / clips / meta and the run folder."""
    from tajweed_eval.cache import audio_hash, reading_cache_key, rules_version
    from tajweed_eval.rules import WARSH_AZRAQ
    from tajweed_eval.runner.stage2 import candidate_layers, process_clip
    from .backends import alignment_guard
    from .readings.warsh_azraq.tagger import register
    from .runs import default_run_dir, run_folder
    problems = CP.validate_manifest(manifest)
    if problems:
        raise ValueError("manifest: " + "; ".join(problems))
    if str(backend.riwayah).lower() != "warsh":
        raise ValueError(f"backend is for {backend.riwayah!r}, not warsh")
    register()
    load_audio = load_audio or _load_audio
    out = Path(out) if out is not None else default_run_dir(PROFILE)
    rows, clips = [], []
    params = {"backend_id": backend.backend_id, "rules_version": rules_version(), "recordings": len(manifest),
              "limit": limit}
    with run_folder(out, job="warsh_stage2", profile=PROFILE, params=params) as folder:
        benches = {}
        for i, r in enumerate(manifest.itertuples(index=False)):
            if limit and i >= limit:
                break
            base = {"id": r.recording_id, "speaker": r.speaker_id, "ayah_key": r.ayah_key, "riwayah": "warsh",
                    "backend_id": backend.backend_id, "age": getattr(r, "age", np.nan)}
            if "-" in str(r.ayah_key).split(":")[1]:
                clips.append({**base, "error": "ayah ranges are not supported by the v1 runner (one ayah per file)"})
                continue
            s, a = (int(x) for x in str(r.ayah_key).split(":"))
            try:
                if (s, a) not in benches:
                    bench = warsh_benchmark(s, a)
                    benches[(s, a)] = (bench, candidate_layers(bench))
                bench, layers = benches[(s, a)]
                ref, layer = layers[(0, bench.last)]
                wave = load_audio(r.audio_path)
                key = reading_cache_key(audio_hash(np.asarray(wave, np.float32).tobytes()), "warsh", backend.backend_id)
                post = backend.posteriors(wave, ref, layer, seed=i)
                guard = alignment_guard(post, layer.phonemes)
                base.update(cache_key=key, align_frames=guard.have, align_frames_needed=guard.need,
                            frames_per_token=round(guard.frames_per_token, 3))
                if not guard.ok:                                    # too fast to align: rejected, never scored
                    clips.append({**base, "alignment_rejected": True, "error": "too_fast_for_alignment"})
                    continue
                rr, cc = process_clip(r.recording_id, post, layers, bench, profile=WARSH_AZRAQ)
                rows += [{**x, "speaker": r.speaker_id, "riwayah": "warsh", "backend_id": backend.backend_id}
                         for x in rr]
                clips.append({**base, **cc, "alignment_rejected": False, "error": ""})
            except Exception as e:                                  # one bad recording never stops the run
                clips.append({**base, "error": f"{type(e).__name__}: {e}"[:300]})
        long, clips_df = pd.DataFrame(rows), pd.DataFrame(clips)
        meta = manifest.rename(columns={"recording_id": "id", "speaker_id": "speaker"}).copy()
        if "age" not in meta:
            meta["age"] = np.nan
        long.to_csv(folder / "stage2_long.csv", index=False)
        clips_df.to_csv(folder / "stage2_clips.csv", index=False)
        meta.to_csv(folder / "stage2_meta.csv", index=False)
        summary = {"recordings": len(clips_df), "rows": len(long),
                   "alignment_rejected": int(clips_df.get("alignment_rejected", pd.Series(dtype=bool)).fillna(False)
                                             .astype(bool).sum()),
                   "errors": int((clips_df.get("error", pd.Series(dtype=str)).fillna("") != "").sum())}
        (folder / "stage2_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"long": long, "clips": clips_df, "meta": meta, "folder": out, "summary": summary}


def join_labels(long: pd.DataFrame, clips: pd.DataFrame, manifest: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Blind labels joined to Stage 2 slot rows by (recording_id, slot_id): one row per labelled slot, with
    `correct`, `speaker` (reader), `age`, `band` (adult / child, reported apart), the clip tempo columns the tier-2
    refit uses, and `label` = the rule (so the Stage 3 report is per rule). Tier C and two-hamza slots are dropped."""
    problems = CP.validate_manifest(manifest) + CP.validate_labels(labels, manifest)
    if problems:
        raise ValueError("labels / manifest: " + "; ".join(problems))
    lab = labels[labels["blind"].astype(str).str.lower().isin(["true", "1"]) & (labels["label"] != "unsure")]
    lab = lab[~lab["rule"].isin(NOT_IN_V1)]
    rows = long.merge(lab[["recording_id", "slot_id", "label", "heard", "annotator"]].rename(
        columns={"recording_id": "id", "label": "verdict_label", "heard": "label_value"}), on=["id", "slot_id"])
    if "speaker" in rows:
        rows = rows.drop(columns=["speaker"])
    rows = rows.merge(manifest.rename(columns={"recording_id": "id", "speaker_id": "speaker"})[
        ["id", "speaker"] + [c for c in ("age", "age_group") if c in manifest]], on="id", how="left")
    if "age" not in rows:
        rows["age"] = np.nan
    c = clips[[x for x in ("id", "tempo_tier", "tempo_unit_s", "median_vowel_interval_s") if x in clips]].rename(
        columns={"tempo_tier": "clip_tempo_tier", "tempo_unit_s": "clip_tempo_unit_s"})
    rows = rows.merge(c, on="id", how="left")
    rows["correct"] = rows["verdict_label"] == "correct"
    rows["label"] = rows["rule"]
    age = pd.to_numeric(rows["age"], errors="coerce")
    band = np.where(age < CHILD_AGE, "child", np.where(age.notna(), "adult", "unknown"))
    if "age_group" in rows:                              # the declared group wins where no numeric age was recorded
        band = np.where(age.isna() & rows["age_group"].isin(["adult", "child"]), rows["age_group"], band)
    rows["band"] = band
    return rows.reset_index(drop=True)


def warsh_split(manifest: pd.DataFrame, **kw) -> dict:
    """The sealed reader split for Warsh (core eval.split): held-out readers are opened once, by
    calibrate_warsh(..., split=..., part="holdout", unseal=True)."""
    from tajweed_eval.eval.split import make_split
    meta = manifest.rename(columns={"recording_id": "id", "speaker_id": "speaker"})
    if "age" not in meta:
        meta = meta.assign(age=np.nan)
    if "age_group" in meta:                              # group markers where no age was recorded, so a child is never
        age = pd.to_numeric(meta["age"], errors="coerce")  # split as an adult (they are markers, not ages)
        meta = meta.assign(age=age.where(age.notna(), meta["age_group"].map({"child": 0.0, "adult": 99.0})))
    return make_split(meta, source=kw.pop("source", "warsh_azraq manifest"), **kw)


__all__ = ["NOT_IN_V1", "join_labels", "run_warsh_stage2", "warsh_benchmark", "warsh_split"]
