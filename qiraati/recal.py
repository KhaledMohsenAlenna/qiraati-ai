"""Reading-aware recalibration: Stage 2 on labelled recordings, Stage 3 (speaker-grouped CV, conformal judge), and the
calibration-gate artifact - for Warsh and Shu'bah, with the SAME acoustic path the app uses (Engine posteriors and
model reference), so what is calibrated is what is served. Hafs keeps its frozen path (scripts/run_stage3_colab.py).

Inputs (CSV, one ayah per recording; readers are pseudonymous codes, never names):
  manifest  recording_id, speaker_id, ayah_key (the reading's own numbering), audio_path, age_group (adult/child),
            license_status (consented / internal_research_only), consent_id
  labels    recording_id, slot_id, rule, label (correct / error / unsure), blind (true/false), annotator, heard

Only blind, sure labels calibrate. Children are reported apart. Nothing here promotes a rule out of drill mode: the
registry status, and the strict gate (a signed runs/cal_<riwayah>.json), are separate reviewed steps.

Warsh delegates the label join and judge fit to qiraati.warsh_stage2 / qiraati.calibration (its collection
validator, Tier C exclusions and judge naming). Shu'bah uses the generic join below."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_COLS = ("recording_id", "speaker_id", "ayah_key", "audio_path")
LABEL_COLS = ("recording_id", "slot_id", "rule", "label", "blind")
CHILD_AGE = 13


def validate(manifest: pd.DataFrame, labels: pd.DataFrame | None = None) -> list[str]:
    p = [f"manifest lacks {c}" for c in MANIFEST_COLS if c not in manifest]
    if p:
        return p
    if manifest["recording_id"].duplicated().any():
        p.append("duplicate recording_id")
    if (manifest["speaker_id"].astype(str) == manifest["recording_id"].astype(str)).any():
        p.append("speaker_id must name the reader, not the clip")
    if manifest["speaker_id"].nunique() < 5:
        p.append(f"{manifest['speaker_id'].nunique()} readers: speaker-grouped CV needs at least 5 (30+ to pass the gate)")
    if "license_status" in manifest:
        bad = manifest[(manifest["license_status"] == "consented") & (manifest.get("consent_id", "").astype(str) == "")]
        if len(bad):
            p.append(f"{len(bad)} consented rows without a consent_id")
    if labels is not None:
        p += [f"labels lack {c}" for c in LABEL_COLS if c not in labels]
        if not p:
            unknown = set(labels["recording_id"]) - set(manifest["recording_id"])
            if unknown:
                p.append(f"{len(unknown)} labels for recordings not in the manifest")
            if not set(labels["label"]) <= {"correct", "error", "unsure"}:
                p.append("label must be correct / error / unsure")
    return p


def stage2(reading: str, manifest: pd.DataFrame, out: Path, engine=None, *, load_audio=None, limit: int = 0) -> dict:
    """Per recording: the app's posteriors for the reading, then the shared Stage 2 slot features. One bad recording
    never stops the run; errors are kept in stage2_clips.csv."""
    from tajweed_eval.runner.stage2 import candidate_layers, load_wave, process_clip
    from . import engine as E, registry
    eng = engine or E.Engine()
    spec = registry.get(E.canonical(reading))
    load_audio = load_audio or (lambda p: load_wave({"bytes": None, "path": str(p)}))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, clips, benches = [], [], {}
    for i, r in enumerate(manifest.itertuples(index=False)):
        if limit and i >= limit:
            break
        base = {"id": r.recording_id, "speaker": r.speaker_id, "ayah_key": r.ayah_key, "reading": spec.name}
        try:
            s, a = (int(x) for x in str(r.ayah_key).split(":"))
            if (s, a) not in benches:
                bench = E.benchmark(spec.name, s, a)
                benches[(s, a)] = (bench, candidate_layers(bench))
            bench, layers = benches[(s, a)]
            _, layer = layers[(0, bench.last)]
            wave = load_audio(r.audio_path)
            post = eng._posteriors(np.asarray(wave, np.float32), spec.name, s, a, layer)
            rr, cc = process_clip(r.recording_id, post, layers, bench, profile=spec.profile)
            rows += [{**x, "speaker": r.speaker_id, "reading": spec.name} for x in rr]
            clips.append({**base, **cc, "error": ""})
        except Exception as e:
            clips.append({**base, "error": f"{type(e).__name__}: {e}"[:300]})
    long, clips_df = pd.DataFrame(rows), pd.DataFrame(clips)
    meta = manifest.rename(columns={"recording_id": "id", "speaker_id": "speaker"}).copy()
    if "age" not in meta:
        meta["age"] = np.nan
    for name, df in (("stage2_long.csv", long), ("stage2_clips.csv", clips_df), ("stage2_meta.csv", meta)):
        df.to_csv(out / name, index=False)
    summary = {"reading": spec.name, "recordings": len(clips_df), "rows": len(long),
               "errors": int((clips_df.get("error", pd.Series(dtype=str)).fillna("") != "").sum())}
    (out / "stage2_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return {"long": long, "clips": clips_df, "meta": meta, "summary": summary}


def join(long: pd.DataFrame, clips: pd.DataFrame, manifest: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Blind, sure labels joined to Stage 2 rows by (recording, slot): `correct`, `label` = rule, reader, band."""
    lab = labels[labels["blind"].astype(str).str.lower().isin(["true", "1"]) & (labels["label"] != "unsure")]
    cols = ["recording_id", "slot_id", "label"] + [c for c in ("heard", "annotator") if c in lab]
    rows = long.merge(lab[cols].rename(columns={"recording_id": "id", "label": "verdict_label"}), on=["id", "slot_id"])
    rows = rows.drop(columns=[c for c in ("speaker",) if c in rows])
    keep = ["id", "speaker"] + [c for c in ("age", "age_group") if c in manifest.rename(columns={"recording_id": "id"})]
    rows = rows.merge(manifest.rename(columns={"recording_id": "id", "speaker_id": "speaker"})[keep], on="id", how="left")
    if "age" not in rows:
        rows["age"] = np.nan
    c = clips[[x for x in ("id", "tempo_tier", "tempo_unit_s", "median_vowel_interval_s") if x in clips]].rename(
        columns={"tempo_tier": "clip_tempo_tier", "tempo_unit_s": "clip_tempo_unit_s"})
    rows = rows.merge(c, on="id", how="left")
    rows["correct"] = rows["verdict_label"] == "correct"
    rows["label"] = rows["rule"]
    age = pd.to_numeric(rows["age"], errors="coerce")
    band = np.where(age < CHILD_AGE, "child", np.where(age.notna(), "adult", "unknown"))
    if "age_group" in rows:
        band = np.where(age.isna() & rows["age_group"].isin(["adult", "child"]), rows["age_group"], band)
    rows["band"] = band
    return rows.reset_index(drop=True)


def stage3(reading: str, long, clips, meta, rows: pd.DataFrame, out: Path, *, k: int = 5, seeds: int = 10) -> dict:
    """Fit and export the reading's judge with speaker-grouped CV; writes stage3_report.csv / stage3_summary.txt."""
    from tajweed_eval.runner.stage2 import with_readers
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, run_stage3
    from . import engine as E, registry
    from .readings.warsh_azraq.calibration_plan import assert_speaker_independent
    spec = registry.get(E.canonical(reading))
    if spec.name == E.HAFS:
        raise ValueError("Hafs recalibrates on its frozen path: scripts/run_stage3_colab.py")
    if spec.name == E.WARSH:
        from .calibration import calibrate_warsh
        return calibrate_warsh(long, clips, meta, out_dir=out, k=k, seeds=seeds, rows=rows, progress=True)
    folds = assert_speaker_independent(with_readers(meta), k)
    judge_name = registry.judge_artifact(spec.name)
    return run_stage3(long, clips, meta, out_dir=str(out), config=QDAT_CONFIG, k=folds, seeds=seeds,
                      recitation_profile=spec.profile.name, judge_name=judge_name, rows=rows,
                      judge_info={"product": "qiraati", "recitation_profile": spec.profile.name,
                                  "rule_status": "uncalibrated_drill_only (promotion is a reviewed step)"})


__all__ = ["join", "stage2", "stage3", "validate"]
