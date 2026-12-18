"""Warsh calibration readiness: rule tiers, the audio dataset schema, and speaker-independent splits.

This module prepares `judge_warsh_v1.json`; it calibrates nothing and contains no thresholds. Rules stay
`uncalibrated_drill_only` in the registry whatever a calibration run produces: promotion is a reviewed step after a
held-out, speaker-independent evaluation on real multi-speaker Warsh audio (CALIBRATION.md).

Tiers (what has to exist before a rule can be measured at all):
  A  duration ratio   the madd length in harakat from the aligned span and the reader's tempo (the Hafs machinery:
                      ratio_vit, dur_vit_s, tempo tiers), against the slot's allowed lengths
  B  presence         a likelihood-ratio between competing phoneme sequences (naql vs tahqiq; ibdal vs a glottal
                      stop), which needs WarshPhonetizer sequences and per-rule hypotheses (not written yet)
  C  spectral         formant / sifa evidence (F2 of the vowel, sifa heads), per speaker; deferred
"""
from __future__ import annotations

import random
from dataclasses import dataclass

TIERS = {
    "A": {"measure": "duration ratio (harakat, tempo-normalised)",
          "rules": ("madd_badal", "madd_muttasil", "madd_monfasel", "warsh.silat_mim_jam", "warsh.leen_mahmuz"),
          "needs": "aligned audio + the slot's allowed lengths (badal 2/4/6 per the reader's declared wajh)"},
    "B": {"measure": "presence / absence (phoneme-sequence likelihood ratio)",
          "rules": ("warsh.naql", "warsh.ibdal"),
          "needs": "WarshPhonetizer sequences + per-rule competing hypotheses (naql vs tahqiq, ibdal vs hamza)"},
    "C": {"measure": "spectral / formant (deferred)",
          "rules": ("warsh.lam_taghliz", "warsh.ra", "warsh.taqlil"),
          "needs": "per-speaker formant normalisation and sifa evidence; out of scope for judge_warsh_v1"},
}

# one row per recording (an ayah, or a range of ayat, read by one speaker)
MANIFEST_COLUMNS = {
    "recording_id": "unique id of the recording",
    "speaker_id": "the READER (never the clip): every recording of one person carries the same id",
    "ayah_key": "Warsh (Madani) numbering, 'sura:aya' or 'sura:aya-aya' for a range read in one breath",
    "audio_path": "path to the audio file (16 kHz mono WAV preferred)",
    "wajh_badal": "the reader's declared badal length for the sitting: 2, 4 or 6",
}
MANIFEST_OPTIONAL = {
    "age": "years (children are evaluated separately, as for Hafs)",
    "gender": "m / f",
    "pause_after": "word indices the reader stopped after, ';'-separated (else detected)",
    "source": "where the recording comes from (for the datasheet and source-disjoint splits)",
}
# one row per (recording, slot): the blind labels the calibration learns from
LABEL_COLUMNS = {
    "recording_id": "links to the manifest",
    "slot_id": "the Warsh slot id from the drill-mode tagger (warsh:sura:aya:wN:uM:rule)",
    "rule": "slot rule value (madd_badal, warsh.naql, ...)",
    "label": "correct / error / unsure",
    "heard": "what was heard, in the rule's own terms (harakat for durations, naql / tahqiq, ...)",
    "annotator": "who labelled it",
    "blind": "true when the annotator labelled without seeing any system output (only blind labels calibrate)",
}


class SpeakerLeakError(ValueError):
    """A split would put the same reader on both sides, or the speaker ids are not readers."""


@dataclass(frozen=True)
class Fold:
    test_speakers: frozenset
    train_speakers: frozenset


def validate_manifest(df, check_audio: bool = False) -> list[str]:
    """Problems with a recording manifest (empty list: usable)."""
    from .text import ayat
    problems = [f"missing column {c!r}" for c in MANIFEST_COLUMNS if c not in df.columns]
    if problems:
        return problems
    if df["recording_id"].duplicated().any():
        problems.append("duplicate recording_id")
    if df["speaker_id"].isna().any() or (df["speaker_id"].astype(str).str.strip() == "").any():
        problems.append("empty speaker_id")
    if (df["speaker_id"].astype(str) == df["recording_id"].astype(str)).all():
        problems.append("speaker_id equals recording_id everywhere: clip ids are not readers (folds could share one)")
    known = set(ayat())
    for key in df["ayah_key"].astype(str):
        try:
            s, rng = key.split(":")
            lo, hi = (int(x) for x in (rng.split("-") if "-" in rng else (rng, rng)))
            if any((int(s), a) not in known for a in range(lo, hi + 1)):
                problems.append(f"ayah_key {key!r} is not in the Warsh (Madani) count")
        except ValueError:
            problems.append(f"malformed ayah_key {key!r}")
    bad = sorted({str(x) for x in df["wajh_badal"] if str(x) not in ("2", "4", "6")})
    if bad:
        problems.append(f"wajh_badal must be 2, 4 or 6, got {bad}")
    if check_audio:
        from pathlib import Path
        missing = [p for p in df["audio_path"].astype(str) if not Path(p).is_file()]
        if missing:
            problems.append(f"{len(missing)} audio files missing (e.g. {missing[0]})")
    return problems


def validate_labels(labels, manifest) -> list[str]:
    problems = [f"missing column {c!r}" for c in LABEL_COLUMNS if c not in labels.columns]
    if problems:
        return problems
    unknown = set(labels["recording_id"]) - set(manifest["recording_id"])
    if unknown:
        problems.append(f"{len(unknown)} labelled recordings not in the manifest")
    if not set(labels["label"].astype(str)) <= {"correct", "error", "unsure"}:
        problems.append("label must be correct / error / unsure")
    if not labels["blind"].astype(str).str.lower().isin(["true", "1"]).any():
        problems.append("no blind labels: only labels made without seeing system output can calibrate")
    return problems


def speaker_folds(speakers, k="loso", seed: int = 0) -> list[Fold]:
    """Speaker-independent folds: 'loso' (Leave-One-Speaker-Out) or k folds of whole speakers. A reader is
    never on both sides of a fold."""
    spk = sorted({str(s) for s in speakers})
    if k == "loso":
        k = len(spk)
    if not isinstance(k, int) or k < 2 or k > len(spk):
        raise SpeakerLeakError(f"{k} folds need at least {k} distinct speakers (have {len(spk)})")
    random.Random(seed).shuffle(spk)
    groups = [frozenset(spk[i::k]) for i in range(k)]
    folds = [Fold(g, frozenset(spk) - g) for g in groups]
    for f in folds:
        assert not f.test_speakers & f.train_speakers
    return folds


def assert_speaker_independent(meta, k) -> int:
    """Guard for calibrate_warsh: meta must name READERS (not clips) and hold enough of them for k folds
    ('loso' = one fold per reader). Returns the number of folds."""
    if "speaker" not in meta.columns:
        raise SpeakerLeakError("meta has no speaker column: Warsh calibration needs reader ids (speaker_id)")
    src = meta.get("speaker_source")
    if src is not None and src.astype(str).str.startswith("clip_id").any():
        raise SpeakerLeakError("speaker ids fell back to clip ids: folds could share a reader")
    if "id" in meta.columns and (meta["speaker"].astype(str) == meta["id"].astype(str)).all():
        raise SpeakerLeakError("speaker equals the clip id everywhere: these are not reader ids")
    n = meta["speaker"].astype(str).nunique()
    folds = n if k == "loso" else k
    if not isinstance(folds, int) or folds < 2 or folds > n:
        raise SpeakerLeakError(f"{k} folds need at least that many distinct readers (have {n})")
    return folds


def readiness(manifest, labels=None) -> dict:
    """Per tier: rules, labelled slots and readers available. Status is reported, never changed."""
    out = {"speakers": int(manifest["speaker_id"].nunique()) if "speaker_id" in manifest else 0,
           "recordings": len(manifest), "tiers": {}}
    for tier, spec in TIERS.items():
        row = {"measure": spec["measure"], "status": "uncalibrated_drill_only", "rules": {}}
        for r in spec["rules"]:
            if labels is not None and "rule" in labels:
                g = labels[(labels["rule"] == r) & labels["blind"].astype(str).str.lower().isin(["true", "1"])]
                rec = g.merge(manifest[["recording_id", "speaker_id"]], on="recording_id", how="left")
                row["rules"][r] = {"blind_labels": len(g), "errors": int((g["label"] == "error").sum()),
                                   "speakers": int(rec["speaker_id"].nunique())}
            else:
                row["rules"][r] = {"blind_labels": 0, "errors": 0, "speakers": 0}
        out["tiers"][tier] = row
    return out


__all__ = ["Fold", "LABEL_COLUMNS", "MANIFEST_COLUMNS", "MANIFEST_OPTIONAL", "SpeakerLeakError", "TIERS",
           "assert_speaker_independent", "readiness", "speaker_folds", "validate_labels", "validate_manifest"]
