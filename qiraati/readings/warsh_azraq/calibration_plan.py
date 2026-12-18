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


# ---------------------------------------------------------------------------------- strict collection schema (v1)
COLLECTION_COLUMNS = {
    **MANIFEST_COLUMNS,
    "age_group": "adult / child (children are always reported apart; never pooled with adults)",
    "source": "natural (the reader's own reading) / elicited (a teacher reads a requested mistake on purpose)",
    "provenance": "own_recording, or a public source: everyayah / mp3quran / islamway / other_public",
    "consent_id": "pseudonymous reference to a signed consent record (own recordings); EMPTY for public audio",
    "consent_scope": "what the consent covers, ';'-separated; own recordings need 'calibration'",
    "license_status": "consented (own recordings) / internal_research_only (public audio until rights holders agree)",
}
COLLECTION_OPTIONAL = {
    "age": "years (if recorded; must agree with age_group)", "gender": "m / f",
    "pace": "declared reading pace: tahqiq / tadwir / hadr (reporting only; tempo_tier is computed by Stage 2)",
    "kufan_file_key": "for audio numbered on the Hafs (Kufan) grid, e.g. EveryAyah: the file's Hafs sura:aya",
    "pause_after": "word indices the reader stopped after, ';'-separated", "notes": "free text",
}
AGE_GROUPS, SOURCES, PACES = {"adult", "child"}, {"natural", "elicited"}, {"tahqiq", "tadwir", "hadr"}
PUBLIC_PROVENANCE = {"everyayah", "mp3quran", "islamway", "other_public"}
LICENSE_STATUS = {"consented", "internal_research_only"}
DEFERRED_IN_V1 = frozenset(TIERS["C"]["rules"]) | {"warsh.hamzatain"}
CHILD_AGE = 12.0
_SPEAKER = r"^[A-Za-z0-9_-]{3,64}$"
_SLOT = r"^warsh:(\d+):(\d+):w\d+:u\d+:(.+)$"


def numbering_map() -> dict:
    """Warsh ayah -> {"hafs": [Hafs ayat its words fall in], "same": bool} (sites/warsh_hafs_ayah_map.json)."""
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent / "sites" / "warsh_hafs_ayah_map.json"
    return json.loads(p.read_text(encoding="utf-8"))["map"]


def numbering_check(ayah_key: str, kufan_file_key: str | None, nmap: dict | None = None) -> str | None:
    """None when a file numbered `kufan_file_key` on the Hafs grid holds the whole Warsh `ayah_key`, else why not."""
    nmap = nmap or numbering_map()
    entry = nmap.get(str(ayah_key))
    if entry is None:
        return f"{ayah_key} is not a Warsh (Madani) ayah"
    if not entry["hafs"]:
        return f"{ayah_key}: no aligned Hafs ayah (numbering unknown: check by ear)"
    if kufan_file_key and kufan_file_key not in entry["hafs"]:
        return f"{ayah_key} is Hafs {'+'.join(entry['hafs'])}, not the file's {kufan_file_key}"
    if kufan_file_key and len(entry["hafs"]) > 1:
        return f"{ayah_key} spans Hafs {'+'.join(entry['hafs'])}: one Kufan file does not hold the whole Warsh ayah"
    return None


def _is_true(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def validate_collection(manifest, labels=None, *, allow_placeholders: bool = False) -> list[str]:
    """Strict v1 checks for a collected manifest (and labels): everything validate_manifest / validate_labels check,
    plus pseudonymous readers, age groups, natural vs elicited, consent and provenance, the Madani numbering and its
    divergence from the Kufan grid, and labels whose slot ids belong to their recording. EXAMPLE rows are refused
    unless allow_placeholders (the templates)."""
    import re
    problems = validate_manifest(manifest)
    problems += [f"missing column {c!r}" for c in COLLECTION_COLUMNS if c not in manifest.columns
                 and f"missing column {c!r}" not in problems]
    if any(p.startswith("missing column") for p in problems):
        return problems
    m = manifest.fillna("").astype(str)
    if not allow_placeholders:
        cells = m.apply(lambda col: col.str.startswith("EXAMPLE")).to_numpy().any()
        if cells:
            problems.append("placeholder (EXAMPLE...) values: replace the template rows with real ones")
    bad_spk = sorted(set(s for s in m["speaker_id"] if not re.fullmatch(_SPEAKER, s)))
    if bad_spk:
        problems.append(f"speaker_id must be a pseudonymous code ([A-Za-z0-9_-], 3-64 chars): {bad_spk[:3]}")
    if (m["speaker_id"] == m["recording_id"]).any():
        problems.append("a speaker_id equals its recording_id: speakers are readers, not clips")
    for col, allowed in (("age_group", AGE_GROUPS), ("source", SOURCES), ("license_status", LICENSE_STATUS),
                         ("provenance", PUBLIC_PROVENANCE | {"own_recording"})):
        bad = sorted(set(m[col]) - allowed)
        if bad:
            problems.append(f"{col} must be one of {sorted(allowed)}, got {bad}")
    if "pace" in m and sorted(set(m["pace"]) - PACES - {""}):
        problems.append(f"pace must be one of {sorted(PACES)} or empty")
    if "age" in manifest.columns:
        age = pd_numeric(manifest["age"])
        mismatch = [(a, g) for a, g in zip(age, m["age_group"]) if a == a and (a < CHILD_AGE) != (g == "child")]
        if mismatch:
            problems.append(f"age disagrees with age_group (child = under {CHILD_AGE:g}): {mismatch[:3]}")
    own = m["provenance"] == "own_recording"
    if (own & ((m["license_status"] != "consented") | (m["consent_id"] == "")
               | ~m["consent_scope"].str.contains("calibration"))).any():
        problems.append("own recordings need license_status=consented, a consent_id and 'calibration' in consent_scope")
    if (~own & ((m["license_status"] != "internal_research_only") | (m["consent_id"] != ""))).any():
        problems.append("public audio: license_status=internal_research_only and an EMPTY consent_id "
                        "(no consent was given by the reciter; never invent one)")
    if (m["ayah_key"].str.contains("-")).any():
        problems.append("ayah ranges: the v1 runner takes one Warsh ayah per file")
    nmap = numbering_map()
    kufan = m["kufan_file_key"] if "kufan_file_key" in m else [""] * len(m)
    for key, kf, prov in zip(m["ayah_key"], kufan, m["provenance"]):
        if "-" in key:
            continue
        if prov == "everyayah" and not kf:
            problems.append(f"{key}: EveryAyah audio needs kufan_file_key (its Warsh files are numbered by Hafs)")
        why = numbering_check(key, kf, nmap) if kf else None       # unknown Madani keys: validate_manifest
        if why:
            problems.append(why)
    if labels is not None:
        problems += validate_labels(labels, manifest)
        if not any(p.startswith("missing column") for p in problems):
            ak = dict(zip(m["recording_id"], m["ayah_key"]))
            for sid, rule, rid in zip(labels["slot_id"].astype(str), labels["rule"].astype(str),
                                      labels["recording_id"].astype(str)):
                mm = re.fullmatch(_SLOT, sid)
                if mm is None:
                    problems.append(f"slot_id {sid!r} is not a Warsh slot id"); continue
                if f"{mm.group(1)}:{mm.group(2)}" != ak.get(rid) or mm.group(3) != rule:
                    problems.append(f"slot_id {sid!r} does not belong to {rid} ({ak.get(rid)}) / rule {rule}")
    return list(dict.fromkeys(problems))


def calibration_eligible(labels):
    """Mask of label rows that may calibrate v1: blind, not unsure, not Tier C / two-hamza."""
    return _is_true(labels["blind"]) & (labels["label"].astype(str) != "unsure") & ~labels["rule"].isin(DEFERRED_IN_V1)


def validate_joined(rows) -> list[str]:
    """Rows about to calibrate (join_labels output): strata present and never pooled."""
    problems = []
    tier = rows["clip_tempo_tier"] if "clip_tempo_tier" in rows else rows.get("tempo_tier")
    if tier is None or tier.isna().any():
        problems.append("tempo_tier missing: thresholds are stratified by tempo tier")
    if "band" not in rows or not set(rows["band"]) <= AGE_GROUPS:
        problems.append("band must be adult / child for every row (unknown age group cannot calibrate)")
    if set(rows["rule"]) & DEFERRED_IN_V1:
        problems.append(f"deferred rules present: {sorted(set(rows['rule']) & DEFERRED_IN_V1)}")
    if (rows["speaker"].astype(str) == rows["id"].astype(str)).any():
        problems.append("a speaker equals its recording id")
    return problems


def pd_numeric(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce")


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


__all__ = ["COLLECTION_COLUMNS", "COLLECTION_OPTIONAL", "DEFERRED_IN_V1", "Fold", "LABEL_COLUMNS", "MANIFEST_COLUMNS",
           "MANIFEST_OPTIONAL", "SpeakerLeakError", "TIERS", "assert_speaker_independent", "calibration_eligible",
           "numbering_check", "numbering_map", "readiness", "speaker_folds", "validate_collection", "validate_joined",
           "validate_labels", "validate_manifest"]
