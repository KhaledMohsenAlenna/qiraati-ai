# Warsh calibration: what `judge_warsh_v1.json` needs

**Status: scaffold only.** No Warsh audio has been calibrated. Every Warsh rule is `uncalibrated_drill_only`
(no colour, no grade, never red), and running a calibration does not change that: promotion is a reviewed step
after a held-out, speaker-independent evaluation. No threshold or calibration number exists here.

Code: `calibration_plan.py` (tiers, schema validators, speaker folds, readiness report) and
`qiraati.calibration.calibrate_warsh` (refuses clip ids as speakers, needs at least `k` readers, `k="loso"` for
Leave-One-Speaker-Out).

Verified on `b474209`: both slow checks (whole-text shared rules, synthetic Warsh calibration under the speaker guard) and `test_import_boundaries.py` pass; Hafs baseline intact.

## Rule tiers

| Tier | Measure | Rules | What must exist first |
|---|---|---|---|
| **A** | duration ratio (harakat, tempo-normalised: the Hafs machinery) | `madd_badal` 2/4/6, `madd_muttasil` 6, `madd_monfasel` 6, `warsh.silat_mim_jam` 6, `warsh.leen_mahmuz` 4/6 | aligned audio (WarshPhonetizer sequences), the reader's declared badal wajh |
| **B** | presence / absence (likelihood ratio of competing phoneme sequences) | `warsh.naql`, `warsh.ibdal` | per-rule hypotheses (naql vs tahqiq, ibdal vs hamza): not written yet |
| **C** | spectral / formant (deferred) | `warsh.lam_taghliz`, `warsh.ra`, `warsh.taqlil` | per-speaker formant normalisation, sifa evidence; out of scope for v1 |

Shared core rules on Warsh text (ghunna, qalqala, ...) reuse the Hafs measurements but need their own Warsh pools:
a judge fitted on Hafs rows is never served for Warsh (`judge.json` is reserved for Hafs).

## Dataset schema

### `manifest.csv`: one row per recording

| Column | Required | Meaning |
|---|---|---|
| `recording_id` | yes | unique id of the recording |
| `speaker_id` | yes | the **reader**, never the clip: every recording of one person has the same id |
| `ayah_key` | yes | Warsh (Madani) numbering: `sura:aya`, or `sura:aya-aya` for a range read in one go |
| `audio_path` | yes | audio file (16 kHz mono WAV preferred) |
| `wajh_badal` | yes | the reader's declared badal length for the sitting: `2`, `4` or `6` |
| `age`, `gender` | no | children are evaluated separately, as for Hafs |
| `pause_after` | no | word indices the reader stopped after, `;`-separated (else detected) |
| `source` | no | where the recording comes from (datasheet, source-disjoint splits) |

### `labels.csv`: one row per (recording, slot), blind

| Column | Meaning |
|---|---|
| `recording_id` | links to the manifest |
| `slot_id` | the drill-mode tagger's slot id (`warsh:sura:aya:wN:uM:rule`) |
| `rule` | `madd_badal`, `warsh.naql`, ... |
| `label` | `correct` / `error` / `unsure` |
| `heard` | in the rule's own terms: harakat for durations, `naql` / `tahqiq`, ... |
| `annotator` | who labelled it |
| `blind` | `true` only when labelled without seeing any system output: only blind labels calibrate |

`validate_manifest(df)` and `validate_labels(labels, manifest)` list every problem; `readiness(manifest, labels)`
reports, per tier and rule, the blind labels, errors and readers available.

## Protocol (no leakage)

1. Split by **reader**: `speaker_folds(speaker_ids, "loso")` or k whole-speaker folds; a reader is never on both
   sides. Recordings of one reader from several sources share one `speaker_id`.
2. Seal a held-out set of readers before any fitting (the Hafs `eval/split.py` / `holdout.py` pattern); open it once.
3. Fit and calibrate inside the training readers only (`calibrate_warsh(..., k="loso")`).
4. Report per tier and rule, adults and children separately, with intervals (the Hafs Stage 3 report).
5. A rule is proposed for promotion only with enough labelled errors and readers in its own pool; the reviewer
   decides, and only then does its registry status change.
