# Warsh collection templates

Templates only. No real audio, readers, consent records or labels are in this folder.

| File | Use | Validator |
|---|---|---|
| `manifest_template.csv` | step 4: one row per own recording, the calibration manifest | `CP.validate_collection(manifest, labels)` |
| `labels_template.csv` | step 4: one row per (recording, slot), blind labels | same call |
| `alignment_bench_everyayah.csv` | step 3: public EveryAyah Warsh references for the alignment benchmark only | `scripts/colab_warsh_alignment_bench.py --numbering-check` |

`CP` is `qiraati.readings.warsh_azraq.calibration_plan`. Rows starting `EXAMPLE` are placeholders: the validator
refuses them unless `allow_placeholders=True` (used only to check the templates themselves).

## Rules the validator enforces

- `speaker_id`: a pseudonymous code for the **reader** (`[A-Za-z0-9_-]`, 3-64 chars), never a clip id, never a name.
- `ayah_key`: Warsh (Madani) numbering, one ayah per file. Audio numbered on the Hafs (Kufan) grid, such as
  EveryAyah's Warsh folders, must give `kufan_file_key`. That file must hold exactly that Warsh ayah
  (`sites/warsh_hafs_ayah_map.json`: 2,916 of 6,214 Warsh ayat differ from the Hafs number or split / merge).
- `age_group`: `adult` / `child`, consistent with `age` when an age is recorded. Children are always reported apart
  and are never in the development folds.
- `source`: `natural` (the reader's own reading) or `elicited` (a teacher reads a requested mistake).
- Consent and provenance:
  - Own recordings need `license_status=consented`, a `consent_id` pointing to a signed record kept outside the
    repo, and `calibration` in `consent_scope`.
  - Public audio is `internal_research_only` with an **empty** `consent_id`. No consent was given by the reciter, so
    never invent one.
- `wajh_badal`: 2, 4 or 6, as the reader declares for the session.
- `pace` (optional): tahqiq / tadwir / hadr, for reporting. `tempo_tier` is not a manifest column: Stage 2 computes
  it per clip, and calibration rows must carry it (`validate_joined`).
- Labels: `label` is `correct` / `error` / `unsure`; `blind=true` only when labelled without seeing system output.
  `slot_id` must belong to its recording's ayah and rule. `unsure`, non-blind, Tier C and two-hamza rows never
  calibrate (`calibration_eligible`).

## Public references

Public references (EveryAyah's 3 Warsh reciters, mp3quran) are for internal research and the alignment benchmark.
They must not be redistributed until the rights holders agree. The EveryAyah URLs follow the site's
`data/warsh/<folder>/SSSAAA.mp3` pattern (the Warsh folders sit under `data/warsh/`) on the Hafs grid. Confirm by ear that each file holds its Warsh ayah before trusting
a benchmark number.
