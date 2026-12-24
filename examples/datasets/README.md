# Dataset intake templates (Warsh, Shu'bah)

| File | What it is | Checked by |
|---|---|---|
| `intake_manifest_template.csv` | one row per audio file. Three kinds of row: reference recitations, learner recordings and synthetic fixtures | `qiraati data validate --manifest ...` |
| `labels_template.csv` | one row per (learner recording, slot): blind labels | `qiraati data validate --manifest ... --labels ...` |

Rows starting `EXAMPLE` are placeholders. The validator refuses them, so replace them with real rows.

## Intake manifest columns

| Column | Required | Values |
|---|---|---|
| `recording_id` | yes | unique |
| `speaker_id` | yes | a pseudonymous reader code (`[A-Za-z0-9_-]`, 3–64 characters). It names the **reader**, never the clip and never a name |
| `reading` | yes | `warsh_azraq` / `shuba_shatibiyya` / `hafs_shatibiyya` (aliases such as `warsh` and `shuba` work) |
| `ayah_key` | yes | `sura:aya` in the reading's **own** numbering (Warsh: Madani) |
| `audio_path` | yes | relative to `--root`. The audio itself is never committed (`.gitignore` covers `/data/`, `/datasets/`, `*.wav`, `*.opus`, `*.parquet`, ...) |
| `source_type` | yes | `reference` (expert recitation) / `learner` (a person being taught) / `synthetic` (a fixture made in this repo) |
| `dataset_id` | yes | an id from `qiraati data catalog`. Learner rows: `own_recording`. Synthetic rows: `synthetic_fixture` |
| `label_status` | no | `unlabelled` (the default; an empty value counts as unlabelled) / `labelled`. Only learner rows can be `labelled` |
| `license` | no | must match the audited licence of `dataset_id` |
| `age_group` | no | `adult` / `child`. Children are split and reported separately |
| `consent_id` | learner rows | a pseudonymous reference to a signed consent record kept outside the repo. It must stay **empty** for reference and synthetic rows: never invent one |
| `kufan_file_key` | Warsh audio on the Hafs grid | the file's Hafs `sura:aya` (EveryAyah and similar sources). It is checked against `warsh_hafs_ayah_map.json` |
| `wajh_badal` | Warsh learner rows | 2 / 4 / 6, as the reader declares for the sitting |

Warsh learner recordings that go on to calibration are also validated by the stricter step-4 collection schema
(`examples/warsh_calibration/`, `calibration_plan.validate_collection`).

## Typical flow

```bash
qiraati data catalog                                          # what may be used, and for what
qiraati data validate --manifest my_manifest.csv              # schema, numbering, licences, consent
qiraati data inspect  --manifest my_manifest.csv --root data/ --out runs/data/inspect.csv   # 16 kHz mono, 0.5-120 s
qiraati data split    --manifest my_manifest.csv --out runs/data/manifest_split.csv          # by reader
qiraati data slots    --reading shuba --ayah 48:10 --csv runs/data/sheet_048010.csv          # blind annotation sheet
qiraati data validate --manifest runs/data/manifest_split.csv --labels my_labels.csv
qiraati data coverage --reading shuba --manifest runs/data/manifest_split.csv --labels my_labels.csv
qiraati data verify-refs --manifest my_manifest.csv --root data/ --out runs/data/refcheck.json  # reference rows only
```

Convert audio before ingesting it: `ffmpeg -i in.opus -ac 1 -ar 16000 out.wav`. `inspect` lists every file that
is not 16 kHz mono, or whose duration falls outside 0.5–120 s.
