# Datasets for Warsh and Shu'bah: selection, intake and the staged plan

**Checked 2026-12-23**, from each publisher's Hugging Face or Kaggle API and card. The same verdicts are in code
(`qiraati.datasets.CATALOG`, printed by `qiraati data catalog`) and are enforced when a manifest is validated.

> **No dataset audited here contains labelled learner tajweed errors for Warsh or Shu'bah.**
>
> - Every candidate holds correct expert recitations (references) or unlabelled ASR audio.
> - qdat_bench has learner labels, but for Hafs only (it is the frozen Hafs calibration set).
> - The only possible source of Warsh or Shu'bah calibration evidence is our own consented learner recordings with
>   blind labels (`docs/ANNOTATION_GUIDELINES.md`).
>
> Until those recordings exist and a reviewer promotes a rule in `qiraati/registry.py`, both readings stay
> `uncalibrated_drill_only`. That means hints only, in practice *and* strict. The calibration gate enforces this as a
> ceiling (`qiraati.gate.maturity_ceiling`): a signed `cal_warsh.json` or `cal_shuba.json` cannot override it.

## Selection matrix

| Dataset | Source | Riwayah fit | Access / licence verdict | Role |
|---|---|---|---|---|
| `zaibihsn/Quranic-Recitation-Data` (requested as `zaibihassan/…`) | Hugging Face | Warsh: one reciter (AbdulBaset AbdulSamad, Warsh); no Shu'bah; 127 other reciters, Hafs and one Duri | **Selected**: open, Apache-2.0 | (a) Warsh reference and alignment warm-up; ayah timing (`.json` / `.pb`). Audio is 48 kHz Opus, so resample to 16 kHz mono |
| EveryAyah Warsh folders (al-Dosary, Yassin al-Jazaery, AbdulBasit) | everyayah.com | Warsh, 3 reciters, Hafs-grid file numbers | **Research only**: no licence stated. Fetched at runtime, cached, never redistributed (as it is today) | (a) Warsh reference and replay; real-reciter evaluation |
| `QUD-Technologies/quranic-universal-ayahs` | Hugging Face | **Shu'bah**: `abdur_rashid_sufi_shubah_qdc`, `saber_abdulhakam_shubah_way2quran`. Warsh: 12 subsets. Also Qalun | **Optional, manual only.** Gated (terms form). QUA Dataset Licence 1.0: features built on it must be free (no paywall or paid tier), no sale or republishing of the data, derived models under the same licence, credit QUD. Not Apache-compatible for bundling | (b) the only Shu'bah reference audio found. Kept apart: own download, own folder, never in the image or in Apache-licensed artifacts. Rows need `--allow-restricted` |
| `zaibihsn/Quranic-Word-By-Word-Audio-Data` | Hugging Face | riwayah not labelled (Muallim and Mujawwad styles) | **Selected**: open, Apache-2.0 | (c) word-level 16 kHz mono baseline for segmentation and word boundaries (`.pb` timing). Never Warsh or Shu'bah evidence |
| `abdulhamedeid/quran-verses-audio-clips` | Kaggle | 12 reciters, riwayah not stated (assume Hafs until checked by ear) | **Selected**: open, CC0-1.0 as stated by the uploader | (c) 16 kHz ayah-level ASR and segmentation baseline with transcripts |
| `obadx/qdat_bench` | Hugging Face | Hafs learners, 5:109 | **Selected**: open, Apache-2.0 (already in use) | Hafs Stage 3 calibration (frozen). No Warsh or Shu'bah |
| `Buraaq/quran-audio-text-dataset` (QURAN-MD) | Hugging Face | Warsh: Husary, Yassin. No Shu'bah | **Excluded**: no licence stated; 36 GB | — (Yassin also overlaps EveryAyah) |
| `abdelrahmanahmed110/quran-audio-dataset` | Kaggle | Hafs, Husary mujawwad | **Excluded**: a third party re-uploaded everyayah audio under CC0, a doubtful licence | Use EveryAyah directly |
| `bigguyubuntu/quran-ayat-speech-to-text` | Kaggle | readers and riwayah not stated | **Excluded**: provenance unclear, 43 GB | Its 16 kHz subset (`abdulhamedeid/…`) is selected instead |
| `quranicdataset/quranic-dataset-v1` | Kaggle | Hafs, 35 reciters | **Excluded**: licence "Unknown" | — |
| `mohammedalrajeh/quran-recitations-for-audio-classification` | Kaggle | not stated | **Excluded**: licence "Unknown"; reciter-identity labels | — |

Ranked by role (free and open only):

- **(a) Warsh reference and alignment:**
  1. Quranic-Recitation-Data (Apache-2.0, one reciter, with timing).
  2. EveryAyah Warsh (three reciters, research-only). Together they give four Warsh voices.
- **(b) Shu'bah reference and alignment:** *no free, open source exists.* QUD is the only Shu'bah audio, and it is
  gated. It is optional, manual and kept separate; Shu'bah replay keeps the Husary fallback on words that read
  identically, with its notice.
- **(c) General 16 kHz mono baseline:**
  1. Quranic-Word-By-Word-Audio-Data (word units, 16 kHz mono, Apache-2.0).
  2. quran-verses-audio-clips (ayah units, 16 kHz, CC0).

Hugging Face metadata could not show sample rates for QUD, because its card returned 401. For Kaggle, formats come
from the descriptions only. `qiraati data inspect` checks every file after download.

## Staged plan (dry run; nothing here trains or promotes)

### Stage 0: intake (in the repo now)

- `qiraati data validate` checks the manifest:
  - `source_type=reference|learner|synthetic`;
  - `label_status` defaults to `unlabelled`;
  - only learner rows from `own_recording` with a consent id can be `labelled`;
  - dataset ids and licences are checked against the catalogue;
  - gated sources need `--allow-restricted`;
  - Warsh Madani numbering and the Hafs-grid file key are checked.
- `qiraati data inspect` checks every file for 16 kHz, mono, 0.5–120 s.
- `qiraati data split` assigns speaker-disjoint train/dev/test, stable under additions. Adults and children, and
  each source type, are split apart.
- `.gitignore` keeps `/data/`, `/datasets/`, `/hf_cache/`, audio (`*.wav *.mp3 *.flac *.opus *.ogg *.m4a *.aac`),
  `*.parquet *.arrow *.pb` and weights (`*.safetensors *.ckpt *.pt *.pth *.onnx`) out of Git.

### Stage 1: alignment and segmentation warm-up (the acoustic model stays frozen)

1. Download the selected open sets into `data/` (ignored by Git). Convert with
   `ffmpeg -i x.opus -ac 1 -ar 16000 x.wav`, then write an intake manifest with `source_type=reference`.
2. Run `qiraati data verify-refs`. Every Warsh reference must come out `confirmed` or `not_distinguishable` on its
   claimed reading; anything `contradicted` or `mismatch` is dropped, whatever its label says.
3. Run the Warsh alignment benchmark (`qiraati/readings/warsh_azraq/RUNBOOK.md` step 3) on the verified references,
   with `--numbering-check`. It reports alignment rejections, boundary error and median madd length per tempo tier.
4. Word-boundary gold:
   - The `.pb` / `.json` timing files of the two zaibihsn datasets are a candidate source of `gold_boundaries.csv`
     (`recording_id, word_index, t_end_s`) for `--gold`.
   - Their schema has not been inspected yet, so no converter is written. Inspect one file before writing it.
   - Word-by-word timing is Hafs-style audio, so it benchmarks segmentation, not Warsh.

**Go / no-go:** the frozen Hafs-trained model aligns adult Warsh references acceptably. If it does not, a Warsh
acoustic backend is a separate project (an `AcousticBackend`, with its own calibration).

Fine-tuning on the open data is **not recommended now**. Four Warsh voices and zero Shu'bah voices are too few
speakers, and fine-tuning would invalidate the frozen Hafs judge's features.

### Stage 2: tempo-normalised madd checks (in the repo now)

- `qiraati/madd_norm.py` re-examines each uncalibrated over-length madd hint against the reader's *own* long-madd
  style:
  - the style is the leave-one-out median of the clip's other long madds, optionally blended with a per-speaker
    prior from earlier clips;
  - it is capped at 2×;
  - natural madds are never relaxed.
- A relaxed hint becomes `uncertain` (`tempo_style`), never "correct".
- The web app keeps a per-browser prior (`madd_scale`). Graded, calibrated Hafs verdicts are not touched.
- Effect on the real-reciter evaluation: `docs/READINESS.md` §5.
- The cap and the overshoot margin are engineering defaults. Step 4's labelled learners, per tempo tier, are what
  may change them, never reference audio.

### Stage 3: `calibration_plan.py` step 4 readiness (blocked on data)

1. **Collect.** Consented learner recordings with `wajh_badal` declared (Warsh), adults and children apart, at least
   30 readers and 300 blind label rows per reading (the gate's thresholds). Planning target per rule group: 10
   readers and 20 errors.
2. **Label.** Blind, per `docs/ANNOTATION_GUIDELINES.md`, with a 20% double-labelled subset. Track coverage with
   `qiraati data coverage`.
3. **Freeze the split.** `qiraati data split` (or `warsh_split` for the sealed hold-out), then commit the split file.
4. **Run.**
   - Warsh: `RUNBOOK.md` step 4 (`validate_collection` → `run_warsh_stage2` → `join_labels` → `calibrate_warsh`, LOSO).
   - Shu'bah: `scripts/colab_calibrate.py shuba --manifest ... --labels ...`.
   - Then `qiraati cal build`.
5. **Review.** A qualified reviewer reads the per-rule report and signs (`qiraati cal sign`). Promotion is then a
   **code change** to `qiraati/registry.py`, reviewed like any other. Only that lifts the maturity ceiling.

## Commands

```bash
qiraati data catalog --csv runs/data/catalog.csv
# Stage 1 (after downloading into data/; nothing is committed)
qiraati data validate    --manifest data/intake.csv [--allow-restricted]
qiraati data inspect     --manifest data/intake.csv --root data --out runs/data/inspect.csv
qiraati data verify-refs --manifest data/intake.csv --root data --out runs/data/refcheck.json
python scripts/colab_warsh_alignment_bench.py --manifest <bench.csv> --backend muaalem --ref-strategy hafs_ayah \
    --compare-ref --numbering-check
# Stage 3 (own learner recordings)
qiraati data slots    --reading warsh --ayah 23:1 --csv runs/data/sheet_023001.csv
qiraati data split    --manifest data/learners.csv --out data/learners_split.csv
qiraati data validate --manifest data/learners_split.csv --labels data/labels.csv
qiraati data coverage --reading warsh --manifest data/learners_split.csv --labels data/labels.csv
```
