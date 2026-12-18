# Warsh runbook: sign-off, Colab checks, alignment benchmark, calibration

Every Warsh rule stays `uncalibrated_drill_only` until steps 1 and 4 are done **and** a reviewer promotes it.
`dabt.SIGNED` is the release gate. Hafs (`judge.json`, `baselines/hafs_v1`) is never touched; check with
`python scripts/freeze_hafs.py --check` before every commit.

## 1. Reviewer sign-off (no audio needed)

Record decisions in the sign-off tables of `DABT.md`. Slot counts are over the whole Warsh text.

- [ ] Dabt rules R1–R12 and the site table (202 naql-badal, 962 ibdal): `DABT.md`
- [ ] Taqlil: dhawat al-ya fath/taqlil (1,194); ru'us al-ay in suras 20 53 70 75 79 80 87 91 92 93 96 taqlil only
      (199; endings in ها?); no printed taqlil sign (75 + 30); particles على إلى حتى لدى never inclined
- [ ] Badal: qasr words إسرائيل, يؤاخذ (43); sakin sahih before the hamza (76); khulf آلآن ×2, عاداً الأولى
- [ ] Ra: foreign names heavy (115); both-reading words ذكرا سترا امرا وزرا حجرا صهرا اصرا (54); light at a stop
      after a taqlil alif (47)
- [ ] Two hamzas in one word tashil only (13); lam taghliz with taqlil (3); leen mahmuz qasr words
- [ ] Drill ayat: `drills/drill_ayat.json` (37 items / 34 ayat)

## 2. Colab: the model can score every Warsh sequence

```bash
!git clone https://github.com/KhaledMohsenAlenna/qiraati-ai.git && cd qiraati-ai && pip install -q -e ".[test]"
!pip install -q quran-muaalem quran-transcript soundfile
!python scripts/colab_warsh_vocab_check.py --all --json runs/warsh_vocab_check.json
```
Pass: exit code 0 (no MISSING token, no phonetizer error). Locally the same script runs with `--synthetic`.

## 3. Colab: alignment benchmark (adult vs child), before any calibration

Script: `scripts/colab_warsh_alignment_bench.py`. It writes `runs/warsh_azraq/<UTC>-<commit>/` with `bench_clips.csv`,
`bench_madd.csv`, `bench_summary.csv`, `numbering_report.json`, `decision.md` / `.json` and `MANIFEST.json`.

```bash
# local / CI dry run (synthetic adults, children and a reader too fast to align; no model, no audio)
python scripts/colab_warsh_alignment_bench.py --synthetic

# Colab, public adult references (internal research only), frozen quran-muaalem:
!pip install -q quran-muaalem quran-transcript librosa
!python scripts/colab_warsh_alignment_bench.py --manifest examples/warsh_calibration/alignment_bench_everyayah.csv \
    --backend muaalem --ref-strategy hafs_ayah --compare-ref --numbering-check

# Colab, own recordings with hand-marked boundaries (recording_id, word_index, t_end_s):
!python scripts/colab_warsh_alignment_bench.py --manifest my_bench.csv --gold gold_boundaries.csv \
    --backend muaalem --ref-strategy hafs_ayah --compare-ref --numbering-check
```

1. Extend the bench manifest: EveryAyah rows need `kufan_file_key`, because their files are numbered on the Hafs
   grid. `--numbering-check` drops any clip whose file does not hold exactly its Warsh ayah, and lists it in
   `numbering_report.json`.
2. Hand-mark word ends for a subset (two annotators; their agreement is the ceiling).
3. Sifa reference (`model_ref_fn`): `--compare-ref` also runs a control reference and reports the mean change in
   the ghonna head. Near zero means any strategy will do. Clearly above zero means sifa-head features stay out of
   Warsh v1 until a Warsh reference exists. Phoneme-head numbers (frames, boundaries, madd durations) do not depend
   on it.
4. Read `bench_summary.csv`: one row per age_group x tempo_tier (never pooled), giving clips, readers, alignment
   rejections (`alignment_guard`), median alignment log-likelihood per frame, median boundary error with a 95%
   bootstrap interval over readers, share within 20 ms, and median madd length in harakat.

Go / no-go for calibration: the frozen Hafs-trained model aligns Warsh audio acceptably for adults; children are
reported, not tuned for. Otherwise a Warsh backend is needed (it plugs in as an `AcousticBackend`).

## 4. Calibration (`judge_warsh_v1.json`), after 1–3

Templates: `examples/warsh_calibration/` (manifest, labels; their README lists every rule). Validate first; nothing
runs on a collection with problems:

```python
import pandas as pd
from qiraati.readings.warsh_azraq import calibration_plan as CP
manifest = pd.read_csv("manifest.csv", dtype=str).fillna("")
labels = pd.read_csv("labels.csv", dtype=str).fillna("")
assert CP.validate_collection(manifest, labels) == []           # readers, numbering, consent, slot ids
labels = labels[CP.calibration_eligible(labels)]                # blind only; unsure / Tier C / two-hamza out
```

```python
from qiraati.warsh_stage2 import run_warsh_stage2, join_labels, warsh_split
from qiraati.calibration import calibrate_warsh
s2 = run_warsh_stage2(manifest, backend)                       # runs/warsh_azraq/<UTC>-<commit>/
rows = join_labels(s2["long"], s2["clips"], manifest, labels)   # blind only, unsure / Tier C dropped
assert CP.validate_joined(rows) == []                           # tempo tier and adult / child on every row
split = warsh_split(manifest)                                   # freeze and commit this before fitting
calibrate_warsh(s2["long"], s2["clips"], s2["meta"], out_dir="runs/warsh_azraq/stage3_dev",
                k="loso", rows=rows, split=split, part="dev")
# once, after the dev judge is final:
calibrate_warsh(..., split=split, part="holdout", unseal=True)  # leaves HOLDOUT_OPENED.txt
```
Then the per-rule report (adults / children / tempo tier, with intervals) goes to the reviewer. Only a reviewed
promotion changes a rule's status in `qiraati/registry.py`. Tier C (lam taghliz, ra, taqlil) and two-hamza tashil
are not calibrated in v1.
