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

1. Record a few adult and child readers on the drill ayat; fill `manifest.csv` (CALIBRATION.md schema).
2. Hand-mark word / phoneme boundaries for a subset (two annotators; their agreement is the ceiling).
3. Decide the backend's sifa reference (`MuaalemBackend(model_ref_fn=...)`): the phoneme head ignores it, the
   ghonna / qalqla heads do not. Compare at least two choices on the marked subset.
4. Run `qiraati.warsh_stage2.run_warsh_stage2(manifest, backend)`; read `stage2_clips.csv`:
   `alignment_rejected`, `frames_per_token`, `align_ll_per_frame`, `tempo_tier`, per adult / child.
5. Report boundary error (median, % within 20 ms), rejection rate and alignment likelihood **separately for adults
   and children and per tempo tier**, with bootstrap intervals over readers. Never pool them.

Go / no-go for calibration: the frozen Hafs-trained model aligns Warsh audio acceptably for adults; children are
reported, not tuned for. Otherwise a Warsh backend is needed (it plugs in as an `AcousticBackend`).

## 4. Calibration (`judge_warsh_v1.json`), after 1–3

```python
from qiraati.warsh_stage2 import run_warsh_stage2, join_labels, warsh_split
from qiraati.calibration import calibrate_warsh
s2 = run_warsh_stage2(manifest, backend)                       # runs/warsh_azraq/<UTC>-<commit>/
rows = join_labels(s2["long"], s2["clips"], manifest, labels)   # blind only, unsure / Tier C dropped
split = warsh_split(manifest)                                   # freeze and commit this before fitting
calibrate_warsh(s2["long"], s2["clips"], s2["meta"], out_dir="runs/warsh_azraq/stage3_dev",
                k="loso", rows=rows, split=split, part="dev")
# once, after the dev judge is final:
calibrate_warsh(..., split=split, part="holdout", unseal=True)  # leaves HOLDOUT_OPENED.txt
```
Then the per-rule report (adults / children / tempo tier, with intervals) goes to the reviewer. Only a reviewed
promotion changes a rule's status in `qiraati/registry.py`. Tier C (lam taghliz, ra, taqlil) and two-hamza tashil
are not calibrated in v1.
