# Audit: tajweed_eval on qdat_bench (5:109), run of 2026-12-09

Line numbers refer to release 0.4.0; the section "Run of 2026-12-10" below is for 0.4.1 and corrects two claims. "Verified here" means a test reproduces the bug and passes after the
fix. "Needs Colab" means the fix is in, but only the real phonetizer, model or dataset can confirm it.

## Bugs found

| # | Bug | Where | Status |
|---|-----|-------|--------|
| 1 | **Character→phoneme drift.** On the qdat chunk, quran-transcript's mapped positions drift by −4 phonemes from some point onward: ikhfa on أَنتَ maps to `كَء` and the tashdeed of عَلَّـٰمُ to `تَع` (your probe: `ن:32-35`, `ل:39-41`). The real targets `ںںں` and `لل` start 4 later. Every slot after the drift point was affected; spans that the search tolerance covered (noon moshaddadah, the madds, qalqala) hid it. The guard below now catches and repairs it. Which quran-transcript rewrite loses the 4 positions is not identified: running the library here was blocked, and a reading of its source did not settle it. Worth reporting upstream with the probe table. | origin upstream; we consumed it in `text/reference.py::_phonetize` (l. 92) | Guard in `text/mapping_check.py::check_mappings` (l. 49), called at `reference.py:98`. Verified here (−4/−2/+2/+3 injected drift repaired, clean layers untouched, unexplained drift logged at ERROR, not patched); needs Colab for the real layer |
| 2 | **separate_madd truth ignored the stop at the pause mark.** 5:109 has ۖ after لَنَآ. A reader who stops there reads a natural madd at a stop (correct at 2). The tagger already made that slot `madd_tabii` with allowed {2}, but the truth was a fixed rule (`y == 4`, then `y in {4,5}`), so every stopping reader was counted wrong while the scorer, rightly, scored them correct. This is the likeliest cause of the 0.965 → 0.877 drop, and possibly of part of the "25% read qasr". | `runner/stage3.py::QDAT_TRUTH` (l. 23), `labelled_rows` (l. 60); slot map `runner/stage2.py:52` | Truth `"allowed"` = the label is in the allowed set of the slot actually detected (`is_correct`, l. 47). Verified here (simulator: 20% stop readers). The `labels_by_rule` column of the consistency table shows the real split on Colab |
| 3 | **Stage 2 and Stage 3 AUCs measured different things.** Stage 2's quick AUC for separate_madd took positive = 5–6 harakat (14 clips), oriented on the same data; Stage 3 took error = outside the truth set. | `runner/stage2.py::QDAT_5_109.checks` | Consistency guard `eval/consistency.py::consistency_report` (l. 24) recomputes the raw AUC under the Stage 3 truth and flags drops > 0.03 with per-fold spread |
| 4 | **Family borrowing broke per-rule guarantees.** A rule too small for α took its threshold from the whole family's pool (aared from tabii + monfasel), inflating aared's FR to 6.2%. In `assess()` an *uncalibrated* rule (muttasil) was flagged from aared's pool. | `judge/conformal.py::LEVELS` (l. 27) | Rules are graded only on their own pool; a rule too small for α rejects only above its own maximum (FR ≤ 1/(n+1) ≤ `alpha_cap`, reported as `alpha_eff`; `_reject_side`, l. 171). Uncalibrated rules → `uncertain / rule_not_calibrated`. Family borrowing is opt-in (`borrow_family`). Verified here |
| 5 | **`t_reject = inf` for qalqala** (n_ok 98 < 99 at α = 1%) | same | Same fix; simulator caught 0 → 0.55–0.66. Verified here |
| 6 | **Calibration and test scores came from different models.** Calibration used inner-fold models; test used a refit on all data, which scores more confidently. That breaks exchangeability. | `judge/judge.py::_score` (l. 111) | Test scores are the mean of the inner-fold models (`score_mode="cross"`) |
| 7 | **Madd feature set fixed by hand.** Choosing it on the whole dataset would leak. | `judge/judge.py::fit` (l. 136) | Chosen per training fold by inner speaker-grouped AUC from `MADD_CANDIDATES` (`runner/stage3.py:31`), smallest set on ties. Leakage test added |
| 8 | **`truncated_end` too broad.** At first a clip-level flag dropped every terminal slot. The first slot-level version tested only "decayed versus the 40 ms before", and before a final qalqala that window is the silent closure, so a decaying burst looked like it was still rising. | `features/quality.py::end_is_loud` (l. 32), `slot_truncated` (l. 46), `clip_flags` (l. 64) | Cut = the last 20 ms are within 10 dB of the speaker's voiced level *and* within 6 dB of the final 100 ms peak. A slot is flagged only if its tokens are pushed into the final frames. Verified here with a synthetic closure–burst–decay envelope; needs Colab for the 21 clips |
| 9 | **99:7 iwad slot covered the deleted carrier alif** instead of the tanween that quran-transcript turns into the alif | `rules/tagger.py` (l. 129) | Fixed earlier, test kept |
| 10 | **A missing slot pattern was silent until Stage 3.** | `features/extract.py` (l. 137) | Fallback anchored on the slot's own letter, marked `span_fallback`. Colab tests now require a fallback rate of 0 on the golden set and the qdat chunk (`test_slot_spans_hold_their_phonetic_targets`) |

## Why clip_false_alarm cannot reach ≤ 0.044 at α = 1%

The clip-level false alarm is P(at least one of a clean clip's ~9 judged slots is flagged). With independent
slots at FR = 1%, it is 1 − 0.99⁹ ≈ 8.6%; the observed 6.4% is already lower, thanks to uncertain and not-judged
slots. Getting to ≤ 4.4% means a per-slot α near 0.5%, which needs ≥ 199 correct calibration examples per rule. On
qdat (~100–130 per rule in a training fold) that leaves most rules with no reject threshold, so `caught` falls
to about 0. `stage3_alpha_tradeoff.csv` shows the curve on real data (simulator: α = 0.005 → clip FA 1.9% and
qalqala caught 0; α = 0.01 → 4.1% and 0.55). This is a product decision between fewer false flags and more errors
caught. A modelling fix cannot remove the trade-off; more calibration data per rule can.

## Children (n = 9)

No child calibration set exists, and none is faked (no pitch-shifting). Children get graded verdicts only where the
shift-robust thresholds allow it. Everywhere else the API returns `decision: "practice_hint"`, `graded: false`,
with the adult threshold's reading of the score as an explicit unvalidated hint (`api.py::to_api`, l. 40). To grade
children, collect ≈100 labelled child readings per rule (FR 1% needs n ≥ 99 per pool).

## Still open

- Confirm on Colab that the guard repairs the real −4 drift (the probe cell shows `status = ok` for أَنتَ and
  عَلَّـٰمُ) and run `scripts/scan_mappings.py` over all 6,236 ayat before relying on other surahs.
- `word_letter_conf` (the screen that suppresses a word's verdicts when its letters look wrong) is uncalibrated.
- The qdat label semantics marked *(verify)* in `runner/stage3.py`.

## Run of 2026-12-10 (Colab, 159 clips): what it showed, and corrections

**Correction 1: the pause-mark explanation of separate_madd was mostly wrong.** Only 2 readers stopped after
لَنَآ (`labels_by_rule`: `madd_monfasel {2: 31, 3: 16, 4: 89, 5: 8, 6: 6}; madd_tabii {2: 1, 3: 1}`). The fix stays
(it is the right truth), but it explains about 2 of 152 clips. The AUC of 0.873 comes from the error set itself:
31 readers at 2 harakat, 16 at 3 and 6 at 6. A 3 sits one harakah from a correct 4. The new
`auc_by_error_value` column separates the easy errors (2, 6) from the hard one (3). Separately, 31 readers using
qasr (2) is consistent with the Tayyiba qasr path of Hafs (`HAFS_TAYYIBA_QASR`). Whether qasr counts as an error
is a profile decision, not a modelling one.

**Correction 2: the drift is a displaced block, not a constant shift.** The probe's char maps put `ن` of إِنَّكَ
at 27–31 (correct) and ٱلْغُيُوبِ at 55–61 (correct), while every character from `ك` of إِنَّكَ through عَلَّـٰمُ
sits 4 positions early. Each character's mapped *length* is correct, so the guard now first rebuilds positions as
a running sum of lengths (`text/mapping_check.py::from_lengths`) and only then tries offset repair. The run
showed the 0.4.0 guard found the drift (12 → 4 mismatches) but refused to apply it because of 4 residual anchors.
The residual anchors are now logged with their phoneme context, and the lam of the article is accepted as any sun
letter (a likely source of false mismatches). `test_the_observed_qdat_displacement_is_rebuilt_exactly`
reproduces the Colab numbers and restores every slot to `ok`. The 34 Colab test failures were the new guard
tests finding mapping errors in other golden ayat (99:7, 30:4, 30:59, 105:4, 1:7, 2:4, 103:3, 106:1, 112:1); the
`mapping_audit` notebook cell shows which remain after the length rebuild.

**New bug: folds were grouped by clip, not by reader.** The run used `speaker_column: id`. qdat_bench's
`original_id` points at the original qdat, whose file names are `<reader>_<take>.wav`, and the card says 161
readers × 10 clips. The same reader can therefore sit in training and test at once. `runner/stage2.py::load_qdat`
now maps `original_id` → reader (`qdat_speakers`), falling back to the clip id with a logged warning.

**Confirmed from the dataset card:** `noon_mokhfah_len` 0 = plain noon, 1 = partial, 2 = complete (the truth
y == 2 is right; 90 of 155 learners did not do ikhfa). `noon_moshaddadah_len` 0 = partial, 1 = complete.
`qalqalah` 1 = present.

**Environment:** the run had no GPU (`cuda: False`), so the model took 13.3 s per clip (median; p95 21.1 s). Feature
extraction took 0.66 s and judging 0.15 s.

**Clip false alarm (real data):** α = 0.005 gives 1.7% clips flagged but catches 4.5% of errors (qalqala 0);
α = 0.01 gives 7.5% and 42.8%; α = 0.02 gives 10.1% and 43.2%. The ≤ 4.4% gate and useful error detection cannot
both hold at this calibration size. `--tradeoff` now includes 0.0075.

## 0.5 (decisions of 2026-12-10) and edge cases found while building it

- **Strict spans now fail closed.** Any ayah where the length rebuild cannot repair quran-transcript's mapping
  shows up as `not_judged / reference_mismatch` instead of scoring a neighbour's sound. Expect lower coverage in
  such ayat until upstream is fixed. `scripts/scan_mappings.py` measures how many.
- **The Name's madd is the one exception to strict spans:** quran-transcript places its unwritten alif after the
  doubled lam's span.
- **The child tier counts every child, including those with no wrong reading** (T = ∞). Counting only children
  with errors dropped n to 8 on simulated data and switched the tier off: floor(0.1 × 9) = 0.
- **The child tier cannot be cross-validated on qdat.** A training fold holds 7–8 children, so k = 0 and the tier
  is off in CV; `child_tier_in_cv` reports this. Its 0.10 bound rests on all 9 children. At β = 0.10, about 19
  children would allow cross-validation.
- **Children are never rejected.** Before 0.5 a robust child reject was theoretically possible; now every child
  reject becomes uncertain or a hint.
- **The tempo gate bounds (0.10–0.50 s harakah) and the ordinal priors** (sd = 0.25 + 0.15 n, likelihood
  temperature 3) are fixed design values *(verify against slow tahqiq recordings)*. The in-fold feature choice
  decides whether the ordinal features are used at all.
- **A judge fitted under other Stage 1/2 rules is flagged in `assess()` notes:** the thresholds were set on other
  scores. The judge from the 0.4.x run must be refitted.
- **Old Stage 2 CSVs** use the flag `no_hypothesis_span`; it is still gated (`LEGACY_NO_HYPOTHESIS`).
