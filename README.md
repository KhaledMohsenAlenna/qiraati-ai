# Qiraati (قراءاتي): multi-riwayah Quran recitation assessment

Rule-by-rule tajweed assessment of recorded recitation. Every verdict has a calibrated error bound or none at all.
A frozen, calibrated **Hafs** baseline sits beside the full **Warsh 'an Nafi' (al-Azraq)** rule set, which is
tagged but not yet calibrated, on one shared engine.

![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)
![Fast tier](https://img.shields.io/badge/pytest%20fast-432%20passed-2ea44f)
![Slow tier](https://img.shields.io/badge/pytest%20slow-438%20passed%20%2B%201%20fixed-2ea44f)
![Hafs v1](https://img.shields.io/badge/Hafs%20v1-frozen%20%26%20calibrated-1f6feb)
![Warsh Azraq](https://img.shields.io/badge/Warsh%20Azraq-drill--only%20(uncalibrated)-d29922)

> Test badges show local runs (no CI yet). Last full slow run (1 h 04 min): 438 passed, 1 import-boundary failure,
> since fixed and re-verified on its own.

**Contents:** [Architecture](#architecture) · [Hafs vs Warsh](#hafs-vs-warsh) · [Quick start](#quick-start) ·
[Roadmap & sign-off](#roadmap--reviewer-sign-off) · [Key documents](#key-documents) ·
[Technical reference](#technical-reference-the-tajweed_eval-engine)

## Architecture

```mermaid
flowchart LR
    subgraph T["Text layer"]
        H["Tanzil Hafs text"]
        W["KFGQPC Warsh text<br/>(verbatim, SHA-256 pinned)"] --> D["dabt.py<br/>Maghribi dabt → core conventions<br/>R1–R12 + site table"]
    end
    subgraph R["Rules layer"]
        S["Shared Hafs v1 rules<br/>noon/meem sakinah, ghunna, qalqala,<br/>shared madd, idgham, lam, wasl"]
        X["Warsh ReadingRule layer<br/>naql, badal, taqlil, Azraq ra,<br/>lam taghliz, hamza, silah, leen"]
    end
    subgraph O["Output"]
        J["Hafs: conformal judge<br/>calibrated verdicts (schema v1)"]
        Q["Warsh: drill-only slots<br/>no colour, no grade, never red"]
    end
    H --> S --> J
    D --> S
    D --> X --> Q
    S -. "same core rules,<br/>34,763 / 34,763 words" .-> Q
```

The core engine (`tajweed_eval`) never imports the reading layer (`qiraati`). Readings plug in through a tagger
lookup table, a `Phonetizer` interface and `ReadingRule`, and an import-boundary test enforces this. Hafs has its own
frozen judge (`judge.json`); a reading other than Hafs can never be served from it.

## Hafs vs Warsh

| | **Hafs 'an 'Asim (Shatibiyya): v1 baseline** | **Warsh 'an Nafi' (al-Azraq): full rule set** |
|---|---|---|
| Status | Frozen & calibrated (`baselines/hafs_v1`, SHA-256 pinned) | Uncalibrated, **drill-only**, pending reviewer sign-off |
| Text | Tanzil Uthmani | KFGQPC Warsh v0.10, 6,214 ayat (Madani count), verbatim + provenance |
| Rules | 44 (25 core + 19 extended) | Shared core rules, plus 9 Warsh `ReadingRule`s and Warsh madd lengths |
| Shared-rule agreement | n/a | **34,763 / 34,763** identical-context words tagged exactly as Hafs |
| Dabt mapping | n/a | 19 named rules; spelling agreement with Hafs 54.5% → 79.4% |
| Benchmark | qdat_bench 5:109: 159 speakers, 1,431 slots; AUC **0.970**, macro F1 **0.953**, FR **0.006**, FA **0.074**, coverage **0.767** | none yet (no Warsh phonetic layer, no labelled data) |
| Verdicts | `correct` / `needs_correction` with conformal bounds; children never red | tagged slots only: never scored, never red |

Warsh slots over the whole text (each ayah read whole, stopping at its end):

| Warsh rule | Slots | Allowed values (default) |
|---|---:|---|
| `warsh.naql` (vowel transfer, hamza dropped) | 3,482 | naql; tahqiq at ibtida |
| `madd_badal` | 1,750 | 2/4/6, one length per recitation (1,631); qasr exceptions (119) |
| `madd_muttasil` / `madd_monfasel` | 2,260 / 2,530 | 6 |
| `warsh.silat_mim_jam` | 877 | 6 |
| `warsh.leen_mahmuz` | 227 | 4/6 |
| `warsh.ra` (Azraq tarqiq / tafkhim) | 12,402 | by context and exception lists |
| `warsh.lam_taghliz` | 277 | taghliz; both where a reading allows |
| `warsh.taqlil` (taqlil / imala) | 1,956 | by class: dhawat al-ya, dhawat al-ra, ru'us al-ay, طه |
| `warsh.ibdal` (single hamza) | 962 | ibdal |
| `warsh.hamzatain` (two hamzas) | 77 | tashil / ibdal |
| `warsh.idgham_farshi` | 20 | idgham |

Tests: **432 fast** on Windows (~2 min); slow tier ~1 h. The Warsh layer alone has 60+ golden tests
(`test_warsh_*.py`).

## Quick start

```bash
git clone https://github.com/KhaledMohsenAlenna/qiraati-ai.git && cd qiraati-ai
pip install -e ".[test]"                 # Python >= 3.10
pip install "quran-transcript>=0.7"      # optional: Hafs phonetic layer + Hafs cross-checks

pytest -q                                # fast tier (default locally, ~2 min)
pytest -q --tier slow                    # + cross-validated calibration, whole-Quran sweeps (~1 h on Windows)
pytest -q --tier all                     # + GPU / model tests (the default on Colab)
python scripts/freeze_hafs.py --check    # Hafs v1 baseline still byte-identical?

qiraati --version
qiraati riwayahs                         # profiles and their judge artifacts
```

Warsh in the explicit drill mode:

```python
from qiraati.readings.warsh_azraq.text import build_warsh_drill_reference
from tajweed_eval.rules import WARSH_AZRAQ
from tajweed_eval.rules.extended import tag_all

ref = build_warsh_drill_reference(23, 1)           # Warsh (Madani) numbering: قَدَ اَفْلَحَ اَ۬لْمُومِنُونَ
for s in tag_all(ref, profile=WARSH_AZRAQ):
    print(s.rule.value, ref.words[s.word], sorted(map(str, s.allowed)))
```

Heavy runs (Stage 2 audio, Stage 3 calibration, Warsh calibration) go to `runs/<profile>/<UTC>-<commit>/` with a
`MANIFEST.json`, locally or on Colab (`QIRAATI_RUNS_ROOT`): `python scripts/run_stage3_colab.py --synthetic`.
The notebook runner is `notebooks/tajweed_pipeline.ipynb`.

## Roadmap & reviewer sign-off

| Item | State |
|---|---|
| Hafs v1 freeze, guardrails, test tiers, run manifests | ✅ done |
| Reading layer: dispatch, `Phonetizer`, `ReadingRule`, registry (Hafs, Warsh, 18 planned riwayat of the Ten) | ✅ done |
| Warsh text, provenance, licence note, drill ayat (37 items / 34 ayat) | ✅ done · drill ayat **pending review** |
| Warsh dabt mapping R1–R12 + derived site table | ✅ implemented · **pending sign-off** ([DABT.md](qiraati/readings/warsh_azraq/DABT.md)) |
| Warsh rule set (shared + 9 Warsh rules) | ✅ tagged · `(verify)` items in [rules_registry.py](qiraati/readings/warsh_azraq/rules_registry.py) **pending review** |
| Warsh phonetic layer (hypotheses for Warsh rules) | ⏳ next |
| Warsh alignment benchmark, labelled data, `judge_warsh_v1.json` calibration | ⏳ planned: until then Warsh stays drill-only |
| Further riwayat (Qalun first) via the same plug-in pattern | ⏳ planned |

The Warsh text is used for internal research and academic evaluation; check with KFGQPC before any public
redistribution ([source.json](qiraati/readings/warsh_azraq/data/source.json)).

## Key documents

- [WARSH_RULES.md](qiraati/readings/warsh_azraq/WARSH_RULES.md): every Warsh rule, how it is tagged, and its judging status
- [DABT.md](qiraati/readings/warsh_azraq/DABT.md): the KFGQPC dabt mapping, checks, and sign-off table
- [rules_registry.py](qiraati/readings/warsh_azraq/rules_registry.py): Warsh allowed values and exception lists
- [drill_ayat.json](qiraati/readings/warsh_azraq/drills/drill_ayat.json): reviewer drill set
- [docs/](docs/README.md): documentation index · [AUDIT.md](AUDIT.md): engine audit notes
- Hafs freeze: [baselines/hafs_v1](tajweed_eval/eval/baselines/hafs_v1/MANIFEST.json)

---

## Technical reference: the `tajweed_eval` engine

Recitation assessment on top of quran-muaalem, in six layers: `text → rules → acoustic → features → judge → eval`.
**Stage 1: `text/`, `rules/`. Stage 2: `acoustic/`, `features/`. Stage 3: `judge/`, `eval/` metrics, `assess()`.**
`runner/` and `notebooks/` wire them together.

```bash
pip install -e ".[test]"
pytest -q                                   # golden suite: Uthmani layer only, no model needed
pip install "quran-transcript>=0.7"         # then the phonetic-layer tests and the whole-Quran smoke test run too
pytest -q
```

In Colab, check that upgrading `quran-transcript` doesn't break `quran-muaalem` (it pulls its own version): run
`pip show quran-transcript` before and after. If they conflict, keep the version muaalem needs: only the cross-check
test needs ≥ 0.7, and it skips itself when the library lacks it.

```python
from tajweed_eval.text import build_reference
from tajweed_eval.rules import tag, group_overlaps

ref = build_reference(5, 109, pause_after=(10,))        # read 5:109 stopping after لَنَآ
for v in ref.pause_variants:
    slots = tag(ref, v.first_word, v.last_word, v.stop)
    groups = group_overlaps(ref, slots)
```

## Stage 2 on Colab: notebook + package

Logic lives in the package; `notebooks/tajweed_pipeline.ipynb` is a thin runner with `%autoreload 2`. Upload this zip
to `/content`, open the notebook, select a GPU runtime and Run all. The cells are: setup & autoreload, tests, Stage 1
rule tagging & overlap preview, Stage 2 (a synthetic plumbing check, then qdat_bench on the real model) and
diagnostic tables. Edit any file under `tajweed_eval/` and rerun a cell. After editing dataclasses or enums
(`rules/types.py`, `text/`), rerun from the Stage 1 cell down.

The same run without the notebook:
```bash
pip install quran-muaalem quran-transcript datasets soundfile librosa
python scripts/run_stage2_colab.py --out stage2_out          # add --limit 20 for a quick pass
```
Both call `tajweed_eval.runner.stage2.run_qdat`. It writes `stage2_long.csv` (clip x slot), `stage2_clips.csv`,
`stage2_wide.csv` (clip, with the qdat labels joined) and `stage2_diagnostics.txt` (passage choice, pauses, tempo
tiers and the fitted tier-2 scale, F0 by age group, flags, quick AUCs next to the notebook baselines). Model outputs
are cached in `stage2_cache/` by `audio_hash:model_version:rules_version`. A clip that fails is recorded in
`stage2_clips.csv` (`error`, `traceback`) and the run goes on.

`runner/` only wires the layers together and builds tables: `stage1.preview()` (slots and overlap groups per
chunk), `stage2.process_clip()` (passage → pauses → chunks with their stop and start rules → features; chunks
borrow the whole passage's tempo as their prior) and `demo.py` (a synthetic 85:1 benchmark with hand-written
phonetic layers that runs the same path with no model, used by the tests and the notebook).

Stage 2 pieces: `acoustic/padding.py` (400 ms room tone, 10 ms crossfade), `ctc.py` (Viterbi, forward-backward,
likelihoods), `passage.py` (chunk selection by CTC likelihood, pause detection, pause-to-word assignment),
`tempo.py` (tier 1 light syllables, tier 2 short vowels, tier 3 prior), `signal.py` (F0 bounds from the speaker's
median, voiced extent, 2 ms burst cues relative to the speaker), `boundaries.py` (closure anchored on the burst,
energy drop for sonorants, alignment otherwise), `features/` (edits of the reference tokens as hypotheses, joint
scoring of overlapping groups, quality flags before scoring).

## Stage 3: judge, calibration, assess()

```python
import tajweed_eval
a = tajweed_eval.assess("reading.wav", (5, 109, 7, 14), judge="stage3_out/judge.json", age=34)
a.verdicts[["word_text", "rule", "verdict", "score", "reason", "root_cause"]]; a.feedback()
judge.update_threshold(verdict_row, "correct")        # ACI step from a reviewer's label after launch
```
- **Gating** (`judge/gating.py`): `truncated_end`, `truncated_start`, `unaligned_edge`, `no_hypothesis_span` and
  `low_alignment_conf` (plus `tempo_prior_only` and `boundary_low_conf` for durations) make a slot `not_judged`
  before it is scored. Gated slots never enter a calibration pool.
- **Scorers** (`judge/scorers.py`): one L2 logistic model per family (madd, tashdeed, ghunna identity, ghunna sifa,
  qalqala) over the Stage 2 values. Qalqala fuses `qal_frac`, the hypothesis likelihoods and the 2 ms burst cues.
  A family with too few examples uses a fixed prior score.
- **Thresholds** (`judge/conformal.py`): three-way split conformal per rule × tempo tier, with FR ≤ α and FA ≤ β.
  A small stratum borrows from its rule, then its family, never across families. Pools are adult-only and use
  cross-fitted scores.
- **Children**: adult pools at the Cauchois et al. robust level g⁻¹(1−α). The radius ρ is the χ² divergence of the
  children's conformal p-values from uniform (90th bootstrap percentile over child speakers). No pitch-shifted or
  synthetic calibration. When the robust level reaches 1 the verdict is `uncertain` ("robust child margin").
- **ACI**: `update_threshold(verdict, reviewer_label)` applies α_t ← α_t + γ(α − miss) per stratum (Gibbs & Candès).
- **Attribution** (`judge/attribution.py`): letter > identity > sifa > duration within an overlap group. A word whose
  consonants align poorly (`word_letter_conf` < 0.35, an uncalibrated screen) suppresses the word's verdicts.
- **Tier-2 tempo**: `judge/tempo_fit.py` fits harakah ÷ median vowel interval on the training folds' tier-1 clips,
  replacing the 1.6 placeholder.
- **Evaluation** (`eval/metrics.py`, `cv.py`, `regression.py`): speaker-grouped 5-fold × 10 seeds, with children
  spread across folds. Reports FR, FA, caught, coverage (Wilson intervals on the real n), AUC (speaker-cluster
  bootstrap), macro F1 on decided slots, forced F1 (the notebook's convention) and the effective n, for adults and
  children separately. A comparison against the notebook baselines follows.

```bash
python scripts/run_stage3_colab.py                 # uses stage2_out/ (or runs Stage 2 first); writes stage3_out/
python scripts/run_stage3_colab.py --synthetic     # simulated qdat-shaped rows (eval/simulate.py): plumbing only
```
Outputs `judge.json` (scorers, pools, tier-2 scale, child radius, config), `stage3_oof.csv`, `stage3_report.csv`,
`stage3_regression.csv` and `stage3_summary.txt`.

## Known limits (Stage 3)
- The qdat truth definitions in `runner/stage3.py` (`QDAT_TRUTH`) copy the notebook: madd lengths against the
  moshaf's choice (4), so a valid Hafs monfasel of 5 counts as wrong there *(verify against the dataset card)*.
- FR ≤ 1% needs ≥ 99 correct scores in a pool, so most rules calibrate at the rule or family level. With 9
  children, child rejects are rare by design.
- The letter screen (`LETTER_MIN`) is uncalibrated until letter-error labels exist.
- The final judge's thresholds come from cross-fitted scores, while its scorers are refit on all adults (the usual
  cross-conformal approximation).
- `forced_F1` has no interval (F1 is not a proportion).

## 1.0.0: M1-M5 in one release

- **M1, all 44 Hafs rules** (`rules/catalog.py`, `rules/extended.py`, `rules/upstream.py`): the 25 core rules are
  tagged exactly as before (`tag()`, same slots and overlap groups, so the M0 baseline stays comparable); 19 extended
  rules come from `tag_all()`: izhar halqi / shafawi, idgham bila ghunna, mutamathilain / mutajanisain /
  mutaqaribain, lam shamsiya / qamariya, hamzat al-wasl, iltiqaa al-sakinayn, waqf forms, the four saktat, tasheel
  (41:44), imalah (11:41), ibdal-or-tasheel (آلذكرين، آلآن، آلله: both allowed), tafkheem / tarqeeq, qalqala akbar,
  ishmam. Every rule has a measure (duration / identity / sifa / none) and a tier ceiling. quran-transcript's 36
  rule types are mapped onto them; their pivots are re-placed through our repaired mappings and cross-checked
  against our tagger (99% agreement on the golden chunks). The whole Mushaf (6,236 ayat, waqf and wasl) tags
  without a crash and every rule occurs.
- **Waqf / wasl** (`text/waqf.py`, `acoustic/waqf.py`): at each permitted stop (pause marks; quran-transcript's text
  has none, so `KNOWN_MARKS` supplies them for the benchmark ayat) P(waqf) combines the CTC likelihood of both
  readings with the silence at the word end; a stop the pause detector missed is added at P >= 0.9.
  `clips.waqf_decisions` records every decision.
- **M2, reading integrity** (`features/integrity.py`): per word, the greedy heard string is compared with the
  reference on its letter-and-haraka skeleton, confirmed by a likelihood-ratio test (> 4 nats) and by the
  insertion path of `acoustic.ctc.viterbi_insertions`; explain_error classifies it when installed. A failing word
  is `lahn_jali`: its slots are `not_judged` (never red) and the API reports the word with an Arabic message.
  Phoneme-identity hypotheses for the 20 identity rules are edits of the reference (`features/extended.py`).
- **M3, measurements** (`acoustic/measures.py`): ikhfa nasal murmur (ghonna-head run, low-band energy boundaries,
  in harakat; chosen in-fold as a feature set), tafkheem / tarqeeq from the model head plus the following vowel's F2
  against the same speaker's plain-consonant vowels, qalqala akbar from the pre-burst closure in harakat. A munfasil
  heard at ~3 harakat is a practice hint, never red; one rule's madds read at clearly different lengths get a
  taswiya hint. ikhfa's CV saturation (no reject threshold in any fold) is removed by a per-rule alpha cap of 2.5%,
  reported as alpha_eff.
- **M4, tiers and held-out gate** (`api_v1.py`, `eval/holdout.py`): `calibrated` (red and green), `provisional`
  (green or practice hint only), `not_assessable` (ishmam). Children get adult accept thresholds on the within-speaker
  and tempo-normalised features, green only, with the held-out children's empirical green error and Wilson interval.
  Rules with too few labelled errors take their accept side from the family (scope "family" in the guarantee).
  `evaluate_holdout(..., unseal=True)` applies the dev judge once and saves the result; later calls return it.
- **M5, feedback and schema** (`service/feedback_ar.py`, `api_schema.py`): every red or hinted item quotes the
  measurement against the target («مددتَ في «لَنَآ» نحو ٣ حركات، والمطلوب ٤ أو ٥ حركات»), with feminine forms
  (`gender="f"`). `Service.handle()` returns schema v1 (`schema_version: "1.0"`), validated on every call;
  `eval/golden/api_v1_demo.json` freezes the decisions on the synthetic reading.
- **Gate**: `gates.v1_gate(res3, long, clips, meta, OUT3, SPLIT_PATH, response=...)` runs the M1-M5 checks and the
  one-time held-out evaluation, and writes `stage3_out/m1_m5_gate.json`.
- Design values marked *(verify)*: integrity margin 4 nats, waqf temperature and pause weight, the qalqala akbar
  closure midpoint (0.6 harakah), the ra jawaz word list, `KNOWN_MARKS`, the Arabic wording.

## 0.7.0: M0, foundations

- **Reader ids (bug fixed).** qdat_bench's own `original_id` is the reader and take (`s19_5`). Up to 0.6.1 the loader
  looked for a `file_name` column in `obadx/qdat`, which has none, so every run fell back to clip ids (and downloaded
  ~860 MB for nothing). `runner.stage2.reader_ids` / `with_readers` parse it, and `run_stage3` applies them to
  older Stage 2 tables too.
- **Frozen split** (`eval/split.py`): every child and ~20% of adult readers held out, by a salted hash of the reader
  id, with a checksum. `run_stage3(split=...)` uses the development readers by default; the held-out part needs
  `part="holdout", unseal=True` (M4, once) and leaves `HOLDOUT_OPENED.txt`.
- **Pins** (`pins.py`): quran-transcript 0.7.2 and quran-muaalem 0.4.1. Stage 1 refuses another quran-transcript
  version unless `TAJWEED_ALLOW_UNPINNED=1`. The notebook installs the pinned versions while holding the runtime's
  torch, numpy, scipy, pandas and scikit-learn, and stops with "restart" instead of failing later.
- **Gates** (`gates.py`): `m0_before_stage3` (environment, readers, split, v0.6.1 reproduced with clip-id folds) and
  `m0_after_stage3` (development-only run frozen as `baseline_dev_v0_6_1.json`). Notebook sections 5a-5c.

## 0.6.1: Kaggle and Colab runner

`notebooks/tajweed_pipeline.ipynb` now runs on Kaggle (GPU or CPU) as well as Colab:
- The settings cell detects the runtime and puts `stage2_out/`, `stage3_out/` and `stage2_cache/` under
  `/kaggle/working` or `/content`.
- The setup cell finds the package in a read-only Kaggle input (unpacked folder or a zip anywhere inside it), in an
  uploaded zip, or via `REPO_URL`. It copies it into a writable `tajweed_repo/`; the newest version wins.
- pip keeps the runtime's own torch build (constraint file), and the cell says when a restart is needed.
- `DEVICE` is `cuda` only if a kernel actually runs (a P100 under recent torch falls back to CPU). One
  `ModelRunner` on that device serves Stage 2 and `assess()`; `run_qdat(..., runner=, device=)` is new.
- Tests are gated by `RUN_TESTS = False`. Stage 3 refuses to run on simulated rows when `SOURCE = "qdat"`.
- The last cell writes `tajweed_eval_results.zip` (both output folders plus `run_info.txt`).

## 0.6: MVP service layer

- **Latency:** an allocation-free CTC forward plus `log_likelihood_batch`. Every hypothesis of a clip, and every
  candidate passage, is scored in one padded batch, with results equal to the one-by-one scores to 1e-8. Stage 2 takes
  33 ms per synthetic clip, down from 204 ms (6×). The qdat run measured 584 ms for features and 203 ms for the
  model (GPU); the model is now the larger share.
- **Product modes** (`Judge.predict(mode=...)`, `assess(mode=...)`): strict / standard / gentle set β (the most a
  wrong reading may be passed) to 0.05 / 0.10 / 0.20. **False rejects are identical in every mode** (tested);
  only how often a reading is confirmed correct changes. Stage 3 writes `stage3_modes.csv` from the same CV.
- **Pre-flight gate** (`service/preflight.py`): duration, clipping, SNR against a minimum-statistics noise floor,
  speech presence, and head/tail silence. With no silence to measure on, it warns (`snr_unknown`) unless the quiet
  part is spectrally flat (noise). Arabic and English messages.
- **Arabic tips** (`service/feedback.py`): rule, word and direction from the features (a madd shorter or longer than
  its allowed length, ikhfa heard as a plain ن, qalqala turned into a full vowel). The wording needs review by a
  qualified teacher.
- **Service** (`service/core.py::Service.handle`): pre-flight → assess → JSON (`schema: tajweed-assess/1`) with a
  `color` per slot (green correct, red needs correction, none otherwise) and `tip_ar`. `judge.json` hot-reloads
  when it changes. `service/app.py` is the FastAPI wrapper (`POST /v1/assess`, `GET /v1/health`), untested
  here because FastAPI is not installed.
- **Stage 1 stress test** (`scripts/stress_stage1.py`). Text-only over all 6,236 ayat: 259,946 slots, 0 crashes,
  0 empty allowed sets, 119 overlap cluster types (`docs/stage1_overlap_clusters.csv`). With `--phonetize` on
  Colab it adds the mapping guard's outcome and every span mismatch, by category.

## 0.5.1

- **Leen madd** (106:1 قُرَيْشٍ, 2:4 إِلَيْكَ at a stop): quran-transcript writes a leen of n harakat as the glide
  repeated n − 1 times (`ييي` = 4), not as madd tokens. `slot_edits` now builds its hypotheses on that run.
- **Heard-token ghunna features:** `heard_nasal_n` (copies of the expected nasal in the model's own greedy
  decode over the slot) and `heard_plain` (a plain ن/م heard instead, i.e. izhar). The notebook's ghunna
  baselines (0.905 / 0.968) used these cues; the pipeline had only the likelihood ratio.
- **`VOWEL_TO_HARAKAH` = 1.333** (median of 155 tier-1 qdat clips). Every Stage 2 row records the scale it was
  computed with (`vowel_to_harakah`), so the in-fold tier-2 refit rescales old 1.6 rows and new 1.333 rows
  correctly. qdat has no tier-2 clips, so its scores do not change.
- **Reader IDs:** the reason `obadx/qdat` failed to load is now logged, and the Stage 3 summary states whether
  folds use readers or the clip-level fallback.

## 0.5: decisions of 2026-12-10

- **Strict, fail-closed spans** (`features/hypotheses.py::slot_edits`). A slot's own sound must lie inside its
  mapped phoneme span: ں for ikhfa, ۾ for iqlab and ikhfa shafawi, the slot's letter doubled for tashdeed, ڇ for
  qalqala, a madd run for madds. There is no look-ahead except the Name's madd, whose unwritten alif
  quran-transcript places after the doubled lam. Otherwise the slot is `not_judged` with `reference_mismatch`.
  `span_report` shows `MISMATCH (sound found nearby)` where the sound exists in a neighbouring window, a diagnostic
  only.
- **Upstream report:** `upstream/repro_quran_transcript_mapping.py` (standalone; bisects quran-transcript's
  operations to name the first that breaks the tiling invariant) and `upstream/ISSUE_quran_transcript_mapping.md`.
- **Recitation profile:** `run_stage3(..., recitation_profile="hafs_shatibiyyah" | "hafs_tayyibah")`, or
  `run_stage3_colab.py --profile`. Stage 3 re-derives allowed and expected values per slot (`apply_profile`), so
  one Stage 2 run serves both. Tayyiba allows a munfasil of 2, 4 or 5 *(verify the tahrirat)*; 3 is wrong in both.
- **Tempo:** `acoustic/tempo.py::local_unit` gives each duration slot the median of its 6 nearest light syllables,
  shrunk toward the clip unit (weight n/(n+4)), as `ratio_*_local`. A clip unit outside 0.10–0.50 s sets
  `tempo_implausible`, which blocks durations.
- **Ordinal madd scoring** (`judge/scorers.py::ordinal_lengths`): a posterior over 1–6 harakat from the local
  voiced ratio (Gaussian, sd = 0.25 + 0.15 n) and the model's per-length likelihoods (tempered by 3). It yields
  `logit_ord_out` and `ord_dist`, offered to the in-fold feature choice.
- **Evidence-based truncation** (`features/quality.py`). Only a loud, flat ending counts as a cut, and then only
  slots whose own evidence is missing are flagged: a duration needs the next sound's onset, qalqala needs its
  burst plus 30 ms.
- **Child tier** (`judge/judge.py::_fit_child_tier`). Per child speaker, the most accept-prone wrong reading,
  ranked against the adult wrong readings of the same rule. A child slot is accepted when its rank is below the
  k-th smallest, k = floor(0.10 × (n+1)), so for a new child P(any wrong reading passed) ≤ k/(n+1). Children with
  no wrong reading count (T = ∞). Children are never rejected; everything else is a practice hint. With 9 children,
  k = 1: the tier rests on all 9 and cannot be cross-validated (training folds hold 7–8).
- **Clip false-alarm target:** 10%.
- **Recalibration check:** `judge.json` records the rules version it was fitted under; `assess()` notes a mismatch.

## Audit of the second qdat_bench run

See `AUDIT.md`: mapping-drift guard (`text/mapping_check.py`), truth that follows the detected reading (the stop
after لَنَآ), rule-only calibration pools, in-fold feature choice, Stage 2 → 3 consistency guard, α trade-off table,
peak-relative truncation, structured API output (`Assessment.to_api()`, `api.py`) with a practice-hint policy for
children, and Colab guards (`test_slot_spans_hold_their_phonetic_targets`, `scripts/scan_mappings.py`).

## Fixes after the first qdat_bench run

- **99:7 iwad at a stop.** quran-transcript turns the tanween fath into fatha + alif and deletes the written
  carrier, so the madd belongs to the tanween mark. The `madd_iwad` slot now spans the tanween letter and its
  carrier, which fixes `test_slots_map_to_phonemes` and the `ELEWAD_MADD` cross-check. There is no special-case
  fallback in `phoneme_span`: a wrong unit range should fail loudly, not be patched.
- **`no_hypothesis_span`.** If a slot's mapped span lacks its pattern, Stage 2 looks for the slot's own sound in
  its word, plus the next word's onset. Ikhfa looks for ں, iqlab and ikhfa shafawi for ۾, tashdeed for its own
  letter doubled. These rows carry `span_fallback = 1`, a diagnostic and not a block. The root cause on qdat is
  not confirmed yet: run `scripts/probe_spans.py` (or the probe cell in the notebook) on Colab and check the
  `char_maps` of أَنتَ and عَلَّـٰمُ.
- **`truncated_end` is now slot-level.** A clip counts as cut only if its last 20 ms are still within 10 dB of the
  speaker's voiced level *and* have not decayed. Trimmed trailing silence and a final sound that decays are not
  cuts. A slot is flagged only if its tokens are pushed into the final frames (one frame per later token). The
  old greedy-tail check survives as the non-blocking `tail_unconfirmed`. The margin is one frame (40 ms): the
  model cannot resolve finer.
- **`separate_madd`** is judged against Hafs's allowed {4, 5}, so 2 and 6 are wrong. Before, 5 was wrong too,
  which mixed a one-harakah distinction into the errors. The madd scorer now uses four features led by the voiced
  ratio. Stage 2's quick AUC (positive = 5 or 6, 14 clips) answered a different question, so its 0.965 is not
  the target number for this label.
- **Reject thresholds.** A rule pool too small for α (n < 99 at 1%) now rejects only above its own maximum, which
  gives FR ≤ 1/(n+1). This is allowed while 1/(n+1) ≤ `alpha_cap` (default 0.02), before borrowing the family
  pool. That borrowing is what inflated aared's FR: aared's correct scores sit higher than the natural madds'.
  Each verdict reports `alpha_eff`; `stage3_thresholds.csv` lists the pool used. Children never get this
  relaxation. Scores are never pooled across families, rescaled or not: that gives a guarantee about the
  mixture, not about the rule.
- **Test scores** come from the inner-fold models that produced the calibration scores (`score_mode="cross"`).
  A model refit on all data scores more confidently than they did, which breaks exchangeability.
- **Clip false alarm.** With about 9 judged slots per clip, a per-slot FR of 1% already gives about 9% of clips
  at least one false flag (`clip_fa_if_independent` in the summary). Getting to 4.4% needs per-slot α around
  0.5%, and at qdat's size that means most rules have no reject threshold at all. Use
  `run_stage3_colab.py --alpha 0.005` to see that trade-off on real data.

## Design rules
- Slots come from the Uthmani letters and their context, never from phoneme run lengths or quran_transcript's tags.
- Each slot keeps its Uthmani unit range: `ref.uthmani_span(slot.units)` gives the exact characters,
  `ref.phoneme_span(slot.units)` the phoneme range in its chunk's phonetic layer.
- Allowed values come from profiles (`rules/profiles.py`), so a riwayah or tariq change never changes the slots.
- Cache keys: `cache.cache_key(audio_hash, model_version)`; `rules_version()` hashes `text/` and `rules/`.

## Known limits (Stage 1)
- Hafs via Shatibiyya; the Tayyiba qasr profile is a starting point marked *(verify)*.
- Warsh (`warsh_azraq`) is not implemented in v1.0: there is no Warsh profile or validated Naql/Taqlil phonetic
  normalization. Non-Hafs phonetic references require an explicit moshaf, and non-Hafs rule tagging fails closed
  instead of reusing Hafs rules. Ibdal handling in the catalog is specifically the existing Hafs case.
- Not tagged yet: ishmam (12:11) and rawm (never judged anyway), the imala of 11:41 as a quality, tasheel in 41:44
  (only kept from becoming a false madd), tafkheem of ra and of the lam of the Name.
- ءَآلْـَٔـٰنَ (10:51, 10:91) is tagged lazim mukhaffaf; Hafs also allows tasheel there (`tasheel_or_madd`):
  make it a profile variable.
- Muqatta'at: letters inside the word are handled; choices after them (`noon_and_yaseen`, `meem_aal_imran`) are not.
- Reading two ayat without a stop between them is not supported yet (e.g. the iqlab on the last tanween of 85:20).
- Every golden expectation was written from the rules by hand and needs a reviewer's sign-off.

Golden text: Tanzil Quran Text (Uthmani, Version 1.1), CC BY 3.0, unmodified. `text/data/begin_with_hamzat_wasl.json`
comes from quran-transcript (MIT); see `text/data/NOTICE.md`.
