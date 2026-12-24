# Readiness: release 1.2.0

What each reading can be trusted for today, what was measured, and what is still missing. Every number below
comes from a run on this tree. Commands to reproduce are at the end of each section. Raw outputs live in `runs/`,
which is gitignored and so is not in the repository.

## 1. Per-reading readiness

| Reading | Registry maturity | Calibration gate | What a learner sees | Evidence behind it | Main data gap |
|---|---|---|---|---|---|
| Hafs 'an 'Asim (Shatibiyya) | `partial` | **Calibrating** (`runs/cal_hafs.json`) | Hints only, in both policies | Frozen Stage 3 report: 150 adult speakers, 1 350 rows; false-red rate 0.0066 (Wilson upper bound 0.0136 ≤ 0.02); red precision 0.963 (≥ 0.90); AUC 0.974 (≥ 0.90); clip false alarm 0.041 (upper bound 0.080 ≤ 0.10). Every numeric threshold passes. | Two blockers. First, the judge was fitted under rules hash `622f4617a5a2`, but the running rules hash is `306445be5c55` (this drift predates 1.2). Second, nobody has signed off yet. The evidence is also a single ayah (5:109), adults only, and covers four families (madd, ghunna identity/sifa, qalqala). |
| Warsh 'an Nafi' (al-Azraq) | `uncalibrated_drill_only` | **Unverified** (`runs/cal_warsh.json`) | Hints only, in both policies | None: there are no labelled Warsh learner recordings | Blind-labelled learner recordings, ≥ 30 speakers and ≥ 300 rows (calibration_plan.py step 4) |
| Shu'bah 'an 'Asim | `uncalibrated_drill_only` | **Unverified** (`runs/cal_shuba.json`) | Hints only, in both policies | None | Labelled learner recordings (none exist in any audited dataset), and open Shu'bah reference audio. The only Shu'bah audio found is the gated, QUA-licensed QUD set, which is optional and manual ([DATASETS.md](DATASETS.md)) |

**How the gate decides.** A reading turns **verified**, and strict mode may then show red, only when all of these hold:

- its `cal_<riwayah>.json` exists and every threshold check passes;
- the judge file's sha256 matches the one recorded;
- the judge's `rules_version` equals the running rules;
- a named reviewer has signed the file;
- the content hash still matches what was signed;
- the reading's **registry maturity** is `calibrated` or `partial`. Warsh and Shu'bah are `uncalibrated_drill_only`,
  so their gate can never verify, whatever file is dropped into `runs/` (`gate.maturity_ceiling`; tested with a
  complete, passing, signed artifact). Promotion is a reviewed change to `qiraati/registry.py`.

Any edit after signing turns the gate back to calibrating. This is tested in `test_qiraati_gate_eval.py`. Practice mode, the default, never shows red.

**To turn Hafs verified:**

1. Rerun Stage 2/3 on Colab under the current rules: `scripts/colab_calibrate.py hafs`.
2. Compare against the frozen report (`compare_with_frozen.csv`).
3. Run `qiraati cal build --reading hafs --judge <new judge.json> --report <stage3_report.csv> --summary <stage3_summary.txt>`.
4. A qualified reviewer runs `qiraati cal sign --reading hafs --by "<name>" --statement "<what was checked>"`.

The Hafs v1 freeze guard is untouched (`runs/hafs_freeze_check.txt`: "Hafs baseline intact").

## 2. Evaluation on real reciters

**Setup**
- Manifest: `runs/eval/manifest.json`, 129 cases, sha256 prefix `557f9dffae5081c9`.
- Builder: `qiraati eval build`.
- Audio: EveryAyah per-ayah recitations.
  - Hafs: al-Husary, plus al-Minshawy and Alafasy as held-out voices.
  - Warsh: Ibrahim al-Dosary.
  - Shu'bah reuses Hafs audio only on ayat whose expected phonemes are identical in both readings.
- Faults: injected by audio editing of real recitations (word drop, word swap, 0.8 s mid-word pause, madd shortened to 1 haraka, natural madd stretched). No synthetic speech anywhere.

**Run settings**
- Model: quran-muaalem 0.4.2 on CPU; policy `practice`.
- A word counts as *flagged* at severity ≥ 3 (likely needs correction, red, or letter error).
- Command: `qiraati eval run --manifest runs/eval/manifest.json`.
- Output: `runs/eval/eval_summary.json`, plus per-case rows in `eval_cases.jsonl`.

The table below is the release run **before** the madd-style normaliser (kept as `eval_summary_before_madd_norm.json`).
The same 129 cases with it are in §5.

| Scope | Cases (decided) | Case accuracy | Word precision | Word recall | Word F1 | False-flag rate, clean words | Red findings |
|---|---|---|---|---|---|---|---|
| All | 129 (115) | 0.887 | 0.617 | 0.893 | 0.730 | 0.098 | 0 |
| Hafs | 93 (81) | 0.914 | 0.630 | 0.919 | 0.747 | 0.112 | 0 |
| Warsh | 29 (27) | 0.778 | 0.560 | 0.824 | 0.667 | 0.139 | 0 |
| Shu'bah | 7 (7) | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0 |

**Shu'bah note.** Only 7 cases (5 clean, 2 cross-reading), and the audio is Hafs recitation of shared ayat. The perfect score shows the plumbing works. It is not evidence of Shu'bah accuracy.

| Case kind | n | Passed | Undecided | Notes |
|---|---|---|---|---|
| wrong_ayah | 22 | 22 | 0 | the other ayah's audio was always rejected |
| word_drop | 13 | 13 | 0 | the dropped word is flagged as a deletion |
| word_swap | 10 | 9 | 0 | |
| madd_short | 5 | 5 | 0 | |
| madd_long | 13 | 12 | 0 | |
| pause_mid | 13 | 9 | 0 | a 0.8 s silence inside a word is the hardest edit for the aligner |
| clean | 27 | 22 | 0 | false flags (see below) |
| cross_reading | 4 | 3 | 0 | Warsh 112:1 judged as Hafs raised no flag |
| detect | 22 | 7 | 14 | Auto-detect is undecided whenever the ayah reads identically in the candidate readings; this is correct, not a miss |

**False flags on clean recitation.** I re-ran every failing clean case and read each flag:

- **Madd counts over-estimated on slow murattal.**
  - Husary 1:7 ٱلضَّآلِّينَ: about 13.6 counts heard against 6 expected.
  - Dosary (Warsh), case `dosary_warsh_002003_clean`, بِمَآ / وَمَآ, and case `dosary_warsh_108001_clean`, إِنَّآ: about 10 counts against 6.
  - The haraka unit is estimated from the clip's own tempo, and expert slow recitation stretches madd well past the canonical count. These are `rule_not_calibrated` hints, never red.
  - Fixing it is part of the Stage 2 recalibration: a per-speaker tempo normaliser, plus `allowed` ranges per reciter style.
- **Integrity false positive.**
  - Husary 103:3: words 3 and 4 were read as lahn jali (substitution, deletion), with GoP 9 and 28.
  - The reference recitation is correct, so the likely cause is alignment drift across وَعَمِلُوا۟ ٱلصَّـٰلِحَـٰتِ. This is not yet isolated.
  - Integrity has no learned threshold yet; it is one of the families the Colab run must calibrate.
- **Madd 'arid.** Minshawy 1:2 ٱلْعَـٰلَمِينَ: about 3 counts against the allowed 2/4/6. This is a rounding-boundary case.

**Coverage gaps.** These faults cannot be made honestly by editing audio, so they need real recordings: خ read as ق, light lam in ٱللَّه, dropped ghunnah, missing qalqalah, waqf qabih. Each is listed in the manifest as `needs_recording`, with instructions.

Warsh 55:63, 1:6 and 103:3 have no single Hafs-grid audio file because the Madani and Kufi verse divisions differ. The builder therefore skips them, marked `internal_research_only`, and does not crash.

**Concurrency and cache check** (run inside the evaluation): 3 cases were re-run through the shared engine with a fresh cache, then again from cache. All results were identical to the sequential run, 3 cache files were written, and no temporary files were left behind.

## 3. CPU latency

All timings come through the HTTP API of the Docker image (`qiraati:cpu`, quran-muaalem 0.6B, CPU). Requests ran one after another on 16 clean real-reciter clips (median 5.7 s of audio). Each clip got a fresh inaudible dither so that no result was served from the cache. Command: `latency.py`; output in `runs/latency_cpu.json`.

| Condition | Server p50 | Server p95 | RTF p50 / p95 |
|---|---|---|---|
| Docker Desktop on Windows, 4 vCPU (WSL VM), `OMP_NUM_THREADS=4`, model warm, idle host | 8.6 s | 20.6 s | 1.7 / 3.7 |
| Same audio analysed again (posterior cache hit) | 1.2 s | 6.0 s | 0.2 / 0.7 |
| Host Python, 8 threads, during the evaluation run (slow test tier running at the same time) | 6.6 s | 26.5 s | 1.1 / 2.1 |

About 85% of each request is the model's forward pass. Startup costs:

| Startup step | Time |
|---|---|
| Model load on host | 49 s |
| Container warm-up on 4 vCPU | 39–85 s |

`/api/health` reports the model as `ready` before warm-up finishes; `warmup_ms` stays null until it does. Requests made during warm-up compete with it for the CPU. The first latency attempt overlapped warm-up and measured p50 9.3 s / p95 32 s, so it is not used.

Ways to cut latency, in the order the decision memo recommends:

1. Give Docker more CPUs.
2. Trim silence (already on).
3. Use the 23 MB int8 Whisper-base student (HisnLabs/tajweed-v2, Apache-2.0) as a fast first pass. Its licence lineage must be cleared first; see DECISION_MEMO.md.

## 4. Verification

| Check | Result | Where |
|---|---|---|
| Fast test tier, `pytest -q` | 543 passed, 35 skipped (all skips are slow-tier tests), 2 min 49 s; it was 514 before the 29 dataset / gate / madd tests | `runs/pytest_core_datasets.txt` |
| Slow tier, `pytest --tier slow` | 538 passed, 0 failed, 0 skipped (1 h 50 min) | `runs/pytest_slow.txt` |
| Hafs v1 freeze guard | intact | `runs/hafs_freeze_check.txt` |
| Evaluation on the real-reciter manifest | 129 cases, 0 errors, 0 red findings (section 2) | `runs/eval/eval_summary.json` |
| Concurrency and cache | identical results, no leaked temp files | `eval_summary.json` → `concurrency_check` |
| Docker image build plus `docker compose up -d` | healthy; HTTP 8000 and HTTPS 8443 answer | |
| Browser run against the container, real model | Hafs in Arabic, strict; Warsh in English, strict and practice; 0 console errors; 390 px mobile with no horizontal overflow | |
| MP3/WAV upload and mismatch check | MP3 and WAV accepted. Hafs 112:1 audio submitted as 112:2: mismatch. Hafs-grid Warsh file submitted as Madani 2:4: mismatch. The same file as 2:3: matched, accuracy 92% | |
| Practice vs strict | Strict asked for on a reading that is not verified: the strip explains it, and errors appear as hints (0 red) | |
| Reference reciter replay | Hafs → al-Husary; Warsh → Ibrahim al-Dosary; Shu'bah → Husary only on words that read identically, with a notice and the other words blocked | |
| Rebuilt container (`qiraati:cpu`, API version 1.2.0), real Warsh audio | Dosary 2:3 MP3, strict: gate `unverified`, `strict_active=false`, 0 red items, highest word severity 1. `madd_style`: clip scale 1.459 over 4 long madds, both munfasil madds relaxed (`tempo_style`). `madd_scale=9` → HTTP 422 | `/api/assess` |
| Phone link | the QR and the links show only the `QIRAATI_LAN_HOST` address (the container's bridge address is hidden) | `/api/lan` |

## 5. Madd-style normaliser: effect on the same 129 cases

`qiraati/madd_norm.py` re-examines each uncalibrated "over-long madd" hint against the reader's own long-madd style.
- The style is the leave-one-out median, over the clip's other long madds, of measured length ÷ longest allowed.
- It is optionally blended with a per-speaker prior from earlier clips, and capped at 2×.
- A hint the style explains becomes `uncertain` (`tempo_style`), never "correct".
- Natural madds and calibrated (graded) Hafs verdicts are never touched.

Same manifest, same cached posteriors, same model. Command: `qiraati eval run --manifest runs/eval/manifest.json`.

| Scope | Case accuracy | Word precision | Word recall | Word F1 | False-flag rate, clean words | Red |
|---|---|---|---|---|---|---|
| All | 0.887 → **0.896** | 0.617 → **0.710** | 0.893 → 0.875 | 0.730 → **0.784** | 0.098 → **0.064** | 0 |
| Hafs | 0.914 → 0.926 | 0.630 → 0.667 | 0.919 (same) | 0.747 → 0.773 | 0.112 → 0.095 | 0 |
| Warsh | 0.778 (same) | 0.560 → **0.813** | 0.824 → 0.765 | 0.667 → **0.788** | 0.139 → **0.038** | 0 |
| Shu'bah | unchanged | | | | | 0 |

- **Fixed:** `husary_001007_clean` (ٱلضَّآلِّينَ, about 13.6 counts against 6, Husary's even style) and
  `dosary_warsh_002003_clean` (two munfasil held about 10 counts, Dosary's style). Word false positives fell from 31
  to 20.
- **Lost:** `dosary_warsh_002003_pause_mid`. The 0.8 s silence was inserted inside the badal madd of وَبِٱلَاخِرَةِ,
  and before the change that word was flagged only because the madd then measured too long. The pause was caught
  through its side effect, not by a pause detector. It now counts as a miss, and mid-word pause detection remains a
  gap (pause_mid 9/13 → 8/13).
- **Still flagged** (as before):
  - `husary_103003_clean` (alignment drift);
  - `minshawy_001002_clean` (madd 'arid at a rounding boundary);
  - `dosary_warsh_108001_clean` (إِنَّآ is the clip's only long madd, so there is no style to compare against. A
    per-speaker prior from the reader's earlier clips covers this in the app; the evaluation uses none).

`SCALE_MAX = 2` and the overshoot margin of 2.5 harakat are engineering defaults chosen before this run, not fitted
to it. Labelled learners per tempo tier (step 4) are what may change them.

## 6. Warsh and Shu'bah: what evidence is still required

Neither reading has any labelled learner evidence. No audited dataset provides any ([DATASETS.md](DATASETS.md)), so
both stay hints-only in practice and strict. The gate's registry ceiling enforces this, and a test checks it for both
readings and both policies.

**Warsh (`calibration_plan.py` step 4)**, after RUNBOOK steps 1–3:

1. **Reviewer sign-off of the dabt rules** (`DABT.md`). `dabt.SIGNED` is `False` today.
2. **The alignment benchmark** on verified references:
   - Sources: Quranic-Recitation-Data AbdulBaset (Warsh), Apache-2.0, plus EveryAyah (research only).
   - Numbering audit: of 6,214 Warsh ayat, 3,298 have the same Hafs number, 2,801 map to one Hafs ayah under another
     number, 77 span several Hafs ayat (e.g. 2:1, 3:1, 7:1), and 55:63 has no aligned Hafs ayah. The 78 that are not
     single-mapped are refused for Hafs-grid audio.
3. **The collection:**
   - consented learner recordings, `wajh_badal` declared;
   - adults and children apart;
   - at least 30 readers and 300 blind label rows (gate thresholds), with a planning target of 10 readers and 20
     errors per rule group;
   - groups: badal, muttasil/munfasil, silah, leen, naql, ibdal, tashil, taqlil, ra, lam, idgham farshi;
   - both clean and `hafs_interference` cases.
   - Tier C (taqlil, ra, lam) and two-hamza tashil are labelled but do not calibrate in v1.
4. **The pipeline:** `validate_collection` → frozen reader split → `run_warsh_stage2` → `join_labels` →
   `calibrate_warsh` (LOSO, sealed hold-out) → `qiraati cal build` → reviewer sign → registry promotion PR.

**Shu'bah:**

1. **A reviewer confirms `SHUBA_RULES.md`:** munfasil and muttasil 4–5 for Shu'bah, and the farsh list.
2. **Reference audio.** The only Shu'bah source is QUD (gated, QUA licence). Use it only by manual, separate download,
   check it with `qiraati data verify-refs`, and never bundle it. Otherwise record consented Shu'bah teachers.
3. **The collection:** the same thresholds as Warsh. Groups: farsh (e.g. 48:10, 18:63, 25:69, 3:75, 11:41, 41:44),
   idraj (36:52, 75:27, 83:14, and 18:1 when it is joined to 18:2), imala of the opening letters, and madd.
   `hafs_interference` is the main error type.
4. **The pipeline:** `scripts/colab_calibrate.py shuba --manifest ... --labels ...` → `qiraati cal build` → reviewer
   sign → registry promotion PR.

## 7. What changed in this pass

| Area | Files |
|---|---|
| Gate ceiling (an uncalibrated reading is never verified) | `qiraati/gate.py` (`maturity_ceiling`) |
| Version sync, 1.2.0 everywhere | `tajweed_eval/__init__.py` (was 1.0.0, which is in neither the rules hash nor the freeze), `qiraati/web/app.py` (reads `__version__`) |
| Dataset intake: catalogue, manifest validator, audio inspection, speaker-disjoint split, coverage, blind slot sheet, reference verification | `qiraati/datasets.py`, `qiraati/cli.py` (`qiraati data …`) |
| Madd-style normaliser | `qiraati/madd_norm.py`, `qiraati/engine.py` (`madd_scale`, `madd_style`), `qiraati/web/app.py` (form field), `qiraati/web/static/app.js` (per-browser speaker prior) |
| Templates and guidelines | `examples/datasets/` (README, intake manifest, labels), `docs/ANNOTATION_GUIDELINES.md`, `docs/DATASETS.md` |
| Git hygiene | `.gitignore`: `/data/ /datasets/ /hf_cache/`, `*.opus *.ogg *.m4a *.aac *.parquet *.arrow *.pb *.safetensors *.ckpt *.pt *.pth *.onnx *.tar *.tgz` (no tracked file matched them) |
| Tests | `tajweed_eval/eval/test_qiraati_datasets.py` (29) |

The Hafs v1 freeze was checked after these changes ("Hafs baseline intact"). The text and rules sources, and with
them the rules hash, are unchanged.

**Remaining blockers:**

- no labelled Warsh or Shu'bah learner recordings exist anywhere we can use;
- Warsh dabt sign-off and the `SHUBA_RULES.md` review are pending;
- no open Shu'bah reference audio exists;
- the Hafs judge's rules hash drift (Colab rerun) and its sign-off;
- mid-word pause detection;
- a converter for the zaibihsn `.pb` timing files to gold word boundaries (schema not yet inspected).

**Commands:**

```bash
python scripts/freeze_hafs.py --check
python -m pytest -q tajweed_eval/eval/test_qiraati_datasets.py
qiraati data catalog
qiraati data validate --manifest examples/datasets/intake_manifest_template.csv    # exits 1: placeholders
qiraati data slots --reading shuba --ayah 48:10
qiraati eval run --manifest runs/eval/manifest.json                               # the §5 numbers
```
