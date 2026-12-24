# Decision memo: models, datasets and the tri-riwayah plan

Status: decided for release 1.2 (2026-12-23). Scope: Hafs ('an 'Asim, Shatibiyya), Warsh ('an Nafi', al-Azraq) and
Shu'bah ('an 'Asim, Shatibiyya). Licence notes record what each source states; they are not legal advice. Have
someone qualified review the licences before any commercial release.

## 1. Decision in one paragraph

We keep **quran-muaalem v3.2** (`obadx/muaalem-model-v3_2`) as the single acoustic backbone for all three readings,
for three reasons:
- The frozen, calibrated Hafs judge was fitted on its posteriors.
- Its phoneme vocabulary already covers what Warsh and Shu'bah need (sakt ۜ, tasheel ٲ, imala vowels).
- It has the sifat heads (tafkhim, ghunnah, qalqalah, ...) that the tajweed rules need.

Each reading's difference lives in text and rules, not in another model:
- the phonetizer;
- per-reading rule slots;
- the Warsh⇄Hafs numbering map;
- the Shu'bah farsh table.

We do **not** train from scratch, because no labelled learner data exists for Warsh or Shu'bah. We evaluate
**HisnLabs tajweed-v2** (20.6 M parameters, Hafs + Warsh) through the existing `AcousticBackend` seam as a CPU fast
path. We do not ship it yet, because adopting it would invalidate the frozen Hafs calibration. Red (strict) errors
are served only by a signed-off calibration (`runs/cal_<riwayah>.json`). Everything else is a practice hint.

## 2. Acoustic models compared

| Candidate | What it is | Licence (as stated) | Riwayat | Fit / CPU | Decision |
|---|---|---|---|---|---|
| **obadx/muaalem-model-v3_2** | Wav2Vec2-BERT 0.6 B, multi-level CTC (phonemes + 10 sifat heads) | QML-1.0: Apache-2.0 plus conditions (AI-use disclosure, no ads, a free path to core functions, Sharia-compliance clause) | Hafs-trained; phonemes are reading-neutral | Already integrated, and the frozen Hafs judge depends on it. CPU numbers are in §5. Teacher PER on qdat_bench is 4.9 % (as reported by HisnLabs) | **Selected** (all three readings) |
| HisnLabs/tajweed-v2 | Whisper-base encoder plus a riwaya embedding, 11 CTC heads, distilled from muaalem | Apache-2.0 (model, rule engine, code). Its card calls the teacher "MIT", which conflicts with QML: needs checking | Hafs and Warsh (Azraq); no Shu'bah. No Warsh taqlil, ra tarqiq or lam tafkhim | 23 MB int8 ONNX; 28 ms for 4 s of audio on an M1 (self-reported). PER 7.0 % vs teacher 4.9 % | **Evaluate next** as a CPU fast path. It needs its own Stage 2/3 calibration |
| obadx/muaalem-fastconformer-base-v1 | FastConformer variant (README link) | QML-1.0 (same project) | Hafs | Not measured | Watch. Same constraints as tajweed-v2 |
| Whisper / tarteel-ai whisper-base-ar-quran | Text ASR | Apache-2.0 / MIT | n/a | Its decoder normalises errors back to the canonical text and gives no sifat or durations | **Rejected** for correction. Usable only for wrong-ayah search |
| MMS / generic wav2vec2 phoneme CTC | Multilingual phones | CC-BY-NC (MMS) / various | n/a | No Quranic phoneme set (madd, ghunnah, tasheel) and no sifat | Rejected |
| Montreal Forced Aligner | HMM-GMM forced alignment | MIT | n/a | Needs a trained acoustic model per phone set; no sifat. The CTC alignment already gives word and phone times | Rejected (redundant) |
| Quran-Lab zipformer_p-arabic-v3 | Gated zipformer | NPL-1.1 (non-commercial) | ? | Gated access, non-commercial | Rejected |
| Training from scratch | | | | No labelled Warsh or Shu'bah learner data | **Rejected** until labelled data exists |

## 3. Datasets compared

| Dataset | Content | Licence | Use here | Decision |
|---|---|---|---|---|
| **obadx/qdat_bench** | 159 learners (ages 5–68), Al-Ma'idah 5:109; labels for madd lengths, ghunnah, ikhfa, qalqalah; phonetic transcripts | Apache-2.0 | Hafs Stage 3: the frozen judge. Speaker-grouped out-of-fold: 150 adult speakers, red precision 0.963, false-red upper bound 0.0136, clip false-alarm upper bound 0.080 | **Selected** (Hafs calibration) |
| QDAT (original) | 1,505 recordings of 5:109, binary labels (madd, tight noon, ikhfa) | MIT | Extra Hafs negatives and positives on the same ayah | Optional. It adds no new ayat |
| IqraEval QuranMB.v2 | 1,642 test clips, pronunciation assessment | CC-BY-NC-4.0 | Hafs phoneme-error evaluation | **Evaluation only** (non-commercial). Never calibrate or ship on it |
| **EveryAyah reciters** | Per-ayah MP3s. Hafs: Husary, Alafasy, Minshawy. Warsh: al-Dosary, Yassin al-Jazaery, Abdul Basit | Public, no stated licence | Expert replay in the UI; clean negatives and edited faults in the evaluation manifest | **Selected, `internal_research_only`**. Cached locally, never redistributed in the image or the repo |
| quranlab/quran-audio | 293 k-row manifest, ~42 reciters, word timings (CC-BY), EveryAyah audio links; 3 Warsh subsets | Mixed (audio per row; timings CC-BY) | Word-timing benchmark for Hafs alignment | Next step (alignment benchmark) |
| Buraaq Quran-MD | 30 reciters, ayah and word audio, 36 GB | Not stated | — | Rejected until a licence is stated |
| Shu'bah audio | Assabile has whole-surah murattal only (Abdul Rashid Sufi, Abu Qarn ...), licence unclear | Unclear | — | Not used. **Gap:** Shu'bah needs its own recordings |

## 4. Plan for each reading

**Hafs**
- The frozen v1 path stays intact (`scripts/freeze_hafs.py --check` passes).
- Its calibration artifact `runs/cal_hafs.json` passes every numeric threshold. It is still **calibrating** for two
  reasons:
  - The judge was fitted under rules hash `622f4617a5a2`, which no commit in this repo reproduces. The frozen
    baseline commit `2b26923` hashes to `6055e198fd4c`, and HEAD to `306445be5c55` (Linux-equivalent).
  - No reviewer has signed it yet.
- Next steps, in order:
  1. Run `python scripts/colab_calibrate.py hafs` on Colab. It does Stage 2 and Stage 3 and compares the result per
     rule against the frozen baseline.
  2. A reviewer signs it off.
  3. Deploy the judge.

**Warsh**
- Phonetizer, Azraq rules (naql, taqlil, imala, lam taghleez, ra tarqiq/tafkhim, badal, leen, madd margins) and the
  Madani⇄Kufan numbering map already exist.
- The same muaalem posteriors feed it, through the engine's own model reference.
- Calibration needs labelled recordings:
  1. Collection uses `examples/warsh_calibration/*_template.csv` and is checked by `CP.validate_collection`.
  2. Fit with `python scripts/colab_calibrate.py warsh --manifest … --labels …`.
- Edge case: **Warsh 55:63 has no single Kufan-grid file** (`warsh_hafs_ayah_map.json` maps it to `[]`).
  - The manifest builder records it under `skipped` as `internal_research_only`, with a reason.
  - Reciter replay shows a notice and no clip.
  - Nothing crashes.

**Shu'bah**
- The farsh table, idraj (75:27, 83:14), joined saktat, imala of muqatta'at and Shu'bah madd lengths are covered by
  `SHUBA_RULES.md`.
- Cross-reading detection already separates Hafs from Shu'bah at the farsh points (48:10 عَلَيْهُ / عَلَيْهِ).
- Generic recalibration path: `qiraati/recal.py` and `scripts/colab_calibrate.py shuba`.
- **Data gap:** no licensed per-ayah Shu'bah reciter audio exists. Reciter replay falls back to Hafs (al-Husary), with a
  notice, and only for words both readings pronounce identically (per-word phoneme comparison).

## 5. CPU latency (measured on this machine, Docker CPU image)

- Model load: about 45 s, once, at startup.
- Warm-up: one forward pass at startup, so the first learner doesn't pay the lazy-initialisation cost.
- Per short ayah: 14–36 s cold and about 3 s when cached. A 50 s ayah (48:10) took 117–124 s.
- Measured through the API on 4 vCPU, warm and uncached: p50 8.6 s, p95 20.6 s (RTF 1.7). Details in `docs/READINESS.md` §3.

Speed levers already in place:
- Leading and trailing silence trimmed to 0.5 s (VAD-style).
- An atomic posterior cache keyed by audio hash, model and reading namespace.
- Shared model, with forward passes serialised under a lock.
- Concurrency-bounded workers.
- A warm-up forward pass.

The next big lever is the int8 tajweed-v2 backend (§2). It needs its own calibration before it can serve hints that
claim anything.

## 6. Licence obligations we act on

- **QML-1.0 (quran-muaalem):** the UI footer discloses that feedback is produced by an AI model (quran-muaalem). The app
  has no ads and is free.
- **EveryAyah audio:** fetched on demand, cached locally, never baked into the image or committed. Marked
  `internal_research_only`.
- **QuranMB (CC-BY-NC):** evaluation only.

## Sources

- https://huggingface.co/obadx/muaalem-model-v3_2 and https://github.com/obadx/quran-muaalem
- https://huggingface.co/HisnLabs/tajweed-v2
- https://huggingface.co/datasets/obadx/qdat_bench and https://huggingface.co/datasets/obadx/qdat
- https://arxiv.org/abs/2509.00094 (Muaalem / qdat_bench paper) and https://arxiv.org/pdf/2503.23470 (QDAT study)
- https://huggingface.co/datasets/IqraEval/QuranMB.v2
- https://huggingface.co/datasets/quranlab/quran-audio and https://huggingface.co/datasets/Buraaq/quran-audio-text-dataset
- https://www.assabile.com/quran/collections/quran-murattal/sh-bt-a-n-assem
- https://everyayah.com/data/ (folder layout verified live: Warsh folders sit under `data/warsh/`)
