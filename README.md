# Qiraati (قراءاتي): multi-riwayah Quran recitation assessment

Qiraati assesses a recorded recitation rule by rule, with qira'ah detection, for **Hafs**, **Warsh (al-Azraq)**
and **Shu'bah**. It comes with a bilingual (Arabic RTL / English LTR) web app.

Calibrated Hafs rules return verdicts with a conformal error bound. Red (strict) errors are shown only for a
reading whose calibration artifact passes every threshold and is signed off by a reviewer (the
[calibration gate](#feedback-modes-and-the-calibration-gate)). Everything else is a practice hint and is never
shown as red. A frozen, calibrated **Hafs** baseline shares one engine with the **Warsh** and
**Shu'bah** rule sets. Those two are tagged and fully assessable, but not yet calibrated.

![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)
![Fast tier](https://img.shields.io/badge/pytest%20fast-543%20passed-2ea44f)
![Hafs v1](https://img.shields.io/badge/Hafs%20v1-frozen%20%26%20calibrated-1f6feb)
![Warsh Azraq](https://img.shields.io/badge/Warsh%20Azraq-drill--only%20(uncalibrated)-d29922)
![Shu'bah](https://img.shields.io/badge/Shu'bah-drill--only%20(uncalibrated)-d29922)

**Contents:** [Run it](#run-it-one-command) · [The app](#the-app) · [Architecture](#architecture) ·
[Readings](#readings) · [Supported Ahkam](#supported-ahkam) · [How results are computed](#how-results-are-computed) ·
[Feedback modes & calibration gate](#feedback-modes-and-the-calibration-gate) · [Evaluation](#evaluation-on-real-reciters) ·
[Phones](#phones-on-the-same-wi-fi) · [Share the image](#share-the-image) · [Local development](#local-development) ·
[API](#http-api) · [1.2.0](#120-calibration-gate-reciter-replay-evaluation-phones) ·
[Technical reference](#technical-reference-the-tajweed_eval-engine)

## Run it (one command)

```bash
docker compose up --build          # then open http://localhost:8000
```

The image is CPU-only (slim, multi-stage, non-root, with a health check).

- **First start:** the model (`obadx/muaalem-model-v3_2`, ~2.4 GB) downloads into the `hf-cache` volume and
  loads in about a minute. The header pill switches from *Loading model…* to *Model ready*.
- **Reuse a cache you already have:**
  `QIRAATI_HF_CACHE=~/.cache/huggingface docker compose up --build`.
- **NVIDIA GPU:** `docker compose --profile gpu up --build qiraati-gpu`. This builds with CUDA torch and needs the
  NVIDIA container toolkit.
- **UI demo without the model:** `QIRAATI_BACKEND=synthetic docker compose up --build`. A banner says the results
  are synthesised; the audio is not listened to.
- **Phones:** `QIRAATI_LAN_HOST=<LAN-IP> docker compose up -d`, then use the phone button in the header (QR code).
  The microphone needs `https://<LAN-IP>:8443` (self-signed); uploads work over http. See
  [Phones](#phones-on-the-same-wi-fi).
- **Stop:** `docker compose down` (the model and caches stay in their volumes).

Without Docker (Python ≥ 3.10):

```bash
pip install -e ".[web,model,test]"
pip install --no-deps quran-muaalem==0.4.2   # its metadata pins nemo-toolkit (training only); inference needs none
qiraati-web                                   # http://127.0.0.1:8000  (HOST / PORT to change)
```

On CPU (8 threads), one ayah of 5–20 s takes about 5–30 s. The first request after start also waits for the
model to load. Requests are cached by audio and reference, so the same recording assessed again comes back in
seconds.

## The app

1. **Choose the ayah.**
   - Pick the qira'ah: Hafs, Warsh, Shu'bah or **Auto-detect**.
   - Pick the surah and ayah. Warsh uses the Madani count, and the app shows the matching ayah in the other count
     (for example, Warsh 2:3 = Hafs 2:4).
   - Choose the **feedback** mode: *Practice* (hints only) or *Strict* (red only for a reading with a signed-off
     calibration; otherwise the app says so and shows hints). Optionally set the sensitivity, and the reciter's age
     and voice. Each reading shows its gate badge: *Calibrated & signed off*, *Calibrating* or *Unverified*.
2. **Record** with the microphone, or **upload / drop** an audio file (MP3, WAV, OGG, M4A, WebM).
   - Audio is decoded and resampled in the browser to 16 kHz mono WAV, the model's input.
   - The waveform is shown, and clicking it plays from that point.
3. **Analyze.** Progress shows the stage, the elapsed time and an estimate learned from your own past sessions.
   **Directly under the ayah**, every word that needs attention gets a card: its error % (100 − GoP), expected vs
   heard for each rule, **▶ You** (your own word) and **▶ Reciter** (the same word sliced from a real expert
   recording of the selected reading: al-Husary for Hafs, al-Dosary for Warsh; for Shu'bah, Hafs is offered as a
   labelled fallback only on words both readings pronounce identically). Never synthesised speech. Below that:
   - **Dashboard:** Overall accuracy, Qira'ah match confidence, Tajweed compliance and GoP. Each is defined in
     its tooltip and in the API's `metrics.definitions`.
   - **Qira'ah detection:** the posterior of each reading. It also lists the *variation points* that decided it,
     each with its log-likelihood margin (for example, عَلَيْهُ ↔ عَلَيْهِ +15.8 for Hafs).
   - **The ayah, highlighted:** letters coloured by state (red needs correction, amber practice hint, green
     correct). A letter error (lahn jali) shows as a wavy underline. Click a word to hear it.
   - **Findings table:** rule name (Arabic + English), family, expected vs heard, the time with ▶ replay of that
     exact snippet, status (calibrated verdict vs uncalibrated hint), and how to fix it. Filter by *Needs
     attention* or *All rules*.
   - **Ahkam reference tab:** every rule with its description and tip, and the madd lengths per reading.
   - **Dashboard tab:** sessions, average accuracy and tajweed, median analysis time, accuracy per reading, the
     calibration-gate state of each reading (with its measured precision and false-red bound), and recent
     sessions. History stays in the browser (localStorage).
   - Light and dark themes, Arabic and English, loading and error states, and banners. Banners cover re-record
     (noise, clipping, cut-off), *the recording doesn't match this ayah*, and *practice mode* for uncalibrated
     readings.

The app helps you study. It does not make rulings, and the footer says so in both languages.

## Architecture

```mermaid
flowchart LR
    subgraph UI["qiraati.web"]
        B["Browser SPA<br/>record / upload, 16 kHz WAV,<br/>waveform, highlights, replay"] -->|"POST /api/assess"| F["FastAPI<br/>limits, errors, threadpool"]
    end
    subgraph E["qiraati.engine"]
        F --> C["condition + preflight<br/>(SNR, clipping, truncation)"]
        C --> M["quran-muaalem<br/>one shared model, cached"]
        M --> D["qira'ah detection<br/>CTC log-likelihood of each<br/>reading's phoneme string"]
        D --> A["tajweed_eval.assess<br/>Stage 1 rules → Stage 2 features<br/>→ Stage 3 conformal judge"]
        A --> X["explain: ahkam names AR/EN,<br/>expected vs heard, tips,<br/>times, GoP, letter ranges"]
    end
    subgraph RD["readings (plugins)"]
        H["Hafs: Tanzil text,<br/>frozen judge"]
        W["Warsh: KFGQPC text,<br/>dabt map, 9 rules"]
        S["Shu'bah: Hafs text + farsh,<br/>idraj, imala, 3 rules"]
    end
    RD --> D
    RD --> A
```

- **`tajweed_eval`** is the engine. It turns text into rules (Stage 1), audio into features (Stage 2) and
  features into calibrated verdicts (Stage 3). It never imports the product layer, and an import-boundary test
  enforces that.
- **`qiraati`** is the product layer:
  - The reading registry, and one plugin per reading. Each plugin provides a phonetizer, a tagger,
    `ReadingRule`s and hypotheses.
  - `engine.py` handles detection, assessment and explanations.
  - `ahkam.py` is the bilingual catalog of rules.
  - `web/` is the API and the frontend.
- **Adding a reading** means writing a plugin with its text, phonetizer, tagger and rules, then adding a
  registry entry. The engine and UI need no change. Shu'bah was added this way.

## Readings

| | **Hafs 'an 'Asim** | **Warsh 'an Nafi' (al-Azraq)** | **Shu'bah 'an 'Asim** |
|---|---|---|---|
| Status | partial: core rules calibrated (frozen `judge.json`) | drill-only (uncalibrated) | drill-only (uncalibrated) |
| Text / count | Tanzil Uthmani, Kufan | KFGQPC Warsh v0.10, Madani (6,214) | Hafs text + farsh edits, Kufan |
| Reading rules | 44 shared rules | + naql, badal 2/4/6, taqlil, Azraq ra, lam taghliz, ibdal, two hamzas, silah of mim al-jam', leen mahmuz, idgham farshi | + farsh (عَلَيْهِ ٱللَّهَ, أَنسَىٰنِيهِ, فِيهِ مُهَانًا, يُؤَدِّهْ, مُجْرَىٰهَا, ءَأَعْجَمِىٌّ), idraj in place of Hafs's four saktat, imala of the opening letters |
| Verdicts | `correct` / `needs_correction` with conformal bounds; the rest are hints | hints only, never red | hints only, never red |
| Docs | [technical reference](#technical-reference-the-tajweed_eval-engine) | [WARSH_RULES.md](qiraati/readings/warsh_azraq/WARSH_RULES.md) | [SHUBA_RULES.md](qiraati/readings/shuba_shatibiyya/SHUBA_RULES.md) |

**Why Shu'bah was the third reading.** It integrates most cleanly with the acoustic model and text tooling.
- Shu'bah shares 'Asim's text, Kufan count and usul with Hafs. quran-transcript (Hafs-only) therefore
  phonetizes it exactly once the word-level farsh and the idraj attributes are applied.
- Every difference falls inside the model's phoneme set: imala ۪ / ـ, tasheel ٲ, sakt ۜ.
- Qalun would need a new text source, a new count, and phonemes the reference phonetizer cannot produce
  (sila of mim al-jam' optionality, tasheel patterns).

## Supported Ahkam

Every finding carries the rule name in Arabic and English, its family, the expected form (counts for madd), what
was heard, its time span in the recording, the word and letters it covers, and a corrective tip.

| Family | Rules |
|---|---|
| Noon sakinah & tanween | izhar, idgham with / without ghunnah, iqlab, ikhfa |
| Meem sakinah | ikhfa shafawi, idgham mithlayn, izhar shafawi |
| Ghunnah | noon / meem mushaddad |
| Madd | tabi'i, muttasil, munfasil, lazim kalimi / harfi (muthaqqal / mukhaffaf), harfi tabi'i, 'arid lil-sukun, leen, leen harfi, badal, 'iwad, silah sughra / kubra; lengths per reading (see the *Ahkam reference* tab) |
| Qalqalah | sughra, kubra, akbar |
| Heavy & light | tafkheem / tarqeeq: isti'la letters, ra, the lam of the Name; Warsh: Azraq ra, lam taghliz |
| Idgham & lam | mutamathilain, mutajanisain, mutaqaribain, lam shamsiyya / qamariyya, tashdeed |
| Hamz & joining | hamzat al-wasl, iltiqa' al-sakinayn; Hafs: tasheel (ءَا۬عْجَمِىٌّ), ibdal; Warsh: naql, ibdal, two hamzas (tasheel / ibdal) |
| Imalah & taqlil | Hafs: imalah (مَجْر۪ىٰهَا), ishmam (تَأْمَ۫نَّا); Warsh: taqlil; Shu'bah: imala of the opening letters |
| Waqf & sakt | stop forms, Hafs's saktat, Shu'bah's idraj |
| Farsh | Shu'bah's word-level variants |

## How results are computed

- **Qira'ah detection.**
  - Each candidate reading's whole-ayah phoneme string is scored against the model's CTC phoneme posteriors.
  - The log-likelihoods go through a softmax at 3 nats (`DETECT_TEMPERATURE`, verify on labelled readings).
  - Readings pronounced identically on an ayah share one group, and the app says that nothing in the audio
    separates them.
  - The *variation points* swap each differing stretch into the best reading and report the change in
    likelihood.
- **Cross-riwayah safety.** A word read in another reading's form is reported through that reading's own rule
  as a practice hint ("Heard: Hafs's form"). It is never called a letter error.
- **GoP.** Posterior-ratio Goodness of Pronunciation adapted to CTC (blank excluded). For each word it is
  100 · exp(mean GoP). It is descriptive and uncalibrated.
- **Metrics.**
  - *Overall accuracy:* words with GoP ≥ 50 and no letter error.
  - *Tajweed compliance:* findings that are correct or likely correct, over findings with a determination.
  - *Qira'ah match:* the posterior of the reading used.
  - *GoP:* the mean word GoP.
- **Practice hints, not verdicts.**
  - Uncalibrated madds are hinted from the measured length: ≥ 1.5 counts short, or ≥ 2.5 counts past the longest
    allowed length.
  - Heavy / light hints need both of their cues (the model's sifa head and vowel F2) to agree.
  - Hints are never red.

## Feedback modes and the calibration gate

| Mode | What can be red |
|---|---|
| **Practice** (default) | nothing: every finding is a hint to practise |
| **Strict** | findings of a reading whose gate is **verified**; for any other reading the response says *Calibrating / Unverified* and shows hints |

A reading is **verified** only when `runs/cal_<riwayah>.json` (mounted at `/data/cal` in Docker):

1. holds speaker-grouped, out-of-fold evidence that passes every threshold in `qiraati/gate.py`: at least 30
   speakers and 300 judged slots, red precision ≥ 0.90, false-red upper 95% bound ≤ 0.02, AUC ≥ 0.90, clip
   false-alarm upper bound ≤ 0.10;
2. names the judge that is loaded (sha256) and was fitted under the rules that are running;
3. carries a named reviewer's sign-off, and has not been edited since (content hash).

```bash
qiraati cal status                                               # state and reasons per reading
qiraati cal build --reading hafs_shatibiyya --judge … --report …/stage3_report.csv --summary …/stage3_summary.txt
qiraati cal sign --reading hafs_shatibiyya --by "<name>" --role "<qualification>" --statement "<what was checked>"
```

Today, Hafs passes every numeric threshold (150 adult speakers, red precision 0.963, false-red bound 0.014, clip
false-alarm bound 0.080), but stays **calibrating**: its judge was fitted under rules that no commit reproduces,
and nobody has signed it. Warsh and Shu'bah are **unverified** (no labelled learner data yet). Recalibration runs
on Colab: [notebooks/colab_calibration.ipynb](notebooks/colab_calibration.ipynb) /
`scripts/colab_calibrate.py hafs|warsh|shuba`. Details are in [docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md).

## Evaluation on real reciters

```bash
qiraati eval build --out runs/eval        # EveryAyah clips + edited faults -> runs/eval/manifest.json
qiraati eval run --manifest runs/eval/manifest.json    # -> eval_summary.json, eval_cases.jsonl
```

The manifest uses real expert recordings only (`internal_research_only`, cached locally, never committed):

- **clean:** nothing should be flagged;
- **auto-detect:** the reciter's reading must be found;
- **wrong ayah:** must be reported as a mismatch;
- **cross-reading:** Hafs audio graded as Shu'bah at 48:10 / 18:63, and Warsh audio graded as Hafs;
- **edited faults:** a word cut, a word swapped, a long madd cut to one count, a natural madd held to six, and a
  silence inside a word.

Faults an edit cannot produce honestly are listed as `needs_recording` coverage gaps, with what to record: خِ read
as قِ, a light lam of the Name, a dropped ghunnah, a missing qalqalah. Warsh ayat with no single Kufan-grid file
(e.g. 55:63) are skipped with a reason.

The summary gives, per reading:
- case accuracy;
- word-level precision, recall and F1;
- false-flag rate on clean words;
- latency p50 / p95;
- a concurrency and cache check.

Results for this release: [docs/READINESS.md](docs/READINESS.md).

## Phones on the same Wi-Fi

1. Start the app with `QIRAATI_LAN_HOST=<LAN-IP>` set to this computer's address (`ipconfig` / `ip addr`).
2. Press the phone button in the header and scan the QR code.
3. Phones allow the microphone only over **https**. The app also listens on `https://<LAN-IP>:8443` with a
   self-signed certificate, generated once into the cache volume. Accept the warning once. Upload works over http.
4. Outside Docker: `QIRAATI_HTTPS_PORT=8443 HOST=0.0.0.0 qiraati-web` (needs `pip install -e ".[lan]"`).
5. Allow ports 8000 and 8443 on private networks in the firewall.

## Share the image

```bash
docker compose build && mkdir -p dist
docker save qiraati:cpu -o dist/qiraati-cpu.tar             # receiver: docker load -i qiraati-cpu.tar
docker tag qiraati:cpu ghcr.io/<org>/qiraati:1.2.0 && docker push ghcr.io/<org>/qiraati:1.2.0   # or a registry
```

The image does not contain:
- the model weights;
- reciter audio;
- calibration artifacts.

[docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md) shows how to ship the model cache with the image for offline use.

## Local development

```bash
pip install -e ".[web,model,test]" && pip install --no-deps quran-muaalem==0.4.2
pytest -q                                # fast tier (~4 min on Windows)
pytest -q --tier slow                    # + cross-validated calibration, whole-Quran sweeps (~1 h)
QIRAATI_BACKEND=synthetic qiraati-web    # UI work without the model
python scripts/freeze_hafs.py --check    # Hafs v1 baseline still byte-identical?
```

```python
from qiraati.engine import Engine
import soundfile as sf
wave, sr = sf.read("recitation.wav")                       # 16 kHz mono
r = Engine().assess(wave, 48, 10, "auto")                  # or hafs / warsh / shuba
print(r["detection"]["detected"], r["metrics"])
for it in r["items"]:
    if it["state"] in ("needs_correction", "likely_needs_correction"):
        print(it["word"], it["rule_name_en"], it["expected_en"], "|", it["recited_en"], it["t_start"], it["tip_en"])
```

Configuration is through environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `QIRAATI_BACKEND` | `muaalem` | `synthetic`: UI demo; never listens |
| `QIRAATI_DEVICE` | auto | `cpu` or `cuda` |
| `QIRAATI_CACHE` | `qiraati_cache` | posterior cache |
| `QIRAATI_HAFS_JUDGE` | `notebooks/stage3_out/judge.json` | calibrated Hafs judge |
| `QIRAATI_CAL_DIR` | `runs/` (`/data/cal` in Docker) | calibration-gate artifacts `cal_<riwayah>.json`; non-Hafs judges in `judges/` |
| `QIRAATI_JUDGE_DIR` | `<cal dir>/judges` | Warsh / Shu'bah judges (registry file names) |
| `QIRAATI_REFERENCE_AUDIO` | `on` | `off`: no reciter clips (no downloads) |
| `QIRAATI_HTTPS_PORT` | unset (`8443` in Docker) | also serve https with a self-signed certificate (phone microphones) |
| `QIRAATI_LAN_HOST` | auto | the LAN address shown in the phone dialog / QR (required in Docker) |
| `QIRAATI_PRELOAD` | `1` | load the model at startup |
| `QIRAATI_WORKERS` | `1` | concurrent assessments |
| `QIRAATI_MAX_SECONDS` | `120` | maximum recording length |
| `QIRAATI_MAX_UPLOAD_MB` | `25` | maximum upload size |
| `HF_HOME` | `~/.cache/huggingface` | model weights |

## HTTP API

Interactive docs are at `/api/docs`.

| Endpoint | |
|---|---|
| `GET /api/health` | model state (`idle` / `loading` / `ready` / `error` / `synthetic`), device, limits |
| `GET /api/readings` | the assessable readings, with maturity and numbering |
| `GET /api/surahs` | 114 surahs: Arabic and English names, Kufan and Madani ayah counts |
| `GET /api/ayah?sura&aya&reading` | the words of an ayah in a reading, and its ayah in the other count |
| `GET /api/rules?reading` | the Ahkam catalog (AR / EN names, descriptions, tips) and madd lengths per reading |
| `POST /api/assess` | multipart `audio`, `sura`, `aya`, `reading` (`auto` / `hafs` / `warsh` / `shuba`), optional `age`, `gender`, `mode` (`gentle` / `standard` / `strict` sensitivity), `policy` (`practice` / `strict`); the response carries `gate` |
| `GET /api/gate` | calibration-gate state, reasons and metrics per reading |
| `GET /api/reference?sura&aya&reading` | the expert reciter clip for an ayah, per-word times, and a notice (fallback / unavailable) |
| `GET /api/reference/audio?sura&aya&reading` | the cached reciter MP3 |
| `GET /api/lan` | LAN URLs and QR codes for phones |

Errors are returned as JSON: 413 too large or too long, 415 unreadable audio, 422 bad request (with a reason),
503 model unavailable.

## 1.2.0: calibration gate, reciter replay, evaluation, phones

- **Calibration gate** (`qiraati/gate.py`, `qiraati cal …`):
  - strict red only with a signed-off, threshold-passing, tamper-evident artifact;
  - a *Calibrating / Unverified* banner and badges everywhere else.
- **Practice / Strict** feedback modes in the API and the UI.
- **Expert reciter replay** (`qiraati/reference.py`):
  - real EveryAyah recordings, aligned word by word by the same engine;
  - a Shu'bah fallback limited to identical words;
  - Warsh numbering handled; no clip for 55:63.
- **Evaluation kit** (`qiraati/evalkit.py`, `qiraati eval …`):
  - 129 real-audio cases;
  - per-reading accuracy, P/R/F1, latency p50/p95;
  - a concurrency and cache check.
- **Recalibration pipeline** for all three readings (`qiraati/recal.py`, `scripts/colab_calibrate.py`, Colab
  notebook). Warsh and Shu'bah judges load from the calibration folder.
- **UI:**
  - the ayah stage with word-by-word correction cards;
  - a dashboard tab;
  - a phone dialog with QR codes;
  - https for phone microphones;
  - a phone-width layout;
  - elapsed / ETA progress;
  - an AI-model disclosure (QML-1.0).
- **Speed:** a warm-up forward pass at startup, on top of silence trimming, the atomic posterior cache and bounded
  workers.
- **Fixes:**
  - `rules_version` now orders files as Linux does: Windows sorted them case-insensitively, so the hash differed
    across platforms;
  - the Warsh EveryAyah URLs in `examples/warsh_calibration` pointed at 404s (the folders live under
    `data/warsh/`).
- **Decision memo** (models, datasets, licences): [docs/DECISION_MEMO.md](docs/DECISION_MEMO.md).

## 1.1.0: the Qiraati app

The release adds the app, the Shu'bah plugin and the reading-aware engine, and fixes issues found in an audit
with real recitations (Husary, Hafs; Dosary, Warsh):

- **`rules_version` was CRLF-sensitive.** A Windows checkout hashed differently from Linux and Colab, so every
  assessment said *recalibrate*. Line endings are now normalised and `__pycache__` is ignored.
- **The model hook raced.** A forward hook on the shared model could capture another request's output. Forwards
  are now serialised under `inference_mode`.
- **The posterior cache leaked file handles** (the npz was never closed), wrote non-atomically, and crashed on a
  corrupt file. It now closes the file, writes atomically (`os.replace`), and treats a corrupt file as a cache
  miss.
- **`load_wave` crashed on Windows** (NamedTemporaryFile) and with a path but no bytes. It now also rejects
  empty audio.
- **`assess()` always fed Hafs text to the model's sifa heads**, whatever the reading. It now takes the reading's
  reference (`model_ref_fn`) and refuses to assess another reading without one.
- **Tafkheem false positives.** The tafkheem head's third class, *lowest-degree heaviness* (خِ, قِ), was
  dropped, so correct isti'la letters with kasra read as *light*. It is now counted as heavy.
- **Uncalibrated heavy / light hints** backed by a single cue are now withdrawn. The head alone misread the lam
  of the Name on expert recitations.
- **Boundary bleed.** Greedy decoding caught the neighbour's sound at a word edge (وَمَآ heard as «وَمَااااء»
  before أُنزِلَ), and expert recitations were reported as lahn jali. Neighbour sounds are now dropped, but only
  when they match the neighbour.
- **Missed stops.** A pause whose word end the aligner had stretched into the silence (a silah dropped at a stop)
  was ignored. It is now a stop.
- **Packaging.** Data files read at runtime (golden ayat, hamzat al-wasl, Warsh texts, web assets) were
  missing from non-editable installs.
- **Dependencies.** quran-muaalem pins nemo-toolkit and quran-transcript ≥ 0.7.4. It is installed `--no-deps`
  against the pinned quran-transcript 0.7.2.
- **Timestamps** are reported in the caller's audio (input trimming is undone), and the Shu'bah reference keeps
  sakt in the model vocabulary.

Already in place before this release and verified in the audit:
- **Class imbalance and overfitting:** per-rule conformal pools, speaker-grouped cross-validation, and
  L2-regularised logistic scores.
- **Noisy audio:** the pre-flight gate checks SNR, clipping, truncation and speech fraction.
- **Resampling:** to 16 kHz mono with `resample_poly`; the browser resamples to the same format.

## Roadmap & reviewer sign-off

| Item | State |
|---|---|
| Hafs v1 freeze, guardrails, test tiers, run manifests | ✅ done |
| Reading layer: dispatch, `Phonetizer`, `ReadingRule`, registry (Hafs, Warsh, Shu'bah, 17 planned) | ✅ done |
| Warsh text, dabt mapping, rule set, phonetic layer, alignment benchmark | ✅ implemented · `(verify)` items **pending review** |
| Shu'bah plugin (farsh, idraj, imala) | ✅ implemented · **pending review** ([SHUBA_RULES.md](qiraati/readings/shuba_shatibiyya/SHUBA_RULES.md)) |
| Web app, Docker, qira'ah detection, GoP | ✅ done |
| Calibration gate, strict / practice modes, reciter replay, evaluation kit, phone access | ✅ done (1.2.0) |
| Recalibrate the Hafs judge on the current rules (its rules hash matches no commit), then reviewer sign-off | ⏳ `scripts/colab_calibrate.py hafs` on Colab |
| Labelled Warsh / Shu'bah data → `judge_warsh_v1.json`, `judge_shuba_v1.json` | ⏳ planned: until then both stay drill-only |
| Detection temperature and madd hint margins tuned on labelled readings | ⏳ planned |

The Warsh text is used for internal research and academic evaluation. Check with KFGQPC before any public
redistribution ([source.json](qiraati/readings/warsh_azraq/data/source.json)).

## Key documents

- [WARSH_RULES.md](qiraati/readings/warsh_azraq/WARSH_RULES.md) and [SHUBA_RULES.md](qiraati/readings/shuba_shatibiyya/SHUBA_RULES.md): every reading rule, how it is tagged, and its status
- [DABT.md](qiraati/readings/warsh_azraq/DABT.md): the KFGQPC dabt mapping, checks, and sign-off table
- [rules_registry.py](qiraati/readings/warsh_azraq/rules_registry.py): Warsh allowed values and exception lists
- [docs/DECISION_MEMO.md](docs/DECISION_MEMO.md): models, datasets and licences · [docs/READINESS.md](docs/READINESS.md): per-reading readiness and verification · [docs/TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md): run, phones, image export, recalibration, commits · [docs/DATASETS.md](docs/DATASETS.md): Warsh / Shu'bah dataset selection matrix, intake (`qiraati data …`) and the staged plan · [docs/ANNOTATION_GUIDELINES.md](docs/ANNOTATION_GUIDELINES.md): blind labelling of Warsh / Shu'bah learner recordings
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
