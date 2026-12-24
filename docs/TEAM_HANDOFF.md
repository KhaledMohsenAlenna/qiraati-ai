# Team handoff: run, test on a phone, share the image, recalibrate

For teammates who run the app or test it, and for engineers who continue the calibration. Commands are given for
Windows PowerShell and for macOS / Linux, where they differ.

## 1. Run on a desktop (Docker, CPU)

```bash
git clone https://github.com/KhaledMohsenAlenna/qiraati-ai.git && cd qiraati-ai
docker compose up -d --build              # first build ~10 min; the model (~2.4 GB) downloads on first start
docker compose logs -f qiraati            # wait for "model ready" / "model warm-up forward"
# open http://localhost:8000
docker compose down                       # stop (volumes keep the model and caches)
```

- **Reuse a Hugging Face cache you already have** (skips the 2.4 GB download):
  - PowerShell: `$env:QIRAATI_HF_CACHE="$env:USERPROFILE\.cache\huggingface"; docker compose up -d`
  - bash: `QIRAATI_HF_CACHE=~/.cache/huggingface docker compose up -d`
- **UI demo without the model:** `QIRAATI_BACKEND=synthetic docker compose up -d`. Results say *DEMO* and are not
  from your audio.
- **NVIDIA GPU:** `docker compose --profile gpu up -d --build qiraati-gpu`.

## 2. Test on a phone (same Wi-Fi)

1. Find the computer's LAN address. Windows: `ipconfig` (IPv4 Address). macOS: `ipconfig getifaddr en0`. Linux:
   `hostname -I`.
2. Start the app with that address, so it can show the link and a QR code:
   - PowerShell: `$env:QIRAATI_LAN_HOST="<LAN-IP>"; docker compose up -d`
   - bash: `QIRAATI_LAN_HOST=<LAN-IP> docker compose up -d`
3. On the desktop, click the **phone icon** in the header and scan the QR code with the phone camera.
4. **Microphone:** phones allow it only over https.
   - Open `https://<LAN-IP>:8443`. The certificate is self-signed and generated on first start, so accept the warning
     once.
   - Uploading an MP3 or WAV also works over plain `http://<LAN-IP>:8000`.
5. If the phone can't connect, allow ports 8000 and 8443 through the desktop firewall on private networks.
   - Windows, admin PowerShell:
     `New-NetFirewallRule -DisplayName qiraati -Direction Inbound -Protocol TCP -LocalPort 8000,8443 -Action Allow -Profile Private`

**What to check on the phone:**
1. Pick a surah and ayah, and a reading (or Auto-detect).
2. Record or upload, then press **Analyze**.
3. Under the ayah, each flagged word shows:
   - its error %;
   - expected vs heard;
   - **▶ You**, which replays your own word;
   - **▶ Reciter**, which plays the expert's word. For Shu'bah this is Hafs as a fallback, with a notice.
4. The **Dashboard** tab lists your sessions. They are kept only in that browser.

## 3. Share the image without a registry

```bash
docker build -t qiraati:cpu .                                    # or: docker compose build
mkdir -p dist
docker save qiraati:cpu -o dist/qiraati-cpu.tar                  # ~1.8 GB; dist/ is git-ignored
# optional: ship the model cache too, so the receiver needs no internet
docker run --rm -v qiraati-ai_hf-cache:/v -v "$PWD/dist":/b alpine tar czf /b/hf-cache.tgz -C /v .
```

**On the receiving machine:**

```bash
docker load -i qiraati-cpu.tar
docker volume create qiraati-ai_hf-cache
docker run --rm -v qiraati-ai_hf-cache:/v -v "$PWD":/b alpine tar xzf /b/hf-cache.tgz -C /v   # if shipped
docker compose up -d          # with this repo's docker-compose.yml (no --build: the loaded image is used)
```

**Or use a registry:**
`docker tag qiraati:cpu ghcr.io/<org>/qiraati:1.2.0 && docker push ghcr.io/<org>/qiraati:1.2.0`. Then set
`image:` in the compose file to that tag.

**Not in the image:**
- the model weights;
- reciter audio, which is fetched from EveryAyah and cached in the `qiraati-cache` volume as `internal_research_only`;
- calibration artifacts, which are mounted read-only from `./runs`.

## 4. Verify a build (what was run for 1.2)

```bash
pip install -e ".[web,model,test,lan]" && pip install --no-deps quran-muaalem==0.4.2
python scripts/freeze_hafs.py --check                     # Hafs v1 baseline intact
python -m pytest -q                                       # fast tier
python -m pytest -q --tier slow                           # slow tier (about 1-2 h on CPU)
qiraati cal status                                        # gate state per reading
qiraati eval build --out runs/eval && qiraati eval run --manifest runs/eval/manifest.json
```

## 5. Calibrate and open strict mode (Colab, GPU)

1. Open `notebooks/colab_calibration.ipynb` in Colab with a GPU runtime and run the cells. For Hafs, the notebook runs
   `python scripts/colab_calibrate.py hafs`.
   - It writes a new run folder, a per-rule comparison against the frozen baseline (`compare_with_frozen.csv`) and an
     unsigned `runs/cal_hafs.json`.
2. A qualified reviewer reads `stage3_summary.txt` and the comparison. If they agree:
   ```bash
   qiraati cal sign --reading hafs_shatibiyya --by "<name>" --role "<ijazah / qualification>" --statement "<what was checked>"
   ```
   Signing is refused while any threshold fails. Editing the file after signing closes the gate again.
3. Deploy:
   1. Copy `runs/cal_hafs.json` into the server's `./runs/`.
   2. Copy the run's `judge.json` to `./runs/judges/judge.json`.
   3. Set `QIRAATI_HAFS_JUDGE=/data/cal/judges/judge.json`.
   4. Run `docker compose up -d`.

   The dashboard's *Calibration gate* card turns **Calibrated & signed off**, and the **Strict** feedback mode shows
   red.
4. **Warsh / Shu'bah:**
   1. Collect labelled recordings: at least 5 readers to fit; at least 30 readers and 300 judged slots to pass.
      - Readers are pseudonymous; consent records are kept outside the repo.
      - Warsh uses `examples/warsh_calibration/*_template.csv`.
   2. Run `python scripts/colab_calibrate.py warsh|shuba --manifest … --labels …`.
   3. Sign and deploy as for Hafs, with the judge in `./runs/judges/<registry name>`.

## 6. Commit (when the team decides)

The working tree holds the whole 1.1 + 1.2 work, uncommitted. Suggested split:

```bash
git switch -c release/1.2
git add tajweed_eval/cache.py tajweed_eval/acoustic tajweed_eval/features tajweed_eval/runner/stage2.py tajweed_eval/assessment.py
git commit -m "fix(core): platform-stable rules hash, GoP, bleed-tolerant integrity, MP3 decoding, pause assignment"
git add qiraati/readings/shuba_shatibiyya qiraati/registry.py qiraati/ahkam.py tajweed_eval/eval/test_reading_layer.py
git commit -m "feat(shuba): Shu'bah (Shatibiyya) reading plug-in and bilingual Ahkam catalogue"
git add qiraati/engine.py qiraati/gate.py qiraati/reference.py qiraati/evalkit.py qiraati/recal.py qiraati/cli.py qiraati/web \
        tajweed_eval/eval/test_qiraati_app.py tajweed_eval/eval/test_qiraati_gate_eval.py
git commit -m "feat(app): calibration gate, expert reciter replay, evaluation kit, dashboard and phone access"
git add Dockerfile docker-compose.yml .dockerignore pyproject.toml scripts/colab_calibrate.py notebooks/colab_calibration.ipynb \
        examples/warsh_calibration docs README.md
git commit -m "build+docs: Docker CPU/GPU with LAN https, Colab recalibration, decision memo, handoff"
```

Never commit `runs/`, `dist/`, audio files or caches. `.gitignore` already excludes them.
