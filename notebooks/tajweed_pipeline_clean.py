# ── settings ─────────────────────────────────────────────────────────────────────────────
import os, pathlib

SOURCE = "qdat"            # "qdat": real model on obadx/qdat_bench · "synthetic": no model, plumbing only
LIMIT = 0                  # 0 = all 159 clips; e.g. 20 for a quick first pass (sensible on CPU)
RUN_TESTS = False          # the full pytest suite takes ~19 min with the phonetic layer; off for evaluation runs
DEVICE_OVERRIDE = None     # None = cuda if it works, else cpu; or force "cpu" / "cuda"
REPO_ZIP = "tajweed_eval_1_0_0.zip"   # Colab/local: the zip to unpack (any tajweed_eval*.zip is found too)
REPO_PATH = ""              # optional repo folder, e.g. /content/drive/MyDrive/tajweed_eval
REPO_URL = ""              # alternatively a git URL to clone
REFRESH_REPO = False       # True: recopy the package from the input even if a writable copy already exists
PREVIEW_AYAH, PREVIEW_PAUSE_AFTER = (5, 109), (10,)   # Stage 1 preview: 5:109 read with a stop after لَنَآ
K_FOLDS, SEEDS = 5, 10     # Stage 3: speaker-grouped CV; everything (tier-2 scale, scorers, thresholds) fit in-fold
TRADEOFF_ALPHAS = (0.005, 0.0075, 0.01, 0.02)   # per-slot FR targets for the clip-false-alarm trade-off table
RECITATION_PROFILE = "hafs_shatibiyyah"   # or "hafs_tayyibah": 2-harakah qasr of the munfasil allowed

# ── runtime & paths (absolute, so the os.chdir in the setup cell cannot move them) ───────
IN_KAGGLE = pathlib.Path("/kaggle/working").is_dir()
IN_COLAB = not IN_KAGGLE and (pathlib.Path("/content").is_dir() or "COLAB_RELEASE_TAG" in os.environ)
RUNTIME = "kaggle" if IN_KAGGLE else "colab" if IN_COLAB else "local"
WORK_DIR = pathlib.Path("/kaggle/working" if IN_KAGGLE else "/content" if IN_COLAB else os.getcwd()).resolve()
OUT_DIR = str(WORK_DIR / "stage2_out")      # Stage 2 tables
OUT3 = str(WORK_DIR / "stage3_out")         # Stage 3 tables + judge.json
CACHE_DIR = str(WORK_DIR / "stage2_cache")  # model outputs keyed by audio:model:rules (kept by Kaggle's Save Version)
RESULTS_ZIP = str(WORK_DIR / "tajweed_eval_results.zip")
RUN_M0_GATE = True         # M0 acceptance gate around Stage 3 (adds one Stage 3 run: the v0.6.1 reproduction)
# the frozen reader split: made once from qdat_bench's reader ids, then only loaded (it is deterministic, so a new
# session rebuilds the same file); Stage 3 then uses the development readers only
SPLIT_PATH = str(pathlib.Path(OUT3) / "split" / ("tajweed_split_v1.json" if SOURCE == "qdat" else "synthetic_split.json"))
print(f"runtime: {RUNTIME} | work dir: {WORK_DIR}")

import re, sys, shutil, socket, stat, subprocess, zipfile
from importlib import metadata

def _version(pkg_dir):
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (pkg_dir / "__init__.py").read_text(encoding="utf-8"))
    return tuple(int(x) for x in re.findall(r"\d+", m.group(1))) if m else (0,)

def _find_pkgs(root, depth=5):
    # every tajweed_eval/ package directory under root, at most `depth` levels down
    root, found = pathlib.Path(root), []
    if not root.is_dir():
        return found
    for d, dirs, files in os.walk(root):
        rel = pathlib.Path(d).relative_to(root)
        if len(rel.parts) >= depth or rel.name in ("__pycache__", ".git", "stage2_cache", "stage2_out", "stage3_out"):
            dirs[:] = []; continue
        if rel.name == "tajweed_eval" and "__init__.py" in files:
            found.append(pathlib.Path(d)); dirs[:] = []
    return found

def _find_zips(roots):
    return [z for r in roots if pathlib.Path(r).is_dir() for z in sorted(pathlib.Path(r).rglob("tajweed_eval*.zip"))
            if len(z.relative_to(r).parts) <= 5]

def _make_writable(root):                    # Kaggle inputs are read-only; copies must not inherit that
    for d, dirs, files in os.walk(root):
        for n in [d, *(os.path.join(d, f) for f in files)]:
            os.chmod(n, os.stat(n).st_mode | stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if os.path.isdir(n) else 0))

TARGET = WORK_DIR / "tajweed_repo"           # the writable copy everything runs from
existing = TARGET / "tajweed_eval" if (TARGET / "tajweed_eval" / "__init__.py").exists() else None

def _configured_package(path):
    if not path:
        return None
    root = pathlib.Path(path).expanduser().resolve()
    candidates = (root, root / "tajweed_eval")
    return next((p for p in candidates if p.name == "tajweed_eval" and (p / "__init__.py").is_file()), None)

if (REPO_PATH.startswith("/content/drive/") and not pathlib.Path(REPO_PATH).expanduser().exists()
        and IN_COLAB):
    from google.colab import drive
    drive.mount("/content/drive")
source = _configured_package(REPO_PATH)
if REPO_PATH and source is None:
    raise AssertionError(f"REPO_PATH does not contain tajweed_eval/__init__.py: {REPO_PATH}")

# 1. a package folder in a read-only Kaggle input (Kaggle unpacks uploaded zips); the newest version wins
inputs = sorted(_find_pkgs("/kaggle/input", depth=6), key=_version) if IN_KAGGLE else []
source = source or (inputs[-1] if inputs else None)
# 2. otherwise a zip: inside a Kaggle input, in the work dir, or in the current dir
if source is None:                       # a zip newer than the existing copy replaces it (version check below)
    zips = (_find_zips(["/kaggle/input"]) if IN_KAGGLE else []) + \
           [z for z in (WORK_DIR / REPO_ZIP, pathlib.Path.cwd() / REPO_ZIP) if z.exists()] + \
           sorted(set(WORK_DIR.glob("tajweed_eval*.zip")) | set(pathlib.Path.cwd().glob("tajweed_eval*.zip")))
    if zips:
        tmp = WORK_DIR / "_tajweed_unzip"; shutil.rmtree(tmp, ignore_errors=True)
        zipfile.ZipFile(zips[0]).extractall(tmp)          # pure Python: no `!unzip`, and the zip may be read-only
        found = _find_pkgs(tmp)
        assert found, f"{zips[0]} holds no tajweed_eval/ package"
        source = found[0]; print("unpacked", zips[0])
# 3. otherwise a git clone
if source is None and existing is None and REPO_URL:
    subprocess.run(["git", "clone", "-q", REPO_URL, str(TARGET)], check=True)
    existing = TARGET / "tajweed_eval"
# 4. local development: the repo this notebook sits in
if source is None and existing is None:
    local = _find_pkgs(pathlib.Path.cwd(), depth=2) + _find_pkgs(pathlib.Path.cwd().parent, depth=2)
    if local:
        existing = local[0]; TARGET = existing.parent

assert source or existing, ("tajweed_eval not found. Kaggle: Add Input → a dataset containing the project. "
                            f"Colab: set REPO_PATH / REPO_URL or place {REPO_ZIP} in {WORK_DIR}.")
if source is not None and (existing is None or REFRESH_REPO or _version(source) != _version(existing)):
    if source.parent.resolve() != TARGET.resolve():
        shutil.copytree(source.parent, TARGET, dirs_exist_ok=True, copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.zip", "stage2_cache", "stage2_out",
                                                      "stage3_out", "_tajweed_unzip"))
        _make_writable(TARGET)
        print("copied", source.parent, "->", TARGET)
shutil.rmtree(WORK_DIR / "_tajweed_unzip", ignore_errors=True)
REPO = TARGET.resolve()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))       # no editable install: nothing to restart for, and edits are picked up live
os.chdir(REPO)
print("package:", REPO / "tajweed_eval", "| version", ".".join(map(str, _version(REPO / "tajweed_eval"))))

# ── dependencies (Kaggle and Colab; locally you manage your own environment) ─────────────
import runpy
PINNED = runpy.run_path(str(REPO / "tajweed_eval" / "pins.py"))["requirements"]()   # stdlib only: imports nothing
deps = ["pytest", "scikit-learn"]
if SOURCE == "qdat":
    deps += [*PINNED, "datasets", "soundfile", "librosa"]

def _online(host="pypi.org", port=443, timeout=5):
    try:
        socket.create_connection((host, port), timeout=timeout).close(); return True
    except OSError:
        return False

def _versions(names):
    out = {}
    for n in names:
        try: out[n] = metadata.version(n)
        except metadata.PackageNotFoundError: out[n] = None
    return out

RESTART_NEEDED = False
# the runtime's own builds of these stay as they are: torch matches the GPU driver, and scipy / sklearn are compiled
# against this numpy (upgrading numpy under them is what broke scipy.stats until a restart)
HOLD = {"torch": "torch", "numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "scikit-learn": "sklearn"}
if IN_KAGGLE or IN_COLAB:
    if not _online():
        msg = "No internet. Kaggle: Settings → Internet → On (needs a phone-verified account)."
        if SOURCE == "qdat":
            raise RuntimeError(msg + " SOURCE='qdat' needs pip and the Hugging Face download.")
        print("⚠", msg, "Continuing without installs (SOURCE='synthetic').")
    else:
        watch = {**HOLD, "transformers": "transformers"}
        before = _versions(watch)
        cons = WORK_DIR / "_constraints.txt"
        pip = [sys.executable, "-m", "pip", "install", "-q", *deps, "-c", str(cons)]
        for held in (HOLD, {"torch": "torch"}):           # all held; if pip cannot resolve that, torch alone
            cons.write_text("".join(f"{k}=={before[k]}\n" for k in held if before[k]))
            r = subprocess.run(pip, capture_output=True, text=True)
            if r.returncode == 0:
                break
            print(f"⚠ install holding {', '.join(held)} failed; tail:\n", r.stderr[-600:])
        cons.unlink(missing_ok=True)
        print((r.stdout[-800:] + r.stderr[-800:]).strip() or "dependencies installed (" + ", ".join(deps) + ")")
        if r.returncode != 0:
            raise RuntimeError("pip install failed; see the output above")
        after = _versions(watch)
        changed = [f"{k} {before[k]} -> {after[k]}" for k in watch if before[k] != after[k]]
        imported = [c for c in changed if watch[c.split()[0]] in sys.modules]
        if changed:
            print("⚠ versions changed by the install:", ", ".join(changed))
        ok = subprocess.run([sys.executable, "-c", "import numpy, scipy.stats, sklearn"], capture_output=True, text=True)
        if imported or ok.returncode != 0:
            RESTART_NEEDED = True
            raise RuntimeError("RESTART NEEDED: " + (", ".join(imported) or ok.stderr.strip()[-300:]) +
                               ". Kaggle: Run → Restart & clear cell outputs, then Run All (the installs are then "
                               "no-ops). Colab: Runtime → Restart session, then Run all.")
print("runtime:", RUNTIME, "| source:", SOURCE, "| outputs:", OUT_DIR, OUT3)

import importlib
from types import ModuleType
if "imp" not in sys.modules:             # older IPython autoreload imports `imp`, which Python 3.12+ removed
    _imp = ModuleType("imp"); _imp.reload = importlib.reload; sys.modules["imp"] = _imp


import numpy as np, pandas as pd
try:
    from IPython.display import display
except ImportError:                      # plain Python (CI): print instead
    display = print
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 40)

from tajweed_eval.runner import preview, run_clips, wide_table, diagnostic_tables, diagnostics_text
from tajweed_eval.runner.stage2 import candidate_layers, run_qdat
from tajweed_eval.runner.demo import DEMO_85_1, demo_clips, demo_judge, read
from tajweed_eval.runner.stage3 import run_stage3
from tajweed_eval.eval.simulate import simulate_qdat_like
from tajweed_eval.judge import Judge
import tajweed_eval
from tajweed_eval.cache import rules_version
print("rules_version:", rules_version())

# ── device: cuda only if a kernel actually runs on it (a P100 under a recent torch build reports cuda as
#    available but has no kernels for sm_60); otherwise cpu. The same DEVICE is used by every stage.
DEVICE, _why = "cpu", "no CUDA device"
try:
    import torch
    if DEVICE_OVERRIDE:
        DEVICE, _why = DEVICE_OVERRIDE, "DEVICE_OVERRIDE"
    elif torch.cuda.is_available():
        try:
            torch.ones(8, device="cuda").mul_(2).sum().item(); torch.cuda.synchronize()
            DEVICE, _why = "cuda", torch.cuda.get_device_name(0)
        except Exception as e:
            _why = f"CUDA present but unusable ({type(e).__name__}: {str(e)[:120]})"
except ImportError:
    torch, _why = None, "torch not installed"
print(f"device: {DEVICE} ({_why})")
if SOURCE == "qdat" and DEVICE == "cpu":
    print(f"⚠ CPU run: the model takes ~13 s per clip (~35 min for 159; LIMIT = {LIMIT or 'all'}). "
          "Kaggle: Settings → Accelerator → GPU T4 x2.")
try:
    import quran_transcript
    from importlib.metadata import version as _v
    print("quran-transcript", _v("quran-transcript"), "| quran-muaalem", _v("quran-muaalem"))
except ImportError as e:
    if SOURCE == "qdat":
        raise ImportError(f"{e.name} is missing: rerun the setup cell with Internet on, or restart if it asked you to")
    print("not installed:", e.name, "(fine for SOURCE='synthetic')")

# Stage 1-3 tests (golden rules, synthetic acoustics, runner, judge/eval/assess). Phonetic-layer tests run when
# quran-transcript is installed. Off by default (RUN_TESTS in the settings cell): ~19 min with the phonetic layer.
if RUN_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tajweed_eval"],
                       capture_output=True, text=True, cwd=REPO)
    print(r.stdout[-2500:] or r.stderr[-2500:])
else:
    print("tests skipped (RUN_TESTS = False)")

ref, slots, groups = preview(*PREVIEW_AYAH, pause_after=PREVIEW_PAUSE_AFTER)
print(ref.uthmani)
print("chunks:", [(v.first_word, v.last_word, v.ibtida_prefix or "-", "stop" if v.stop else "wasl") for v in ref.pause_variants])
display(slots.drop(columns="slot_id"))
print("overlapping groups (scored jointly in Stage 2):")
display(groups)

# The exact chunk Stage 2 aligns (qdat: 5:109 words 7-14, unlike the preview above, which stops after لَنَآ):
# each slot's character->phoneme mapping, and whether its hypotheses come from the mapped span ('ok'), only from
# the letter-anchored fallback ('fallback'), or not at all ('NO_HYPOTHESIS'). Paste this table back if any slot
# is not 'ok'.
from tajweed_eval.runner import span_report
if SOURCE == "qdat":
    from tajweed_eval.text import build_reference
    probe = span_report(build_reference(5, 109, pause_after=(6,), phonetize=True), 7, 14)
else:
    from tajweed_eval.runner.demo import build_85_1
    probe = span_report(build_85_1(), 0, 2)
display(probe[["word_text", "rule", "letters", "char_maps", "phonemes", "word_phonemes", "status"]])

# What the mapping guard did on every golden chunk and the qdat chunk: method (none / lengths / offsets), anchor
# mismatches before -> after, and any residual anchors with their phoneme context. Paste back rows with
# consistent == False.
from tajweed_eval.runner.stage1 import mapping_audit
if SOURCE == "qdat":
    audit = mapping_audit({**__import__("tajweed_eval.eval.golden.expectations", fromlist=["CASES"]).CASES,
                           "qdat 5:109 w7-14": ((5, 109), (7, 14), None)})
    display(audit[audit.method.ne("none") | ~audit.consistent.astype(bool)])
    print(f"{len(audit)} chunks | repaired {int(audit.method.ne('none').sum())} | inconsistent {int((~audit.consistent.astype(bool)).sum())}")

demo_meta, demo_posts = demo_clips()
d_long, d_clips = run_clips([(c, c) for c in demo_meta.id], lambda c, i: demo_posts[c], candidate_layers(DEMO_85_1),
                            DEMO_85_1, progress=False)
d_wide = wide_table(d_long, demo_meta, d_clips, DEMO_85_1)
demo = {"long": d_long, "clips": d_clips, "meta": demo_meta, "wide": d_wide, "tables": diagnostic_tables(d_long, d_clips, d_wide, DEMO_85_1)}
display(demo["tables"]["overview"])
display(d_clips[["id", "first_word", "last_word", "pause_after", "n_chunks", "median_f0", "tempo_tier", "tempo_unit_s", "clip_flags", "error"]])

import inspect, time
RUNNER = None
if SOURCE == "qdat":
    from tajweed_eval.acoustic import ModelRunner
    RUNNER = ModelRunner(CACHE_DIR, device=DEVICE)      # loaded once, reused by assess() in section 6
    print("model on", RUNNER.device)
    if "runner" in inspect.signature(run_qdat).parameters:
        kw = {"runner": RUNNER}
    else:                                                # a package older than 0.6.1 builds its own runner
        kw = {}; print("⚠ this tajweed_eval predates run_qdat(runner=...): it picks its own device")
    t0 = time.time()
    res = run_qdat(OUT_DIR, limit=LIMIT, cache_dir=CACHE_DIR, **kw)
    print(f"Stage 2 on qdat_bench: {time.time() - t0:.0f} s on {DEVICE}")
else:
    res = demo
    print("SOURCE is 'synthetic': the tables below are the plumbing check, not qdat_bench.")
    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    pathlib.Path(OUT_DIR, "stage2_diagnostics.txt").write_text(diagnostics_text(demo["tables"]), encoding="utf-8")
long, clips, wide, tables = res["long"], res["clips"], res["wide"], res["tables"]
meta = res["meta"]
print(len(clips), "clips |", len(long), "slot rows |", int((clips.error != "").sum()), "errors")

for name, df in tables.items():
    print(f"\n▶ {name}")
    display(df)

# ⬇ copy everything this cell prints and send it back (also saved as stage2_out/stage2_diagnostics.txt)
print(diagnostics_text(tables))

# drill-down: one clip's slots (by default the first clip with an error or a flag)
flags = clips.reindex(columns=["clip_flags"]).clip_flags.fillna("")
bad = clips[(clips.error != "") | (flags != "")]
CLIP = bad.id.iloc[0] if len(bad) else clips.id.iloc[0]
print("clip:", CLIP); print(clips.set_index("id").loc[CLIP].dropna().to_string())
cols = [c for c in ["chunk", "word", "rule", "usable", "quality_flags", "tempo_tier", "dur_bounded_s", "ratio_bounded",
                    "joint_best", "qal_frac", "ghunna_frac", "align_conf"] if c in long]
display(long.loc[long.id == CLIP, cols])

if SOURCE == "qdat":
    assert "res" in dir() and res is not demo, "run the qdat Stage 2 cell (3b) first: Stage 3 needs its rows"
    s3_long, s3_clips, s3_meta = long, clips, meta
else:
    s3_long, s3_clips, s3_meta = simulate_qdat_like()
    s3_meta = s3_meta.assign(original_id=[f"s{i}_1" for i in range(len(s3_meta))])   # qdat-shaped reader ids
    print("SOURCE is 'synthetic': Stage 3 runs on simulated qdat-shaped rows.")

from tajweed_eval import gates
if RUN_M0_GATE:
    m0 = gates.m0_before_stage3(s3_long, s3_clips, s3_meta, OUT3, SPLIT_PATH, restart_needed=RESTART_NEEDED,
                                reproduce=(SOURCE == "qdat"), k=K_FOLDS, seeds=SEEDS,
                                require_pins=(SOURCE == "qdat"), recitation_profile=RECITATION_PROFILE)
    display(m0["table"])
    print("clips per reader:", m0["per_reader"].clips.value_counts().sort_index().to_dict())

split = SPLIT_PATH if os.path.exists(SPLIT_PATH) else None
if split is None:
    print("⚠ no split file: Stage 3 uses every reader, held-out ones included")
res3 = run_stage3(s3_long, s3_clips, s3_meta, OUT3, k=K_FOLDS, seeds=SEEDS, tradeoff_alphas=TRADEOFF_ALPHAS,
                 recitation_profile=RECITATION_PROFILE, split=split)
display(res3["summary"].T)
print("madd features chosen in-fold (final fit):", res3["judge"].info.get("feature_choice"))

display(res3["table"])          # rates averaged over seeds; [Wilson 95%] on the real n; AUC [speaker bootstrap]
display(res3["regression"])     # vs the earlier notebook's qdat numbers
display(res3["thresholds"])     # which pool set each reject threshold, and the FR bound it actually gives
display(res3["consistency"])    # Stage 2 -> 3 guard: same truth, per-fold AUC spread, labels split by detected rule
display(res3["tradeoff"])       # per-slot alpha vs clip false alarm vs errors caught: a product decision
display(res3["modes"])          # strict / standard / gentle: FR identical by design; uncertain vs false passes

# ⬇ copy everything this cell prints and send it back (also saved as stage3_out/stage3_summary.txt)
print(res3["text"])

if RUN_M0_GATE:
    m0_after = gates.m0_after_stage3(res3, m0, OUT3)
    # ⬇ send this table back (also in stage3_out/m0_gate.json)
    print(m0_after["table"].to_string(index=False))
    print("\nM0 GATE:", m0_after["verdict"], "| split", m0["split"]["sha256"][:16], "| baseline:", m0_after["baseline_path"])

if SOURCE == "qdat":
    from tajweed_eval.runner.stage2 import load_qdat
    ds, _ = load_qdat(); r0 = ds[0]
    age0 = meta.set_index("id").age.get(r0["id"]) if "age" in meta else None
    a = tajweed_eval.assess(r0["audio"], (5, 109, 7, 14), judge=f"{OUT3}/judge.json", age=age0, cache_dir=CACHE_DIR,
                           runner=RUNNER)
    j = Judge.load(f"{OUT3}/judge.json")
else:
    j = demo_judge()
    a = tajweed_eval.assess(read(6).wave, DEMO_85_1, judge=j, posteriors=read(6), age=40)
    child = tajweed_eval.assess(read(6).wave, DEMO_85_1, judge=j, posteriors=read(6), age=8)
    print("same reading by an 8-year-old:", child.summary())
cols = [c for c in ["word_text", "rule", "verdict", "score", "t_reject", "t_accept", "level_reject", "band", "reason", "root_cause"] if c in a.verdicts]
display(a.verdicts[cols]); print(a.summary(), a.notes); print("\n".join(a.feedback()))
import json
from tajweed_eval.service.core import Service
svc = Service(); svc.set_judge(j)
wave_in = a_wave if "a_wave" in dir() else (read(6).wave if SOURCE != "qdat" else None)
if SOURCE != "qdat":
    import numpy as _np
    resp = svc.handle(_np.r_[_np.zeros(4000, _np.float32), read(6).wave, _np.zeros(8000, _np.float32)], DEMO_85_1,
                      age=40, posteriors=read(6))
    print(json.dumps({k: v for k, v in resp.items() if k != "items"}, ensure_ascii=False, indent=1))
    print(json.dumps([i for i in resp["items"] if i["color"]], ensure_ascii=False, indent=1))
else:
    print(json.dumps({k: v for k, v in a.to_api().items() if k != "items"}, ensure_ascii=False, indent=1))

# ACI after launch: a reviewer says a rejected slot was read correctly -> that stratum's alpha_t drops
rej = a.verdicts[a.verdicts.get("verdict_raw", a.verdicts.verdict) == "reject"]
row = rej.iloc[0].to_dict() if len(rej) else None
if row is None:
    print("no rejected slot in this recording to review")
else:
    before = j.cal.thresholds(j.stratum(row))
    for _ in range(3):                      # the same kind of false reject, confirmed three times
        alpha_t, beta_t = j.update_threshold(row, "correct")
    after = j.cal.thresholds(j.stratum(row))
    print(f"{row['rule']}: alpha_t {j.config.alpha} -> {alpha_t:.4f} | t_reject {before.t_reject:.4f} -> {after.t_reject:.4f}")

import datetime
with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for d in map(pathlib.Path, (OUT_DIR, OUT3)):
        if not d.is_dir():
            print("⚠ missing, not packaged:", d); continue
        for f in sorted(d.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(d.parent))
    z.writestr("run_info.txt", f"runtime={RUNTIME} device={DEVICE} source={SOURCE} limit={LIMIT} "
                               f"profile={RECITATION_PROFILE} tajweed_eval={tajweed_eval.__version__} "
                               f"rules_version={rules_version()} "
                               f"utc={datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M}\n")
    names = z.namelist()
print(f"{RESULTS_ZIP}: {len(names)} files, {pathlib.Path(RESULTS_ZIP).stat().st_size / 1e6:.2f} MB")
print("\n".join(sorted(names)))
if IN_COLAB:
    try:
        from google.colab import files; files.download(RESULTS_ZIP)
    except Exception:
        pass

from pathlib import Path
import pandas as pd

stage2_dir = Path(OUT_DIR if "OUT_DIR" in globals() else "stage2_out")
stage3_dir = Path(OUT3 if "OUT3" in globals() else "stage3_out")
not_measured = "Not measured (missing stage2_out/stage3_out artifacts)"
metrics = []

long_path, meta_path = stage2_dir / "stage2_long.csv", stage2_dir / "stage2_meta.csv"
if long_path.is_file() and meta_path.is_file():
    integrity = pd.read_csv(long_path)
    meta_metrics = pd.read_csv(meta_path)
    required_long = {"id", "word_integrity", "word"}
    if required_long.issubset(integrity.columns) and {"id", "age"}.issubset(meta_metrics.columns):
        adults = meta_metrics[["id", "age"]].copy()
        adults["age"] = pd.to_numeric(adults["age"], errors="coerce")
        adult_ids = set(adults.loc[adults.age >= 12, "id"].astype(str))
        words = integrity[integrity.id.astype(str).isin(adult_ids)
                          & integrity.word_integrity.isin(["ok", "lahn_jali"])].copy()
        dedup_cols = [c for c in ("id", "chunk", "word") if c in words.columns]
        if dedup_cols:
            words = words.drop_duplicates(dedup_cols)
        n_words = len(words)
        n_flagged = int((words.word_integrity == "lahn_jali").sum())
        if n_words:
            rate = n_flagged / n_words
            metrics.append({"metric": "adult lahn-jali flagged-word rate (proxy)", "value": rate,
                            "counts": f"{n_flagged}/{n_words}",
                            "note": "proxy only; no human adjudication labels in Stage 2"})
        else:
            metrics.append({"metric": "adult lahn-jali false-positive rate", "value": not_measured,
                            "note": "no adult word_integrity rows available"})
    else:
        metrics.append({"metric": "adult lahn-jali false-positive rate", "value": not_measured,
                        "note": "required stage2_long word_integrity and stage2_meta id/age columns are missing"})
else:
    metrics.append({"metric": "adult lahn-jali false-positive rate", "value": not_measured,
                    "note": f"expected {long_path} and {meta_path}"})

modes_path = stage3_dir / "stage3_modes.csv"
if modes_path.is_file():
    mode_metrics = pd.read_csv(modes_path)
    for mode in ("standard", "gentle"):
        selected = mode_metrics[mode_metrics.get("mode", pd.Series(dtype=str)).astype(str) == mode]
        if len(selected) and "uncertain" in selected.columns and pd.notna(selected.iloc[0].uncertain):
            metrics.append({"metric": f"{mode} uncertain rate", "value": float(selected.iloc[0].uncertain),
                            "note": f"from {modes_path}"})
        else:
            metrics.append({"metric": f"{mode} uncertain rate", "value": not_measured,
                            "note": f"{mode} row/uncertain column missing from {modes_path}"})
else:
    for mode in ("standard", "gentle"):
        metrics.append({"metric": f"{mode} uncertain rate", "value": not_measured,
                        "note": f"expected {modes_path}"})

report_path = stage3_dir / "stage3_report.csv"
if report_path.is_file():
    report = pd.read_csv(report_path)
    if {"label", "band", "AUC"}.issubset(report.columns):
        madd = report[(report.label.astype(str) == "separate_madd") & (report.band.astype(str) == "all")]
        if len(madd) and pd.notna(madd.iloc[0].AUC):
            metrics.append({"metric": "separate_madd AUC", "value": float(madd.iloc[0].AUC),
                            "note": f"all bands from {report_path}"})
        else:
            metrics.append({"metric": "separate_madd AUC", "value": not_measured,
                            "note": "separate_madd/all AUC row is absent or not finite"})
    else:
        metrics.append({"metric": "separate_madd AUC", "value": not_measured,
                        "note": f"required label/band/AUC columns missing from {report_path}"})
else:
    metrics.append({"metric": "separate_madd AUC", "value": not_measured,
                    "note": f"expected {report_path}"})

v1_metrics = pd.DataFrame(metrics)
display(v1_metrics)
if any(row["value"] == not_measured for row in metrics):
    print(not_measured)
    print("Generate Stage 2/3 outputs with: python scripts/run_stage2_colab.py --out stage2_out --limit 0")
    print("then: python scripts/run_stage3_colab.py --stage2 stage2_out --out stage3_out")
print("Stage 2:", stage2_dir.resolve(), "| Stage 3:", stage3_dir.resolve())

USER_AUDIO_PATHS = [r"C:\Users\Khaled\OneDrive\Documents\Sound Recordings\test 1 qurati ai.m4a"]
USER_SURA = 2
USER_AYA = 32
USER_RIWAYAH = "hafs"
USER_AGE = None
USER_EXPECTED_NOTES = ""
USER_MODE = "standard"

import json
import traceback
from pathlib import Path
import pandas as pd

recording_results = []
if not USER_AUDIO_PATHS:
    print("No recordings configured. Set USER_AUDIO_PATHS and run this cell again.")
else:
    riwayah = str(USER_RIWAYAH).strip().lower()
    for audio_name in USER_AUDIO_PATHS:
        audio_path = Path(audio_name).expanduser()
        record = {
            "audio_path": str(audio_path),
            "sura": USER_SURA,
            "aya": USER_AYA,
            "riwayah": riwayah,
            "expected_notes": USER_EXPECTED_NOTES,
        }
        try:
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
            if audio_path.suffix.lower() not in {".wav", ".mp3", ".m4a"}:
                raise ValueError(f"Unsupported extension {audio_path.suffix!r}; use WAV, MP3, or M4A")
            if riwayah != "hafs":
                record.update(
                    status="unsupported_riwayah",
                    error=f"{riwayah!r} phonetic normalization and rule tagging are not implemented; no Hafs fallback was used",
                )
                recording_results.append(record)
                continue

            import tajweed_eval
            from tajweed_eval.rules.profiles import HAFS_SHATIBIYYA
            from tajweed_eval.assessment import assess

            output_dir = Path(OUT3 if "OUT3" in globals() else "stage3_out")
            judge_file = output_dir / "judge.json"
            judge_arg = judge_file if judge_file.is_file() else None
            assessment = assess(
                str(audio_path),
                (int(USER_SURA), int(USER_AYA)),
                profile=HAFS_SHATIBIYYA,
                judge=judge_arg,
                age=USER_AGE,
                runner=globals().get("RUNNER"),
                cache_dir=globals().get("CACHE_DIR", "stage2_cache"),
                mode=USER_MODE,
            )
            details = assessment.verdicts
            records = details.to_dict(orient="records")
            for item in records:
                flags = item.get("quality_flags")
                if isinstance(flags, (set, tuple)):
                    item["quality_flags"] = sorted(flags)
            record.update(
                status="ok",
                profile=assessment.profile,
                calibrated_judge=bool(judge_arg),
                verdict_summary=assessment.summary(),
                triggered=[x for x in records if x.get("verdict") == "reject"],
                uncertain=[x for x in records if x.get("verdict") in {"uncertain", "not_judged"}],
                madd_details=[x for x in records if "madd" in str(x.get("rule", ""))],
                rule_details=records,
                notes=assessment.notes,
                timings_ms=assessment.timings_ms,
            )
        except Exception as exc:
            record.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
        recording_results.append(record)

result_dir = Path(OUT3 if "OUT3" in globals() else "stage3_out")
result_dir.mkdir(parents=True, exist_ok=True)
result_file = result_dir / "user_recitation_assessment.json"
result_file.write_text(
    json.dumps(recording_results, ensure_ascii=False, indent=2, default=str),
    encoding="utf-8",
)
display(
    pd.DataFrame(
        [
            {
                "audio_path": r.get("audio_path"),
                "status": r.get("status"),
                "verdict_summary": r.get("verdict_summary"),
                "error": r.get("error"),
            }
            for r in recording_results
        ]
    )
)
print(json.dumps(recording_results, ensure_ascii=False, indent=2, default=str))
print("Saved reviewable result:", result_file.resolve())

