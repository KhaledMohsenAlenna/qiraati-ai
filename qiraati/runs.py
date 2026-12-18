"""Run folders and run manifests for heavy jobs (Stage 2/3, calibration, alignment benchmarks), local or on Colab.

Every job writes into its own folder, by default `runs/<profile>/<UTC time>-<commit>/`, never into the frozen
Hafs outputs, and leaves a MANIFEST.json beside its results: commit, environment, inputs and outputs with
their hashes, and whether the run finished. A result without a finished manifest is not a result.

On Colab the repo usually arrives by `git clone`, so the commit is read from git; when it arrives some other way
(a zip upload), set QIRAATI_GIT_SHA so the manifest still names the code it ran."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from tajweed_eval.eval.freeze import FROZEN_FILES, REPO, sha256_lf

MANIFEST_NAME = "MANIFEST.json"
RUNS_ROOT = Path(os.environ.get("QIRAATI_RUNS_ROOT", REPO / "runs"))


class FrozenOutputError(RuntimeError):
    """A job tried to write into a directory that holds frozen baseline outputs."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run(cmd: list[str], timeout: float = 60) -> str:
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state() -> dict:
    sha = _run(["git", "rev-parse", "HEAD"]) or os.environ.get("QIRAATI_GIT_SHA", "unknown")
    dirty = [ln[3:] for ln in _run(["git", "status", "--porcelain", "--untracked-files=no"]).splitlines() if ln]
    return {"commit": sha, "dirty_paths": dirty[:50], "dirty": bool(dirty)}


def frozen_dirs() -> set[Path]:
    return {(REPO / rel).parent.resolve() for rel in FROZEN_FILES if rel.startswith("notebooks/")}


def guard_out_dir(out: str | Path) -> Path:
    """Resolve `out` and refuse it when it is, or lies inside, a frozen output directory."""
    p = Path(out).resolve()
    for d in frozen_dirs():
        if p == d or d in p.parents:
            raise FrozenOutputError(f"{p} is a frozen Hafs output directory; write runs to a run folder instead")
    return p


def default_run_dir(profile: str, root: str | Path | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = git_state()["commit"][:7]
    return Path(root or RUNS_ROOT) / profile / f"{stamp}-{sha}"


def _hash_file(p: Path) -> dict:
    return {"sha256_lf": sha256_lf(p), "bytes": p.stat().st_size}


def _environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "colab": "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules}
    gpu = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], timeout=20)
    env["gpu"] = gpu or None
    freeze = _run([sys.executable, "-m", "pip", "freeze"], timeout=120)
    env["packages"] = [ln for ln in freeze.splitlines() if ln and not ln.startswith("#")]
    return env


def _write(out: Path, manifest: dict) -> None:
    tmp = out / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(out / MANIFEST_NAME)


@contextmanager
def run_folder(out: str | Path, *, job: str, profile: str, judge_name: str | None = None,
               params: dict | None = None, inputs: list[str | Path] = ()):
    """Create (or reuse an empty) run folder, write a `running` manifest, yield the folder, then record the
    outputs and `ok` or `failed` (with the error) whatever happens."""
    p = guard_out_dir(out)
    p.mkdir(parents=True, exist_ok=True)
    if (p / MANIFEST_NAME).exists():
        raise FileExistsError(f"{p} already holds a run ({MANIFEST_NAME}); choose a new --out")
    manifest = {"job": job, "profile": profile, "judge_name": judge_name, "status": "running",
                "started_utc": _now(), "finished_utc": None, "git": git_state(), "argv": sys.argv,
                "params": params or {}, "environment": _environment(),
                "inputs": {str(i): _hash_file(Path(i)) for i in inputs if Path(i).is_file()}, "outputs": {}}
    _write(p, manifest)
    try:
        yield p
        manifest["status"] = "ok"
    except BaseException as e:
        manifest["status"] = "failed"
        manifest["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
        raise
    finally:
        manifest["finished_utc"] = _now()
        manifest["outputs"] = {f.name: _hash_file(f) for f in sorted(p.iterdir())
                               if f.is_file() and not f.name.startswith(MANIFEST_NAME)}
        _write(p, manifest)
