"""Freeze the Hafs v1 baseline: hashes of the Stage 3 outputs and the golden API response, the Stage 3 headline
metrics, and snapshots of the Hafs profiles and of the golden ayat's slots. Writes tajweed_eval/eval/baselines/hafs_v1/.

    python scripts/freeze_hafs.py            # write the baseline (refuses to overwrite an existing one)
    python scripts/freeze_hafs.py --check    # compare the working tree with the baseline, exit 1 on any drift
    python scripts/freeze_hafs.py --force    # re-freeze deliberately (a reviewed Hafs change); commit the diff

The freeze test (tajweed_eval/eval/test_hafs_freeze.py) performs the same comparison inside pytest.
"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tajweed_eval.eval import freeze as fz  # noqa: E402


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=fz.REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_manifest() -> dict:
    import tajweed_eval
    summary = (fz.REPO / "notebooks/stage3_out/stage3_summary.txt").read_text(encoding="utf-8")
    profile = next((ln.split()[-1] for ln in summary.splitlines() if ln.startswith("recitation_profile")), None)
    return {
        "baseline": "hafs_v1",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_paths": [ln[3:] for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip()][:50],
        "tajweed_eval_version": tajweed_eval.__version__,
        "python": platform.python_version(),
        "hash": "sha256 of the file bytes with CRLF folded to LF (tajweed_eval.eval.freeze.sha256_lf)",
        "recitation_profile": profile,
        "files": fz.file_hashes(),
        "headline_metrics": fz.headline_metrics(),
        "snapshots": {"profiles": fz.PROFILE_SNAPSHOT.name, "slots": fz.SLOT_SNAPSHOT.name},
    }


def check() -> list[str]:
    if not fz.MANIFEST.exists():
        return [f"no baseline at {fz.MANIFEST}: run without --check first"]
    m = fz.read_json(fz.MANIFEST)
    drift = [f"file changed: {k}" for k, v in fz.file_hashes().items() if m["files"].get(k) != v]
    drift += [f"headline metrics changed ({band})" for band, v in fz.headline_metrics().items()
              if m["headline_metrics"].get(band) != v]
    if fz.read_json(fz.PROFILE_SNAPSHOT) != fz.profile_snapshot():
        drift.append("Hafs profile values changed")
    if fz.read_json(fz.SLOT_SNAPSHOT) != fz.slot_snapshot():
        drift.append("golden-ayat slots changed")
    return drift


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.check:
        problems = check()
        print("\n".join(problems) if problems else f"Hafs baseline intact ({fz.MANIFEST.relative_to(fz.REPO)})")
        sys.exit(1 if problems else 0)
    if fz.MANIFEST.exists() and not a.force:
        sys.exit(f"{fz.MANIFEST} already exists; the freeze is written once. Use --check, or --force for a reviewed "
                 "re-freeze.")
    manifest = build_manifest()
    if manifest["git_dirty_paths"]:
        print("warning: working tree has uncommitted changes; git_commit alone does not reproduce this freeze",
              file=sys.stderr)
    fz.write_json(fz.PROFILE_SNAPSHOT, fz.profile_snapshot())
    fz.write_json(fz.SLOT_SNAPSHOT, fz.slot_snapshot())
    fz.write_json(fz.MANIFEST, manifest)
    for k, v in manifest["files"].items():
        print(f"  {v[:16]}  {k}")
    print(f"wrote {fz.BASELINE_DIR.relative_to(fz.REPO)}")
