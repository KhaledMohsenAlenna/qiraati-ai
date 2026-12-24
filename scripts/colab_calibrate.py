"""Recalibrate one reading on a GPU (Colab) and write its UNSIGNED calibration-gate artifact.

    # Hafs: Stage 2 on qdat_bench (5:109) + Stage 3 into a fresh run folder, compared with the frozen baseline
    python scripts/colab_calibrate.py hafs [--stage2 stage2_out] [--seeds 10]

    # Warsh / Shu'bah: your own labelled recordings (see qiraati/recal.py for the CSV columns)
    python scripts/colab_calibrate.py warsh --manifest data/warsh_manifest.csv --labels data/warsh_labels.csv
    python scripts/colab_calibrate.py shuba --manifest data/shuba_manifest.csv --labels data/shuba_labels.csv

    # check the plumbing without a GPU or data (simulated Stage 2 rows; never used for an artifact)
    python scripts/colab_calibrate.py hafs --synthetic --seeds 2

Every run writes into runs/<profile>/<UTC time>-<commit>/ with a MANIFEST.json, never into the frozen Hafs outputs.
The artifact lands in QIRAATI_CAL_DIR (default runs/) as cal_<riwayah>.json, unsigned: the strict gate opens only after
a named reviewer runs `qiraati cal sign` on it, and only if every threshold passes. Deploy the new judge file with it
(QIRAATI_HAFS_JUDGE for Hafs), or the gate reports that the loaded judge differs from the calibrated one.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FROZEN = REPO / "notebooks" / "stage3_out"


def compare_with_baseline(run: Path, out: Path) -> dict:
    """Per rule (adult band): AUC / false-red / recall of the new run beside the frozen baseline. A regression is an
    AUC drop beyond the baseline's lower 95% bound or a false-red upper bound above 0.02."""
    def table(p):
        return {(r["label"], r["band"]): r for r in csv.DictReader(open(p, encoding="utf-8"))}
    new, old = table(run / "stage3_report.csv"), table(FROZEN / "stage3_report.csv")
    rows, regressions = [], []
    for key in sorted(set(new) & set(old)):
        if key[1] != "adult":
            continue
        n, o = new[key], old[key]
        f = lambda r, c: float(r[c]) if r.get(c) not in (None, "", "nan") else float("nan")
        row = {"label": key[0], "auc_new": f(n, "AUC"), "auc_base": f(o, "AUC"), "auc_base_lo": f(o, "AUC_lo"),
               "fr_hi_new": f(n, "FR_hi"), "fr_hi_base": f(o, "FR_hi"), "caught_new": f(n, "caught"),
               "caught_base": f(o, "caught")}
        row["regressed"] = bool(row["auc_new"] < row["auc_base_lo"] or row["fr_hi_new"] > 0.02)
        rows.append(row)
        if row["regressed"]:
            regressions.append(key[0])
    with open(out / "compare_with_frozen.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["label"])
        w.writeheader()
        w.writerows(rows)
    res = {"compared": len(rows), "regressions": regressions, "table": str(out / "compare_with_frozen.csv")}
    (out / "compare_with_frozen.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def build_artifact(reading: str, judge: Path, run: Path, source: str, scope: str) -> None:
    cmd = [sys.executable, "-m", "qiraati", "cal", "build", "--reading", reading, "--judge", str(judge),
           "--report", str(run / "stage3_report.csv"), "--summary", str(run / "stage3_summary.txt"),
           "--source", source, "--scope", scope]
    subprocess.run(cmd, check=True, cwd=REPO)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reading", choices=["hafs", "warsh", "shuba"])
    ap.add_argument("--stage2", default="stage2_out", help="Hafs: existing Stage 2 CSVs (else Stage 2 runs on GPU)")
    ap.add_argument("--manifest"); ap.add_argument("--labels")
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="Hafs plumbing check only; no artifact is written")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from qiraati.runs import default_run_dir, guard_out_dir

    if a.reading == "hafs":
        out = guard_out_dir(a.out or default_run_dir("hafs_shatibiyya"))
        cmd = [sys.executable, str(REPO / "scripts" / "run_stage3_colab.py"), "--stage2", a.stage2, "--out", str(out),
               "--seeds", str(a.seeds), "--k", str(a.k)] + (["--synthetic"] if a.synthetic else []) + \
              (["--limit", str(a.limit)] if a.limit else [])
        subprocess.run(cmd, check=True, cwd=REPO)
        cmp = compare_with_baseline(out, out)
        print(f"compared {cmp['compared']} rules with the frozen baseline; regressions: {cmp['regressions'] or 'none'}")
        if a.synthetic:
            print("synthetic run: no calibration artifact written")
            return 0
        build_artifact("hafs_shatibiyya", out / "judge.json", out,
                       "qdat_bench (Al-Ma'idah 5:109, 159 readers), reviewer labels; recalibration run " + out.name,
                       "Hafs (Shatibiyya), adults; fitted families only; one ayah: other ayat not measured")
        print(f"next: review {out / 'stage3_summary.txt'}, deploy {out / 'judge.json'} as QIRAATI_HAFS_JUDGE, then\n"
              f"  qiraati cal sign --reading hafs_shatibiyya --by '<reviewer>' --role '<qualification>' "
              f"--statement '<what you checked>'")
        return 0

    import pandas as pd
    from qiraati import recal
    from qiraati.engine import Engine
    if not (a.manifest and a.labels):
        print("error: warsh / shuba need --manifest and --labels (labelled recordings by 5+ readers; 30+ readers and "
              "300+ judged slots to pass the strict gate)", file=sys.stderr)
        return 2
    reading = {"warsh": "warsh_azraq", "shuba": "shuba_shatibiyya"}[a.reading]
    manifest, labels = pd.read_csv(a.manifest), pd.read_csv(a.labels)
    problems = recal.validate(manifest, labels)
    if a.reading == "warsh":
        from qiraati.readings.warsh_azraq import calibration_plan as CP
        problems += CP.validate_collection(manifest, labels)
    if problems:
        print("refused:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    out = guard_out_dir(a.out or default_run_dir(reading))
    s2 = recal.stage2(reading, manifest, out / "stage2", Engine(cache_dir=out / "cache"), limit=a.limit)
    print(json.dumps(s2["summary"]))
    if a.reading == "warsh":
        from qiraati.warsh_stage2 import join_labels
        rows = join_labels(s2["long"], s2["clips"], manifest, labels)
    else:
        rows = recal.join(s2["long"], s2["clips"], manifest, labels)
    res = recal.stage3(reading, s2["long"], s2["clips"], s2["meta"], rows, out / "stage3", k=a.k, seeds=a.seeds)
    print(res.get("text", ""))
    judge = Path(res.get("judge_path") or next((out / "stage3").glob("judge*.json")))
    build_artifact(reading, judge, out / "stage3", f"labelled recordings {Path(a.manifest).name}, run {out.name}",
                   f"{reading}: {manifest['speaker_id'].nunique()} readers, {len(rows)} labelled slots")
    print(f"next: review {out / 'stage3'}, then qiraati cal sign --reading {reading} --by '<reviewer>' ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
