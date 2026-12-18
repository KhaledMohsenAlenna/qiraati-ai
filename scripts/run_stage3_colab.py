"""Stage 3 on qdat_bench: speaker-grouped 5-fold CV x 10 seeds (tier-2 scale, scorers, conformal pools and child
shift radius all fitted inside the training folds), Wilson table, regression vs the notebook, exported judge.json.

    python scripts/run_stage3_colab.py                       # uses stage2_out/ if it exists, else runs Stage 2 (GPU)
    python scripts/run_stage3_colab.py --stage2 stage2_out --seeds 10
    python scripts/run_stage3_colab.py --synthetic           # simulated Stage 2 rows: plumbing check, no GPU

Results go to a fresh run folder, runs/<profile>/<UTC time>-<commit>/ by default (--out to choose another; set
QIRAATI_RUNS_ROOT to put runs on Google Drive), with a MANIFEST.json (commit, environment, inputs, outputs,
status). The frozen Hafs outputs in notebooks/stage3_out/ are never written: an --out inside them is refused.
Promoting a run to the baseline is a reviewed, manual step (copy the files, then
`python scripts/freeze_hafs.py --force`).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.calibration import HAFS_JUDGE, canonical_profile, check_judge_target  # noqa: E402
from qiraati.runs import MANIFEST_NAME, default_run_dir, guard_out_dir, run_folder  # noqa: E402
from tajweed_eval.runner.stage3 import load_stage2, run_stage3  # noqa: E402

STAGE2_FILES = ("stage2_long.csv", "stage2_clips.csv", "stage2_meta.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2", default="stage2_out")
    ap.add_argument("--out", default=None, help="run folder (default: runs/<profile>/<UTC time>-<commit>)")
    ap.add_argument("--k", type=int, default=5); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--cache", default="stage2_cache")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--alpha", type=float, default=None, help="per-slot FR target (default 0.01)")
    ap.add_argument("--profile", default="hafs_shatibiyyah", choices=["hafs_shatibiyyah", "hafs_tayyibah"],
                    help="recitation profile: is 2-harakah qasr of the munfasil an error (shatibiyyah) or allowed")
    ap.add_argument("--tradeoff", default="0.005,0.0075,0.01,0.02",
                    help="per-slot alphas for the clip-false-alarm trade-off table ('' to skip)")
    ap.add_argument("--alpha-cap", type=float, default=None, help="largest FR bound a rule's max may give (0.02)")
    a = ap.parse_args()
    profile = canonical_profile(a.profile)
    check_judge_target(profile, HAFS_JUDGE)                 # this script writes judge.json: Hafs profiles only
    out = guard_out_dir(a.out or default_run_dir(profile))  # refused before any Stage 2 / GPU work starts
    params = {k: v for k, v in vars(a).items() if k != "out"}
    inputs = [] if a.synthetic else [Path(a.stage2) / f for f in STAGE2_FILES]
    with run_folder(out, job="stage3", profile=profile, judge_name=HAFS_JUDGE, params=params, inputs=inputs):
        if a.synthetic:
            from tajweed_eval.eval.simulate import simulate_qdat_like
            long, clips, meta = simulate_qdat_like()
        elif (Path(a.stage2) / "stage2_meta.csv").exists():
            long, clips, meta = load_stage2(a.stage2)
        else:
            from tajweed_eval.runner.stage2 import run_qdat
            r = run_qdat(a.stage2, a.limit, a.cache)
            long, clips, meta = r["long"], r["clips"], r["meta"]
        import dataclasses
        from tajweed_eval.runner.stage3 import QDAT_CONFIG
        cfg = dataclasses.replace(QDAT_CONFIG, **{k: v for k, v in (("alpha", a.alpha), ("alpha_cap", a.alpha_cap))
                                                 if v is not None})
        trade = tuple(float(x) for x in a.tradeoff.split(",") if x.strip())
        res = run_stage3(long, clips, meta, str(out), config=cfg, k=a.k, seeds=a.seeds, tradeoff_alphas=trade,
                         recitation_profile=a.profile)
        print(res["text"])
    print(f"\njudge exported to {out / HAFS_JUDGE}\nrun manifest: {out / MANIFEST_NAME}")
