"""Command line surface for Qiraati (قراءاتي).

    qiraati --version
    qiraati riwayahs
    qiraati calibrate-warsh --stage2 stage2_out --out stage3_warsh_out

The calibration command writes ``judge_warsh_v1.json`` and never overwrites the Hafs
``judge.json``.  The Hafs calibration path remains ``scripts/run_stage3_colab.py``.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from . import PRODUCT, PRODUCT_AR, __version__
from .calibration import (HAFS_JUDGE, WARSH_JUDGE, WARSH_PROFILE, calibrate_warsh, calibrate_warsh_from_stage2,
                          judge_artifact)
from tajweed_eval.rules import PROFILES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qiraati", description=f"{PRODUCT} ({PRODUCT_AR}) recitation assessment")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("version", help="print the product version")
    sub.add_parser("riwayahs", help="list the supported riwayah profiles and judge artifacts")

    cal = sub.add_parser("calibrate-warsh", help=f"fit {WARSH_PROFILE} and export {WARSH_JUDGE}")
    cal.add_argument("--stage2", default="stage2_out", help="directory with stage2_long/clips/meta CSVs")
    cal.add_argument("--out", default="stage3_warsh_out", help="output directory for the Warsh judge")
    cal.add_argument("--synthetic", action="store_true", help="use simulated Stage 2 rows (plumbing check)")
    cal.add_argument("--k", type=int, default=5, help="cross-validation folds")
    cal.add_argument("--seeds", type=int, default=10, help="cross-validation seeds")
    cal.add_argument("--alpha", type=float, default=None, help="per-slot false-reject target")
    cal.add_argument("--alpha-cap", type=float, default=None, help="largest per-rule false-reject bound")
    cal.add_argument("--tradeoff", default="", help="comma-separated alphas for the clip false-alarm table")
    cal.add_argument("--quiet", action="store_true", help="do not print the Stage 3 summary")
    return parser


def _riwayahs() -> int:
    print(f"{PRODUCT} ({PRODUCT_AR}) {__version__}")
    for name, profile in PROFILES.items():
        artifact = judge_artifact(profile)
        print(f"  {name:<18} riwayah={profile.riwayah:<5} judge={artifact}")
    return 0


def _calibrate_warsh(args) -> int:
    if args.synthetic:
        from tajweed_eval.eval.simulate import simulate_qdat_like
        long, clips, meta = simulate_qdat_like()
    else:
        stage2 = Path(args.stage2)
        if not (stage2 / "stage2_meta.csv").exists():
            print(f"error: no Stage 2 CSVs in {stage2}", file=sys.stderr)
            return 2
        long = clips = meta = None                       # loaded by calibrate_warsh_from_stage2

    from tajweed_eval.runner.stage3 import QDAT_CONFIG
    changes = {key: value for key, value in (("alpha", args.alpha), ("alpha_cap", args.alpha_cap))
               if value is not None}
    config = dataclasses.replace(QDAT_CONFIG, **changes) if changes else QDAT_CONFIG
    tradeoff = tuple(float(x) for x in args.tradeoff.split(",") if x.strip())
    kwargs = {"k": args.k, "seeds": args.seeds, "config": config, "tradeoff_alphas": tradeoff,
              "progress": not args.quiet}
    result = (calibrate_warsh(long, clips, meta, out_dir=args.out, **kwargs) if args.synthetic
              else calibrate_warsh_from_stage2(args.stage2, out_dir=args.out, **kwargs))
    if not args.quiet and result.get("text"):
        print(result["text"])
    print(f"Warsh judge exported to {result.get('judge_path') or Path(args.out) / WARSH_JUDGE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns a process exit code."""
    args = _parser().parse_args(argv)
    if args.command == "version":
        print(f"{PRODUCT} ({PRODUCT_AR}) {__version__}")
        return 0
    if args.command == "riwayahs":
        return _riwayahs()
    if args.command == "calibrate-warsh":
        return _calibrate_warsh(args)
    _parser().print_help()
    return 0


if __name__ == "__main__":                                # pragma: no cover - module entry point
    raise SystemExit(main())
