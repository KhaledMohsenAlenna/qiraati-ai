"""Command line surface for Qiraati (قراءاتي).

    qiraati --version
    qiraati riwayahs
    qiraati calibrate-warsh --stage2 stage2_out --out stage3_warsh_out
    qiraati cal build --reading hafs_shatibiyya --report notebooks/stage3_out/stage3_report.csv ...
    qiraati cal sign --reading hafs_shatibiyya --by "Reviewer name" --role "..." --statement "..."
    qiraati cal status
    qiraati eval build --out runs/eval        (manifest of real reciter clips + edited faults)
    qiraati eval run --manifest runs/eval/manifest.json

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

    g = sub.add_parser("cal", help="calibration-gate artifacts (runs/cal_<riwayah>.json)")
    gs = g.add_subparsers(dest="cal_command")
    b = gs.add_parser("build", help="write an UNSIGNED artifact from a Stage 3 report (or with no labelled data)")
    b.add_argument("--reading", required=True)
    b.add_argument("--judge", default=None, help="the judge JSON the artifact describes")
    b.add_argument("--report", default=None, help="stage3_report.csv (out-of-fold, speaker-grouped)")
    b.add_argument("--summary", default=None, help="stage3_summary.txt (clip false alarm)")
    b.add_argument("--source", default="", help="dataset and labels the report was computed on")
    b.add_argument("--scope", default="", help="what the evidence covers (ayat, rules, speakers)")
    b.add_argument("--eval-summary", default=None, help="eval_summary.json to attach as engineering evidence")
    b.add_argument("--out-dir", default=None, help="default: QIRAATI_CAL_DIR or runs/")
    s_ = gs.add_parser("sign", help="record a named reviewer's sign-off (refused while any check fails)")
    s_.add_argument("--reading", required=True)
    s_.add_argument("--by", required=True)
    s_.add_argument("--role", default="")
    s_.add_argument("--statement", required=True)
    s_.add_argument("--out-dir", default=None)
    gs.add_parser("status", help="gate state of every assessable reading")

    e = sub.add_parser("eval", help="manifest builder and evaluator on real reciter audio")
    es = e.add_subparsers(dest="eval_command")
    eb = es.add_parser("build", help="download reference clips and write manifest.json with clean / wrong-ayah / "
                                     "cross-reading / edited-fault cases")
    eb.add_argument("--out", default="runs/eval")
    eb.add_argument("--plan", default=None, help="JSON list of {reading, sura, aya} (default: the built-in plan)")
    er = es.add_parser("run", help="assess every case and write eval_summary.json")
    er.add_argument("--manifest", default="runs/eval/manifest.json")
    er.add_argument("--out", default=None, help="default: beside the manifest")
    er.add_argument("--backend", default=None, help="muaalem (default) or synthetic (plumbing only)")
    er.add_argument("--limit", type=int, default=None)

    d = sub.add_parser("data", help="dataset intake for Warsh / Shu'bah: catalogue, manifest, audio, splits, coverage")
    ds = d.add_subparsers(dest="data_command")
    dc = ds.add_parser("catalog", help="audited datasets: licence, access, verdict, role")
    dc.add_argument("--csv", default=None, help="also write the matrix to this CSV")
    dv = ds.add_parser("validate", help="validate an intake manifest (and labels); exit 1 on any problem")
    dv.add_argument("--manifest", required=True)
    dv.add_argument("--labels", default=None)
    dv.add_argument("--reading", default=None, help="check only this reading's labels (default: all)")
    dv.add_argument("--allow-restricted", action="store_true", help="accept gated / optional_manual datasets")
    di = ds.add_parser("inspect", help="sample rate, channels, duration of every file (16 kHz mono expected)")
    di.add_argument("--manifest", required=True)
    di.add_argument("--root", default=None, help="base folder for relative audio_path")
    di.add_argument("--out", default=None, help="write the per-file report CSV here")
    dp = ds.add_parser("split", help="speaker-disjoint train/dev/test column (seeded, stable)")
    dp.add_argument("--manifest", required=True)
    dp.add_argument("--out", required=True, help="manifest CSV with a `split` column")
    dp.add_argument("--fractions", default="0.7,0.15,0.15")
    dp.add_argument("--seed", type=int, default=0)
    dg = ds.add_parser("coverage", help="labelled-learner coverage per rule group against the gate targets")
    dg.add_argument("--reading", required=True)
    dg.add_argument("--manifest", required=True)
    dg.add_argument("--labels", default=None)
    dl = ds.add_parser("slots", help="blind-annotation sheet: the rule slots of one ayah, from the text only")
    dl.add_argument("--reading", required=True)
    dl.add_argument("--ayah", required=True, help="sura:aya in the reading's own numbering")
    dl.add_argument("--csv", default=None)
    dr = ds.add_parser("verify-refs", help="does each reference recitation read the reading it is filed under?")
    dr.add_argument("--manifest", required=True)
    dr.add_argument("--root", default=None)
    dr.add_argument("--out", required=True, help="refcheck JSON")
    dr.add_argument("--backend", default=None, help="muaalem (default) or synthetic (plumbing only)")
    dr.add_argument("--limit", type=int, default=0)
    return parser


def _cal(args) -> int:
    from tajweed_eval.cache import rules_version
    from . import gate, registry
    from .runs import git_state
    root = Path(args.out_dir) if getattr(args, "out_dir", None) else gate.cal_dir()
    if args.cal_command == "build":
        spec = registry.get(args.reading)
        doc = gate.build(spec.name, spec.riwayah, judge=Path(args.judge) if args.judge else None,
                         report=Path(args.report) if args.report else None,
                         summary=Path(args.summary) if args.summary else None, source=args.source, scope=args.scope,
                         current_rules=rules_version(), commit=git_state()["commit"],
                         eval_summary=Path(args.eval_summary) if args.eval_summary else None)
        p = gate.write_atomic(gate.cal_path(spec.riwayah, root), doc)
        failed = [k for k, c in doc["checks"].items() if not c["pass"]]
        print(f"wrote {p} (unsigned); failing checks: {failed or 'none'}")
        return 0
    if args.cal_command == "sign":
        spec = registry.get(args.reading)
        try:
            gate.sign(gate.cal_path(spec.riwayah, root), args.by, args.role, args.statement)
        except (OSError, ValueError) as ex:
            print(f"error: {ex}", file=sys.stderr)
            return 2
        print(f"signed {gate.cal_path(spec.riwayah, root)} by {args.by}")
        return 0
    if args.cal_command == "status":
        from .engine import READINGS, Engine
        eng = Engine(backend="muaalem")                  # reads the judge file only; the model is not loaded
        for name in READINGS:
            spec, st = registry.get(name), eng.gate_status(name)
            print(f"  {spec.name:<20} {st.status:<12} " + ("; ".join(st.reasons) or f"signed by {st.signed_by}"))
        return 0
    _parser().print_help()
    return 0


def _eval(args) -> int:
    from . import evalkit
    if args.eval_command == "build":
        p = evalkit.build_manifest(Path(args.out), plan=Path(args.plan) if args.plan else None)
        print(f"wrote {p}")
        return 0
    if args.eval_command == "run":
        out = evalkit.run(Path(args.manifest), out=Path(args.out) if args.out else None, backend=args.backend,
                          limit=args.limit)
        print(f"wrote {out}")
        return 0
    _parser().print_help()
    return 0


def _data(args) -> int:
    import json
    import pandas as pd
    from . import datasets as D
    cmd = args.data_command
    if cmd == "catalog":
        df = D.catalog_frame()
        cols = ["id", "source", "access", "license", "verdict", "riwayat", "roles", "learner_error_labels"]
        print(f"checked {D.CHECKED}\n" + df[cols].to_string(index=False))
        if args.csv:
            df.to_csv(args.csv, index=False)
        return 0
    if cmd == "slots":
        s, a = (int(x) for x in args.ayah.split(":"))
        sheet = D.slot_sheet(args.reading, s, a)
        if args.csv:
            sheet.to_csv(args.csv, index=False, encoding="utf-8")
        print(sheet.to_string(index=False))
        return 0
    if cmd not in ("validate", "inspect", "split", "coverage", "verify-refs"):
        _parser().print_help()
        return 0
    man = D.load_manifest(args.manifest)
    if cmd == "validate":
        probs = D.validate_manifest(man, allow_restricted=args.allow_restricted)
        if args.labels:
            probs += D.validate_labels(args.reading, man, pd.read_csv(args.labels, dtype=str).fillna(""))
        print("\n".join(f"  - {p}" for p in probs) if probs else f"ok: {len(man)} rows")
        return 1 if probs else 0
    if cmd == "inspect":
        rep = D.inspect_audio(man, Path(args.root) if args.root else None)
        if args.out:
            rep.to_csv(args.out, index=False)
        bad = rep[rep["problems"] != ""]
        print(f"{len(rep)} files, {len(bad)} with problems")
        if len(bad):
            print(bad[["recording_id", "problems"]].head(20).to_string(index=False))
        return 1 if len(bad) else 0
    if cmd == "split":
        fr = tuple(float(x) for x in args.fractions.split(","))
        man["split"] = D.speaker_disjoint_split(man, fractions=fr, seed=args.seed)
        man.to_csv(args.out, index=False)
        print(man.groupby(["source_type", "split"]).agg(recordings=("recording_id", "size"),
                                                        readers=("speaker_id", "nunique")).to_string())
        return 0
    if cmd == "coverage":
        labels = pd.read_csv(args.labels, dtype=str).fillna("") if args.labels else None
        print(json.dumps(D.coverage(args.reading, man, labels), indent=1, ensure_ascii=False))
        return 0
    from .engine import Engine
    eng = Engine(backend=args.backend) if args.backend else Engine()
    checks = D.verify_references(man, eng, root=Path(args.root) if args.root else None, limit=args.limit)
    rep = D.reference_report(checks)
    D.write_json(Path(args.out), rep)
    print(json.dumps(rep["by_reading"], indent=1))
    return 0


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
    if args.command == "cal":
        return _cal(args)
    if args.command == "eval":
        return _eval(args)
    if args.command == "data":
        return _data(args)
    _parser().print_help()
    return 0


if __name__ == "__main__":                                # pragma: no cover - module entry point
    raise SystemExit(main())
