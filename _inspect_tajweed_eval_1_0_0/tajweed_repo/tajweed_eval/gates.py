"""Milestone acceptance gates. Each gate returns a table of checks (check, value, target, result) and writes it as
JSON, so a run's verdict can be sent back as one small file.

M0 (foundations), run in two steps around the notebook's Stage 3 run:
  m0_before_stage3  environment and pins, reader ids, the frozen split, and a reproduction of v0.6.1 (all readers,
                    clip-id folds as v0.6.1 had them) against its numbers;
  m0_after_stage3   the development-reader run becomes the frozen baseline M1-M3 are compared against."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# v0.6.1 on qdat_bench (159 clips, T4, 2026-12-10), band "all", standard mode, as reported by the user. Replace with
# stage3_report.csv values once that file is available.
V0_6_1 = {
    ("AUC", "qalqalah"): 0.990,
    ("AUC", "noon_moshaddadah_len"): 0.943,
    ("AUC", "noon_mokhfah_len"): 0.789,
    ("forced_F1", "noon_mokhfah_len"): 0.767,
    ("AUC", "separate_madd"): 0.861,
    ("uncertain", "ALL"): 0.438,
    ("caught", "ALL"): 0.371,
    ("clip_false_alarm", "ALL"): 0.070,
}
TOLERANCE = {"AUC": 0.01, "forced_F1": 0.01, "uncertain": 0.02, "caught": 0.02, "clip_false_alarm": 0.02}
BASELINE_METRICS = ("AUC", "AUC_lo", "AUC_hi", "forced_F1", "FR", "FA", "caught", "coverage", "uncertain", "not_judged")


def _check(name, value, target, ok) -> dict:
    return {"check": name, "value": value, "target": target, "result": "PASS" if ok else "FAIL"}


def _save(table: pd.DataFrame, path, extra: dict | None = None) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = {"checks": table.to_dict("records"), **(extra or {})}
    path.write_text(json.dumps(body, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def environment_checks(restart_needed: bool = False, require_pins: bool = True) -> list[dict]:
    from .pins import pin_report
    out = [_check("no restart needed after installs", not restart_needed, True, not restart_needed)]
    r = subprocess.run([sys.executable, "-c", "import numpy, scipy.stats, sklearn; print(numpy.__version__, "
                        "scipy.__version__, sklearn.__version__)"], capture_output=True, text=True)
    out.append(_check("numpy / scipy.stats / sklearn import in a fresh interpreter",
                      r.stdout.strip() or r.stderr.strip()[-200:], "imports", r.returncode == 0))
    for p in pin_report():
        ok = p["status"] == "ok" or (not require_pins and p["status"] != "MISMATCH")
        out.append(_check(f"{p['package']} pinned", p["installed"], p["pinned"], ok))
    return out


def reader_checks(meta: pd.DataFrame, min_readers: int = 30) -> tuple[list[dict], pd.DataFrame]:
    from .runner.stage2 import reader_ids
    spk, source = reader_ids(meta)
    per = spk.value_counts()
    age = pd.to_numeric(meta.get("age"), errors="coerce")
    kids = spk[(age < 12).to_numpy()].nunique() if age is not None else 0
    out = [_check("reader ids from original_id", source, "original_id", source == "original_id"),
           _check("readers", int(spk.nunique()), f">= {min_readers}", spk.nunique() >= min_readers),
           _check("clips per reader (max)", int(per.max()), "info", True),
           _check("child readers (age < 12)", int(kids), "info", True)]
    return out, per.rename("clips").to_frame()


def reproduce_v061(long, clips, meta, out_dir, k: int = 5, seeds: int = 10, **kw) -> tuple[list[dict], dict]:
    """Stage 3 exactly as v0.6.1 ran it: every reader, folds grouped by clip id. M0 changes no scoring, so the
    numbers must match v0.6.1's within TOLERANCE."""
    from .eval.cv import clip_false_alarm_rate
    from .runner.stage3 import QDAT_CONFIG_V061, run_stage3
    kw.setdefault("config", QDAT_CONFIG_V061)            # v1.0 judge changes (M3/M4) are not part of the reproduction
    m = meta.drop(columns=["original_id", "speaker_source"], errors="ignore").assign(speaker=meta["id"].astype(str))
    res = run_stage3(long, clips, m, out_dir, k=k, seeds=seeds, progress=False, **kw)
    rep = res["report"]; rep = rep[rep.band == "all"].set_index("label")
    cfa = clip_false_alarm_rate(res["oof"])[0]
    out = []
    for (metric, label), ref in V0_6_1.items():
        v = cfa if metric == "clip_false_alarm" else float(rep.at[label, metric]) if label in rep.index else np.nan
        tol = TOLERANCE[metric]
        out.append(_check(f"v0.6.1 reproduced: {metric} {label}", round(v, 3), f"{ref} ± {tol}",
                          np.isfinite(v) and abs(v - ref) <= tol))
    return out, res


def m0_before_stage3(long, clips, meta, out_dir, split_path, restart_needed: bool = False, reproduce: bool = True,
                     k: int = 5, seeds: int = 10, require_pins: bool = True, **stage3_kw) -> dict:
    """Environment, readers, split (created once, then only loaded) and the v0.6.1 reproduction."""
    from .eval import split as sp
    from .runner.stage2 import with_readers
    meta = with_readers(meta)
    checks = environment_checks(restart_needed, require_pins)
    rc, per_reader = reader_checks(meta)
    checks += rc
    split_path = Path(split_path)
    if split_path.exists():
        split = sp.load_split(split_path); made = "loaded"
    else:
        split = sp.make_split(meta); sp.save_split(split, split_path); made = "created"
        split = sp.load_split(split_path)
    n_ad = len(split["dev"]) + len(split["holdout_adults"])
    frac = len(split["holdout_adults"]) / max(1, n_ad)
    checks += [_check(f"split {made} and verified", split["sha256"][:16], "checksum ok", True),
               _check("held-out adult readers", f"{len(split['holdout_adults'])} of {n_ad} ({frac:.0%})", "~20%",
                      abs(frac - sp.HOLDOUT_FRAC) <= 0.03),
               _check("every child reader held out", len(split["holdout_children"]), "all",
                      set(split["holdout_children"]) >= set(meta.loc[pd.to_numeric(meta.age, errors="coerce") < 12,
                                                                     "speaker"].astype(str)))]
    res = None
    if reproduce:
        rep_checks, res = reproduce_v061(long, clips, meta, Path(out_dir) / "m0_reproduce_v061", k, seeds, **stage3_kw)
        checks += rep_checks
    table = pd.DataFrame(checks)
    _save(table, Path(out_dir) / "m0_gate_before.json", {"split_sha256": split["sha256"]})
    return {"table": table, "split": split, "split_path": str(split_path), "per_reader": per_reader,
            "reproduction": res}


def baseline_from(res: dict, split: dict) -> dict:
    """The frozen development baseline: per label, bands all and adult, plus clip false alarm and the modes."""
    from .eval.cv import clip_false_alarm_rate
    rep = res["report"]
    cols = [c for c in BASELINE_METRICS if c in rep]
    per = {f"{r['label']}|{r['band']}": {c: (None if pd.isna(r[c]) else round(float(r[c]), 4)) for c in cols}
           for _, r in rep[rep.band.isin(["all", "adult"])].iterrows()}
    cfa = clip_false_alarm_rate(res["oof"])
    return {"format": "tajweed-baseline/1", "tag": "v0.6.1-dev", "split_sha256": split["sha256"],
            "readers": int(res["rows"].speaker.nunique()), "rows": int(len(res["rows"])),
            "clip_false_alarm": [round(float(x), 4) for x in cfa[:3]] + [int(cfa[3])],
            "per_label": per, "modes": res["modes"].to_dict("records"),
            "feature_choice": res["judge"].info.get("feature_choice")}


def m0_after_stage3(res3: dict, before: dict, out_dir) -> dict:
    """Checks the Stage 3 run used exactly the development readers, then freezes its numbers as the baseline."""
    split = before["split"]
    used = set(map(str, res3["rows"].speaker))
    from .eval.split import holdout
    checks = list(before["table"].to_dict("records"))
    checks += [_check("Stage 3 ran on development readers only", f"{len(used)} readers",
                      f"{len(split['dev'])} dev, 0 held out", used <= set(split["dev"]) and not used & holdout(split)),
               _check("split recorded in the Stage 3 summary", str(res3["summary"].get("split", pd.Series([""])).iloc[0]),
                      "part=dev", str(res3["summary"].get("split", pd.Series([""])).iloc[0]).endswith("part=dev"))]
    base = baseline_from(res3, split)
    path = Path(out_dir) / "baseline_dev_v0_6_1.json"
    path.write_text(json.dumps(base, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    table = pd.DataFrame(checks)
    verdict = "PASS" if (table.result == "PASS").all() else "FAIL"
    _save(table, Path(out_dir) / "m0_gate.json", {"verdict": verdict, "split_sha256": split["sha256"],
                                                   "baseline": str(path)})
    return {"table": table, "verdict": verdict, "baseline": base, "baseline_path": str(path)}


# ===================================================================================================== v1.0: M1-M5

GOLDEN_SPECIAL = {(10, 59): "ibdal", (6, 143): "ibdal", (41, 44): "tasheel", (11, 41): "imalah", (12, 11): "ishmam",
                  (36, 52): "sakt", (111, 1): "qalqala_akbar"}


def _skip(name, why) -> dict:
    return {"check": name, "value": why, "target": "", "result": "SKIP"}


def m1_checks(mushaf: bool = True) -> tuple[list[dict], dict]:
    import logging
    logging.getLogger("tajweed_eval.mapping").setLevel(logging.ERROR)   # repairs are expected; the agreement is the check
    from .rules.catalog import CATALOG, UPSTREAM_TYPES, rules_for_upstream
    from .rules.extended import tag_all
    from .text import build_reference
    out, info = [], {}
    from .rules.types import EXTENDED_RULES
    core = sum(1 for r in CATALOG if r not in EXTENDED_RULES)
    out.append(_check("rules catalogued (core + extended)", f"{len(CATALOG)} ({core} + {len(CATALOG) - core})", 44,
                      len(CATALOG) == 44))
    unm = [t for t in UPSTREAM_TYPES if not rules_for_upstream(t)]
    out.append(_check("quran-transcript rule types mapped to our rules", f"{len(UPSTREAM_TYPES) - len(unm)} of "
                      f"{len(UPSTREAM_TYPES)}", "all", not unm))
    sp = []
    for (s, a), rule in GOLDEN_SPECIAL.items():
        try:
            ref = build_reference(s, a, phonetize=False)
            got = {x.rule.value: x for x in tag_all(ref)}
            ok = rule in got and (rule != "ibdal" or got[rule].allowed == frozenset({"ibdal", "tasheel"}))
        except Exception as ex:
            ok = False; got = {"error": repr(ex)}
        sp.append(ok)
    out.append(_check("special cases tagged (ibdal both readings, tasheel, imalah, ishmam, sakt, akbar)",
                      f"{sum(sp)} of {len(sp)}", "all", all(sp)))
    try:
        import quran_transcript  # noqa: F401
        from .eval.golden.expectations import CASES
        from .rules.upstream import cross_check
        tabs = []
        cases = {**CASES, "qdat 5:109 w7-14": ((5, 109), (7, 14), None)}
        for name, ((s, a), (f, l), _) in cases.items():
            n = len(build_reference(s, a, phonetize=False).words)
            ref = build_reference(s, a, pause_after=tuple(x for x in (f - 1, l) if 0 <= x < n - 1))
            tabs.append(cross_check(ref, f, l).assign(case=name))
        d = pd.concat(tabs, ignore_index=True)
        agr = float(d.matched.sum() / max(1, d.n_upstream.sum()))
        info["cross_check"] = d.groupby("type")[["n_upstream", "matched"]].sum().reset_index()
        out.append(_check("upstream tajweed spans (after position repair) agree with our tagger", round(agr, 3),
                          ">= 0.95", agr >= 0.95))
    except ImportError:
        out.append(_skip("upstream tajweed spans agree with our tagger", "quran-transcript not installed"))
    if mushaf:
        try:
            from quran_transcript import Aya  # type: ignore
            from collections import Counter
            seen, errs, n = Counter(), [], 0
            for sura in range(1, 115):
                aya = 1
                while True:
                    try:
                        txt = Aya(sura, aya).get().uthmani
                    except Exception:
                        break
                    try:
                        ref = build_reference(sura, aya, uthmani=txt, phonetize=False)
                        for stop in (True, False):
                            for x in tag_all(ref, stop=stop):
                                seen[x.rule.value] += 1
                    except Exception as ex:
                        errs.append(f"{sura}:{aya} {type(ex).__name__}")
                    n += 1; aya += 1
            info["mushaf_rule_counts"] = dict(seen)
            out.append(_check("whole Mushaf tagged crash-free (waqf + wasl)", f"{n} ayat, {len(errs)} errors",
                              "6236 ayat, 0 errors", n == 6236 and not errs))
            out.append(_check("every rule occurs in the Mushaf", f"{len(seen)} of 44", 44, len(seen) == 44))
        except ImportError:
            out.append(_skip("whole Mushaf tagged crash-free", "quran-transcript not installed"))
    return out, info


def m2_checks(long: pd.DataFrame | None, meta: pd.DataFrame | None, split: dict | None, n_synth: int = 100) -> tuple[list[dict], dict]:
    from .eval.integrity_synth import run, summary
    from .eval.metrics import wilson
    s = summary(run(n_per_kind=n_synth, seed=0))
    out = [_check("synthetic splices detected (stutter/skip/substitution/haraka; word or boundary)",
                  round(s["detection_word_or_neighbour"], 3), ">= 0.90", s["detection_word_or_neighbour"] >= 0.90),
           _check("synthetic splices detected on the exact word", round(s["detection"], 3), "info", True),
           _check("synthetic clean words falsely flagged", round(s["false_flag_clean_words"], 4), "<= 0.01",
                  s["false_flag_clean_words"] <= 0.01)]
    if long is not None and "word_integrity" in long and meta is not None:
        from .runner.stage2 import with_readers
        m = with_readers(meta)
        adult = set(m.loc[pd.to_numeric(m.age, errors="coerce") >= 12, "id"].astype(str))
        if split is not None:
            dev = set(split["dev"]); adult &= set(m.loc[m.speaker.astype(str).isin(dev), "id"].astype(str))
        w = long[long.id.astype(str).isin(adult) & long.word_integrity.isin(["ok", "lahn_jali"])]
        w = w.drop_duplicates(["id", "chunk", "word"])
        rate = float((w.word_integrity == "lahn_jali").mean()) if len(w) else float("nan")
        k = int((w.word_integrity == "lahn_jali").sum())
        out.append(_check("qdat adult (dev) words flagged lahn jali (false-flag proxy)",
                          f"{rate:.4f} ({k}/{len(w)}) {wilson(k, len(w)) if len(w) else ''}", "<= 0.01",
                          np.isfinite(rate) and rate <= 0.01))
    else:
        out.append(_skip("qdat adult words flagged lahn jali", "no Stage 2 word_integrity column (synthetic run?)"))
    return out, {"synthetic": s}


def m3_checks(res3: dict) -> list[dict]:
    from .api_v1 import item_for
    out = []
    rep, thr = res3["report"], res3["thresholds"]
    r = rep[(rep.label == "noon_mokhfah_len") & (rep.band == "all")]
    if len(r):
        lo = float(r.AUC_lo.iloc[0]); auc_ = float(r.AUC.iloc[0])
        out.append(_check("ikhfa (noon_mokhfah_len) dev AUC lower bound", f"{lo:.3f} (AUC {auc_:.3f})", "> 0.789",
                          np.isfinite(lo) and lo > 0.789))
        t = thr[(thr.label == "noon_mokhfah_len") & (thr.band == "adult")]
        nr = float(t.no_reject_threshold.iloc[0]) if len(t) else float("nan")
        out.append(_check("ikhfa reject threshold no longer saturated (share of folds with none)", nr, "< 1.0",
                          np.isfinite(nr) and nr < 1.0))
    else:
        out.append(_skip("ikhfa dev AUC", "label noon_mokhfah_len not in this run"))
    oof = res3["oof"]
    sm = oof[(oof.label == "separate_madd") & (oof.seed == oof.seed.min())] if "label" in oof else oof.iloc[:0]
    if len(sm):
        red3 = 0
        for row in sm.to_dict("records"):
            it = item_for(row, 0.10, duration_target=res3["judge"].config.duration_target)
            from .service.feedback_ar import madd_estimate
            if 2.5 <= madd_estimate(row) < 3.5 and it["decision"] == "needs_correction":
                red3 += 1
        out.append(_check("separate madd heard at ~3 harakat is never red (practice_hint)", red3, 0, red3 == 0))
    feats = res3["rows"]
    if "murmur_ratio" in feats:
        fin = float(np.isfinite(pd.to_numeric(feats.loc[feats.rule == "ikhfa", "murmur_ratio"], errors="coerce")).mean())
        out.append(_check("ikhfa nasal-murmur measured (share of ikhfa rows)", round(fin, 3), ">= 0.9", fin >= 0.9))
    return out


def m4_checks(res3: dict, long, clips, meta, split_path, out_dir, unseal: bool) -> tuple[list[dict], dict]:
    from .eval.holdout import child_empirical, evaluate_holdout
    out = []
    md = res3["modes"].set_index("mode")
    for mode, tgt in (("standard", 0.35), ("gentle", 0.20)):
        u = float(md.at[mode, "uncertain"]) if mode in md.index else float("nan")
        out.append(_check(f"dev uncertain ({mode})", round(u, 3), f"<= {tgt}", np.isfinite(u) and u <= tgt))
    if split_path is None or not Path(split_path).exists():
        out.append(_skip("held-out evaluation", "no frozen split file"))
        return out, {}
    try:
        res = evaluate_holdout(long, clips, meta, res3["judge"], split_path, Path(out_dir) / "m4_holdout",
                               unseal=unseal, recitation_profile=res3["summary"].get("recitation_profile",
                                                                                     pd.Series(["hafs_shatibiyyah"])).iloc[0]
                               or "hafs_shatibiyyah")
    except Exception as ex:
        out.append(_check("held-out evaluation ran", f"{type(ex).__name__}: {ex}"[:160], "ok", False))
        return out, {}
    cfa = res["clip_false_alarm"]
    out.append(_check("held-out clip false alarm (adults)", f"{cfa[0]:.3f} [{cfa[1]:.3f}, {cfa[2]:.3f}] of {cfa[3]}",
                      "<= 0.10", cfa[0] <= 0.10))
    for mode, tgt in (("standard", 0.35), ("gentle", 0.20)):
        u = res["adult"][mode]["uncertain"]
        out.append(_check(f"held-out uncertain ({mode})", round(u, 3), f"<= {tgt}", np.isfinite(u) and u <= tgt))
    a = res["adult"]["standard"]
    out.append(_check("held-out FR / FA / caught (standard, adults)",
                      f"{a['FR']:.3f} / {a['FA']:.3f} / {a['caught']:.3f}", "info", True))
    c = res["children"]
    out.append(_check("children: red marks", c["red"], 0, c["red"] == 0))
    out.append(_check("children: green error rate [Wilson 95%] (adult thresholds, green only)",
                      f"{c['green_error_rate']:.3f} {tuple(round(x, 3) for x in c['green_error_ci'])} "
                      f"of {c['green']} greens" if c["green"] else "no greens", "info", True))
    if "note" in res:
        out.append(_check("held-out set opened once", res["note"][:120], "info", True))
    return out, {"holdout": res, "child_empirical": child_empirical(res)}


def m5_checks(response: dict | None) -> list[dict]:
    from .api_schema import errors
    if response is None:
        return [_skip("service response validates against schema v1", "no response")]
    e = errors(response)
    items = response.get("items", [])
    flagged = [i for i in items if i["decision"] in ("needs_correction", "practice_hint")]
    missing = [i["slot_id"] for i in flagged if not i.get("feedback_ar")]
    madd = [i for i in flagged if str(i["rule"]).startswith("madd_") and i.get("measurement")]
    digits = all(any(ch in "٠١٢٣٤٥٦٧٨٩" or "حركت" in i["feedback_ar"] for ch in i["feedback_ar"]) for i in madd)
    return [_check("service response validates against schema v1", f"{len(e)} errors", 0, not e),
            _check("schema_version", response.get("schema_version"), "1.0", response.get("schema_version") == "1.0"),
            _check("every flagged / hinted item has Arabic feedback", f"{len(flagged) - len(missing)} of {len(flagged)}",
                   "all", not missing),
            _check("madd feedback quotes the measured length", f"{len(madd)} madd items", "digits",
                   digits),
            _check("guarantee tiers reported", json.dumps(response.get("tiers", {})), "present", "tiers" in response)]


def v1_gate(res3: dict, long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame, out_dir, split_path=None,
            response: dict | None = None, unseal: bool = True, mushaf: bool = True, n_synth: int = 100) -> dict:
    """M1-M5 acceptance for tajweed_eval 1.0.0, then the one-time held-out evaluation (M4). Writes
    m1_m5_gate.json (and m4_holdout/holdout_result.json); returns {"table", "verdict", "info"}."""
    import time
    from .eval.split import load_split
    t0 = time.time()
    split = load_split(split_path) if split_path and Path(split_path).exists() else None
    rows, info = [], {}
    c, i1 = m1_checks(mushaf); rows += [{"milestone": "M1", **x} for x in c]; info.update(i1)
    c, i2 = m2_checks(long, meta, split, n_synth); rows += [{"milestone": "M2", **x} for x in c]; info.update(i2)
    rows += [{"milestone": "M3", **x} for x in m3_checks(res3)]
    c, i4 = m4_checks(res3, long, clips, meta, split_path, out_dir, unseal); rows += [{"milestone": "M4", **x} for x in c]
    info.update(i4)
    rows += [{"milestone": "M5", **x} for x in m5_checks(response)]
    table = pd.DataFrame(rows)
    graded = table[table.result != "SKIP"]
    verdict = "PASS" if (graded.result == "PASS").all() else "FAIL"
    from . import __version__
    _save(table, Path(out_dir) / "m1_m5_gate.json",
          {"verdict": verdict, "tajweed_eval": __version__, "seconds": round(time.time() - t0, 1),
           "synthetic": info.get("synthetic"), "holdout": info.get("holdout"),
           "child_empirical": info.get("child_empirical")})
    if info.get("child_empirical") and res3.get("judge") is not None:
        res3["judge"].info["child_green_empirical"] = info["child_empirical"]     # the API quotes it on child greens
    return {"table": table, "verdict": verdict, "info": info}
