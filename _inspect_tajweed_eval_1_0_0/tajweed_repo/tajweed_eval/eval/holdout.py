"""M4: the one-time evaluation of the held-out readers.

The judge fitted on the development readers (run_stage3(..., part="dev")["judge"]) is applied, unchanged, to the
held-out readers' labelled slots. Nothing is refitted on them. The first call needs unseal=True; it writes
HOLDOUT_OPENED.txt and holdout_result.json, and every later call returns that saved result instead of evaluating
again (the held-out set is spent once).

Adults: per-label FR / FA / caught / uncertain with Wilson intervals, clip false alarm, uncertain per mode.
Children: the API's child policy (adult accept thresholds, green only, never red); reported as the empirical error
rate of child greens with its Wilson interval, and the count of red child items (must be 0)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import clip_false_alarm, counts, wilson
from .split import SplitError, holdout, load_split, part_of


def _rates(df: pd.DataFrame, col: str = "verdict") -> dict:
    c = counts(df.assign(verdict=df[col]))
    r = lambda k, n: (c[k] / c[n]) if c[n] else float("nan")
    return {"n_ok": c["n_ok"], "n_err": c["n_err"], "FR": r("k_fr", "n_ok"), "FA": r("k_fa", "n_err"),
            "caught": r("k_caught", "n_err"), "coverage": r("k_decided", "n_judgeable"),
            "uncertain": r("k_uncertain", "n_judgeable"),
            "FR_ci": wilson(c["k_fr"], c["n_ok"]), "FA_ci": wilson(c["k_fa"], c["n_err"])}


def evaluate_holdout(long: pd.DataFrame, clips: pd.DataFrame, meta: pd.DataFrame, judge, split, out_dir,
                     unseal: bool = False, recitation_profile: str = "hafs_shatibiyyah", bench=None, truth=None,
                     modes=("strict", "standard", "gentle"), child_age: float = 12.0) -> dict:
    from ..api_v1 import item_for
    from ..judge import MODES
    from ..runner.stage2 import QDAT_5_109, with_readers
    from ..runner.stage3 import QDAT_TRUTH, labelled_rows
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    marker, saved = out / "HOLDOUT_OPENED.txt", out / "holdout_result.json"
    if marker.exists() and saved.exists():
        res = json.loads(saved.read_text(encoding="utf-8"))
        res["note"] = f"held-out set already evaluated ({marker.read_text().strip()}); returning the saved result"
        return res
    if not unseal:
        raise SplitError("the held-out readers are sealed until M4: pass unseal=True to evaluate them once")
    sp = split if isinstance(split, dict) else load_split(split)
    meta = with_readers(meta)
    rows = labelled_rows(long, clips, meta, bench or QDAT_5_109, truth or QDAT_TRUTH, recitation_profile)
    where = part_of(rows.speaker, sp)
    rows = rows[where == "holdout"].reset_index(drop=True)
    if not len(rows):
        raise SplitError("no labelled rows from held-out readers")
    marker.write_text(f"opened {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, split {sp['sha256'][:12]}, "
                      f"judge rules {judge.info.get('rules_version')}\n")
    pred = judge.predict(rows)
    for m in modes:
        pred[f"verdict_{m}"] = judge.predict(rows, mode=m).verdict.to_numpy()
    child = (pd.to_numeric(pred.age, errors="coerce") < child_age).to_numpy()
    ad, ch = pred[~child], pred[child]
    k, n = clip_false_alarm(ad) if len(ad) else (0, 0)
    res = {"format": "tajweed-holdout/1", "split_sha256": sp["sha256"], "readers_adult": int(ad.speaker.nunique()),
           "readers_child": int(ch.speaker.nunique()), "rows": int(len(pred)),
           "clip_false_alarm": [k / n if n else float("nan"), *wilson(k, n), n],
           "adult": {m: _rates(ad, f"verdict_{m}") for m in modes},
           "per_label": {lab: _rates(g, "verdict_standard") for lab, g in ad.groupby("label")}}
    # children: the API decision (adult green-only thresholds), never red
    dt = judge.config.duration_target
    items = [item_for(r, MODES["standard"], duration_target=dt) for r in ch.to_dict("records")]
    dec = np.array([i["decision"] for i in items]) if items else np.array([], str)
    green = dec == "correct"
    wrong = ~ch.correct.to_numpy(bool) if len(ch) else np.array([], bool)
    kg, ng = int((green & wrong).sum()), int(green.sum())
    res["children"] = {"items": int(len(items)), "red": int((dec == "needs_correction").sum()),
                       "green": ng, "green_wrong": kg,
                       "green_error_rate": kg / ng if ng else float("nan"), "green_error_ci": list(wilson(kg, ng)),
                       "practice_hint": int((dec == "practice_hint").sum()),
                       "uncertain": int((dec == "uncertain").sum())}
    pred.to_csv(out / "holdout_predictions.csv", index=False)
    saved.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def child_empirical(res: dict) -> dict:
    """What the API attaches to a child's green: the held-out children's empirical error and its interval."""
    c = res.get("children", {})
    return {"empirical_error": c.get("green_error_rate"), "ci95": c.get("green_error_ci"),
            "n_green": c.get("green"), "source": "held-out children (M4)"}
