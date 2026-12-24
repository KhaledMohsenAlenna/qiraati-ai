"""Calibration gate: strict (red) judging only for a reading with a signed-off calibration artifact.

A red finding tells a learner "you recited this wrongly". The app shows one only when all of these hold:

  * the request asked for the ``strict`` policy (the default is ``practice``: hints only, never red);
  * ``<QIRAATI_CAL_DIR>/cal_<riwayah>.json`` exists, parses and names this reading;
  * its evidence passes every threshold in ``THRESHOLDS`` (speaker-grouped, out-of-fold numbers);
  * the judge it describes is the judge loaded now (same sha256) and was fitted under the rules running now;
  * a named reviewer signed it off, and nothing in it changed after the signature (content hash).

Anything else is ``calibrating`` (an artifact exists but is not yet sufficient) or ``unverified`` (none), and every
red finding is shown as a practice hint with a "Calibrating / Unverified" banner. The gate never promotes anything:
it only removes red that is not backed by evidence.

Artifacts are written by ``qiraati cal build`` (from a Stage 3 report) and signed by ``qiraati cal sign``; a person
signs, never a script. ``runs/`` is git-ignored: the artifacts are deployment data, mounted into the container."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "qiraati-cal-1"
POLICIES = ("practice", "strict")
VERIFIED, CALIBRATING, UNVERIFIED = "verified", "calibrating", "unverified"

# Strict-mode thresholds. Upper ends are Wilson 95% bounds, so a small sample cannot pass on a lucky point estimate.
THRESHOLDS = {
    "min_speakers": 30,                 # distinct speakers in the out-of-fold evaluation
    "min_rows": 300,                    # judged rule slots
    "max_false_red_hi": 0.02,           # P(red | correct recitation of the slot), upper 95% bound
    "min_red_precision": 0.90,          # P(really wrong | shown red)
    "min_auc": 0.90,                    # pooled ranking quality
    "max_clip_false_alarm_hi": 0.10,    # P(at least one false red on a correct clip), upper 95% bound
}

_REPO = Path(__file__).resolve().parents[1]


def cal_dir() -> Path:
    return Path(os.environ.get("QIRAATI_CAL_DIR") or (_REPO / "runs"))


def cal_path(riwayah: str, root: Path | None = None) -> Path:
    return (root or cal_dir()) / f"cal_{riwayah}.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash(doc: dict) -> str:
    """Hash of everything except the signature block: a signed artifact edited afterwards no longer verifies."""
    body = {k: v for k, v in doc.items() if k != "sign_off"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def wilson_hi(p: float, n: float, z: float = 1.96) -> float:
    if not n:
        return 1.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (c + r) / d)


def checks(metrics: dict | None, thresholds: dict = THRESHOLDS) -> dict[str, dict]:
    """Each threshold -> {value, limit, pass}. A missing metric fails its check."""
    m = metrics or {}
    spec = [("min_speakers", "n_speakers", ">="), ("min_rows", "n_rows", ">="),
            ("max_false_red_hi", "false_red_rate_hi", "<="), ("min_red_precision", "red_precision", ">="),
            ("min_auc", "auc", ">="), ("max_clip_false_alarm_hi", "clip_false_alarm_hi", "<=")]
    out = {}
    for key, metric, op in spec:
        v, lim = m.get(metric), thresholds[key]
        ok = isinstance(v, (int, float)) and math.isfinite(v) and (v >= lim if op == ">=" else v <= lim)
        out[key] = {"metric": metric, "value": v, "limit": lim, "op": op, "pass": bool(ok)}
    return out


@dataclass
class GateStatus:
    reading: str
    riwayah: str
    status: str                          # verified | calibrating | unverified
    reasons: list[str] = field(default_factory=list)
    artifact: str | None = None
    signed_by: str | None = None
    signed_at: str | None = None
    metrics: dict | None = None
    scope: str | None = None

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED

    def to_dict(self) -> dict:
        return {**asdict(self), "verified": self.verified}


def maturity_ceiling(reading: str) -> str | None:
    """Why a reading can never be verified as registered, or None. The registry is the ceiling: a reading registered
    `uncalibrated_drill_only` (Warsh, Shu'bah) stays hints-only in every policy, whatever a calibration artifact or a
    signature says. Promotion is a reviewed code change to qiraati/registry.py, never a file dropped into runs/."""
    from . import registry
    try:
        spec = registry.get(reading)
    except (KeyError, LookupError, ValueError):
        return f"{reading} is not a registered reading"
    if spec.maturity not in ("calibrated", "partial"):
        return (f"registry maturity of {spec.name} is {spec.maturity}: hints only until a reviewed promotion in "
                "qiraati/registry.py")
    return None


def evaluate(reading: str, riwayah: str, *, judge_path: Path | None = None, judge_rules: str | None = None,
             current_rules: str | None = None, root: Path | None = None) -> GateStatus:
    """The gate state of one reading. Pure: reads the artifact (and hashes the judge file), changes nothing."""
    p = cal_path(riwayah, root)
    st = GateStatus(reading, riwayah, UNVERIFIED, artifact=p.name if p.exists() else None)   # no server paths
    if not p.exists():
        st.reasons.append(f"no calibration artifact {p.name}")
        return st
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        st.reasons.append(f"{p.name} is unreadable: {type(e).__name__}")
        return st
    if doc.get("schema") != SCHEMA or doc.get("reading") != reading:
        st.reasons.append(f"{p.name} is not a {SCHEMA} artifact for {reading}")
        return st
    st.metrics, st.scope = doc.get("metrics"), (doc.get("evidence") or {}).get("scope")
    if not doc.get("metrics"):
        st.reasons.append("no labelled evidence yet: " + ((doc.get("evidence") or {}).get("source") or "none"))
        return st                                         # unverified: nothing to check, nothing to sign
    st.status = CALIBRATING
    failed = [f"{k}: {c['metric']}={c['value']} needs {c['op']} {c['limit']}"
              for k, c in checks(doc.get("metrics")).items() if not c["pass"]]   # the code's thresholds, never the file's
    st.reasons += failed
    j = doc.get("judge") or {}
    if not j.get("sha256"):
        st.reasons.append("the artifact names no judge: there is nothing to grade with")
    elif judge_path is None or not Path(judge_path).exists():
        st.reasons.append("the judge named by the artifact is not loaded")
    elif sha256_file(Path(judge_path)) != j["sha256"]:
        st.reasons.append("the loaded judge differs from the calibrated one (sha256)")
    if judge_rules and current_rules and judge_rules != current_rules:
        st.reasons.append(f"the judge was fitted under rules {judge_rules}; rules {current_rules} are running "
                          "(rerun Stage 2/3)")
    so = doc.get("sign_off") or {}
    if not so.get("by"):
        st.reasons.append("awaiting reviewer sign-off")
    elif so.get("content_sha256") != content_hash(doc):
        st.reasons.append("the artifact changed after it was signed")
    else:
        st.signed_by, st.signed_at = so.get("by"), so.get("at")
    ceiling = maturity_ceiling(reading)
    if ceiling:
        st.reasons.append(ceiling)
    if not st.reasons:
        st.status = VERIFIED
    return st


class Gate:
    """Cached gate states for the web app: re-evaluated when an artifact or judge file changes (mtime)."""

    def __init__(self, root: Path | None = None):
        self.root = root
        self._lock = threading.Lock()
        self._cache: dict[tuple, GateStatus] = {}

    def status(self, reading: str, riwayah: str, judge_path: Path | None = None, judge_rules: str | None = None,
               current_rules: str | None = None) -> GateStatus:
        p = cal_path(riwayah, self.root)
        stamp = (p.stat().st_mtime_ns if p.exists() else None,
                 Path(judge_path).stat().st_mtime_ns if judge_path and Path(judge_path).exists() else None)
        key = (reading, riwayah, str(judge_path), judge_rules, current_rules, stamp)
        with self._lock:
            hit = self._cache.get(key)
            if hit is None:
                hit = evaluate(reading, riwayah, judge_path=judge_path, judge_rules=judge_rules,
                               current_rules=current_rules, root=self.root)
                self._cache = {k: v for k, v in self._cache.items() if k[:2] != (reading, riwayah)}
                self._cache[key] = hit
            return hit


def apply(items: list[dict], words: list[dict], text: list[dict], policy: str, gate: GateStatus) -> dict:
    """Demote every red finding (and every letter-error word) to a practice hint unless the policy is strict and the
    gate is verified. Returns the gate block for the response."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    strict_active = policy == "strict" and gate.verified
    demoted = 0
    if not strict_active:
        why = "calibration_gate" if policy == "strict" else "practice_policy"
        by_index = {}
        for it in items:
            if it.get("state") == "needs_correction":
                it.update(state="likely_needs_correction", decision="practice_hint", hint="likely_needs_correction",
                          graded=False, color=None, gate_demoted=True, reason_code=why)
                demoted += 1
            by_index[it["index"]] = it
        for w in words:
            if w.get("severity", 0) >= 4:
                w["severity"] = 3
                w["gate_demoted"] = True
        for t in text:
            for seg in t.get("segments", []):
                if seg.get("state") == "needs_correction":
                    seg["state"] = "likely_needs_correction"
    if strict_active:
        banner = None
    elif policy == "strict":
        banner = "calibrating" if gate.status == CALIBRATING else "unverified"
    else:
        banner = "practice" if gate.verified else ("calibrating" if gate.status == CALIBRATING else "unverified")
    return {"policy": policy, "strict_active": strict_active, "demoted": demoted, "banner": banner,
            **gate.to_dict()}


# ---------------------------------------------------------------------------------------------- building artifacts

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def metrics_from_stage3(report_csv: Path, summary_txt: Path | None = None, label: str = "ALL",
                        band: str = "adult") -> dict:
    """Strict-gate metrics from a Stage 3 out-of-fold report (stage3_report.csv) and summary (stage3_summary.txt).
    Adults are the default band: the child tier is too small to judge (see the summary)."""
    rows = list(csv.DictReader(open(report_csv, encoding="utf-8")))
    r = next((x for x in rows if x["label"] == label and x["band"] == band), None)
    if r is None:
        raise ValueError(f"{report_csv} has no row label={label} band={band}")
    n_ok, n_err = int(float(r["n_ok"])), int(float(r["n_err"]))
    fr, caught = _num(r["FR"]), _num(r["caught"])
    red_true, red_false = caught * n_err, fr * n_ok
    prec = red_true / (red_true + red_false) if red_true + red_false else None
    f1 = 2 * prec * caught / (prec + caught) if prec and caught else None
    m = {"band": band, "n_speakers": int(float(r["speakers"])), "n_rows": n_ok + n_err, "n_correct": n_ok,
         "n_wrong": n_err, "false_red_rate": fr, "false_red_rate_hi": _num(r["FR_hi"]),
         "missed_wrong_rate": _num(r["FA"]), "recall": caught, "red_precision": None if prec is None else round(prec, 4),
         "f1": None if f1 is None else round(f1, 4), "auc": _num(r["AUC"]), "coverage": _num(r["coverage"]),
         "uncertain": _num(r["uncertain"]), "clip_false_alarm": None, "clip_false_alarm_hi": None}
    if summary_txt and Path(summary_txt).exists():
        mm = re.search(r"clip_false_alarm\s+([\d.]+)\s+\[([\d.]+),\s*([\d.]+)\]", Path(summary_txt).read_text("utf-8"))
        if mm:
            m["clip_false_alarm"], m["clip_false_alarm_hi"] = float(mm.group(1)), float(mm.group(3))
    return m


def build(reading: str, riwayah: str, *, judge: Path | None, report: Path | None, summary: Path | None,
          source: str, scope: str, current_rules: str, eval_summary: Path | None = None,
          commit: str | None = None) -> dict:
    """An unsigned artifact. With no report (no labelled data for this reading yet) its metrics are empty and the
    gate stays closed: say so rather than invent numbers."""
    jinfo = None
    if judge is not None and Path(judge).exists():
        jd = json.loads(Path(judge).read_text(encoding="utf-8"))
        info = jd.get("info") or {}
        jinfo = {"path": Path(judge).name, "sha256": sha256_file(Path(judge)), "rules_version": info.get("rules_version"),
                 "fitted_families": info.get("fitted_families"), "benchmark": info.get("benchmark"), "cv": info.get("cv")}
    metrics = metrics_from_stage3(report, summary) if report is not None else None
    doc = {"schema": SCHEMA, "reading": reading, "riwayah": riwayah, "created_utc": _now(), "commit": commit,
           "rules_version_at_build": current_rules, "judge": jinfo,
           "evidence": {"source": source, "scope": scope, "labelled": metrics is not None},
           "metrics": metrics, "thresholds": THRESHOLDS, "checks": checks(metrics),
           "engineering_eval": json.loads(Path(eval_summary).read_text("utf-8")).get("per_reading", {}).get(reading)
           if eval_summary and Path(eval_summary).exists() else None,
           "sign_off": None}
    return doc


def write_atomic(path: Path, doc: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def sign(path: Path, by: str, role: str, statement: str) -> dict:
    """Record a reviewer's sign-off. Refuses an artifact whose checks fail: a signature cannot override evidence."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} artifact")
    failed = [k for k, c in checks(doc.get("metrics")).items() if not c["pass"]]
    if failed:
        raise ValueError(f"cannot sign: failing checks {failed}")
    if not by.strip() or not statement.strip():
        raise ValueError("a sign-off needs the reviewer's name and a statement")
    doc["sign_off"] = {"by": by.strip(), "role": role.strip(), "statement": statement.strip(), "at": _now(),
                       "content_sha256": content_hash(doc)}
    write_atomic(Path(path), doc)
    return doc


__all__ = ["CALIBRATING", "Gate", "GateStatus", "POLICIES", "SCHEMA", "THRESHOLDS", "UNVERIFIED", "VERIFIED", "apply",
           "build", "cal_dir", "cal_path", "checks", "content_hash", "evaluate", "maturity_ceiling", "metrics_from_stage3", "sign",
           "wilson_hi", "write_atomic"]
