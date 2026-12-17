"""Frozen API schema v1 (M4 + M5): one JSON response per recording, `schema_version: "1.0"`.

Item decisions: correct | needs_correction | uncertain | practice_hint | not_assessed | see_root_cause.
Guarantee tiers (rules/catalog.py):
  calibrated      the judge holds this rule's own conformal pools: red (needs_correction, P(false flag) <=
                  alpha_eff) and green (correct, P(false pass) <= beta of the mode; scope "rule" or "family");
  provisional     no calibrated pools (extended rules, or a core rule the judge was not fitted on): green or
                  practice_hint only, NEVER red; green needs the canonical reading to dominate (p >= 0.9);
  not_assessable  ishmam: reported, never judged.
Children (age < 12): adult thresholds on within-speaker / tempo-normalised features, green only, never red; the
green's empirical child error rate and Wilson interval come from the held-out children (M4 gate) when the judge
carries them (info["child_green_empirical"]).
Separate madd heard at ~3 harakat is a borderline practice_hint, never red (M3). Madds of one rule read at clearly
different lengths in one recording get an `inconsistent_length` hint (taswiya, M3)."""
from __future__ import annotations

import json
import math

from .rules.catalog import CALIBRATED, NOT_ASSESSABLE, PROVISIONAL, name_ar, tier_ceiling
from .service.feedback_ar import feedback, madd_estimate, measurement, word_feedback

SCHEMA_VERSION = "1.0"
DECISIONS = ("correct", "needs_correction", "uncertain", "practice_hint", "not_assessed", "see_root_cause")
COLOR = {"correct": "green", "needs_correction": "red"}
P_GREEN, P_HINT = 0.90, 0.20          # provisional: canonical posterior needed for green / below which a hint
REASON_CODES = {
    "truncated_end": "audio_cut_off", "truncated_start": "audio_started_late", "unaligned_edge": "unclear_edges",
    "low_alignment_conf": "unclear_audio", "no_hypothesis_span": "reference_mismatch",
    "reference_mismatch": "reference_mismatch", "tempo_implausible": "tempo_out_of_range",
    "tempo_prior_only": "too_short_to_measure_tempo", "boundary_low_conf": "unclear_boundary",
    "lahn_jali": "lahn_jali", "not_audible": "not_audible", "no_evidence": "no_evidence",
    "robust child margin": "child_calibration_unavailable", "not calibrated for this rule": "rule_not_calibrated",
    "too few calibration scores": "rule_not_calibrated", "between thresholds": "borderline",
}
RERECORD = {"audio_cut_off", "audio_started_late", "unclear_edges", "unclear_audio"}
CONSISTENCY_RULES = ("madd_monfasel", "madd_muttasil", "madd_silah_kubra", "madd_aared", "madd_leen")
CONSISTENCY_SPREAD = 1.25             # harakat between the shortest and longest reading of one rule (verify)


def _code(reason) -> str:
    parts = [p for p in str(reason or "").split(",") if p]
    if "lahn_jali" in parts:
        return "lahn_jali"
    return REASON_CODES.get(parts[0], parts[0]) if parts else ""


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(x) else round(x, 4)


def _b(x) -> bool:
    if isinstance(x, str):
        return x.strip().lower() in ("true", "1")
    try:
        return bool(x) and not (isinstance(x, float) and math.isnan(x))
    except (TypeError, ValueError):
        return False


def guarantee_tier(row: dict) -> str:
    ceiling = tier_ceiling(row.get("rule"))
    if ceiling == NOT_ASSESSABLE or str(row.get("measure")) == "none":
        return NOT_ASSESSABLE
    if _b(row.get("extended")) or ceiling == PROVISIONAL:
        return PROVISIONAL
    if str(row.get("reason", "")) in ("not calibrated for this rule", "too few calibration scores") \
            or str(row.get("level_reject", "")) in ("", "none") and row.get("verdict") not in ("not_judged", "suppressed"):
        return PROVISIONAL
    return CALIBRATED


def _provisional(row: dict) -> tuple[str, str | None]:
    """(decision, hint) for an uncalibrated rule: green when the canonical reading clearly wins, a practice hint
    when an alternative clearly wins, never red."""
    p = _f(row.get("p_canonical"))
    if p is None:                                    # a core rule without pools: its prior score (high = error)
        s = _f(row.get("score"))
        p = None if s is None else 1 - s
    if p is None:
        return "uncertain", None
    if p >= P_GREEN:
        return "correct", None
    if p <= P_HINT:
        return "practice_hint", "likely_needs_correction"
    return "uncertain", None


def _est_len(row) -> float:
    r = madd_estimate(row)
    return r if math.isfinite(r) else float("nan")


def item_for(row: dict, mode_beta: float, gender: str = "m", duration_target=None,
             child_empirical: dict | None = None) -> dict:
    verdict, band = row.get("verdict"), row.get("band", "unknown") or "unknown"
    tier = guarantee_tier(row)
    code = _code(row.get("reason", "")) if verdict in ("uncertain", "not_judged") else ""
    item = {"slot_id": row.get("slot_id"), "word_index": int(row.get("word", -1)), "word": row.get("word_text"),
            "rule": row.get("rule"), "rule_name_ar": name_ar(row.get("rule")), "measure": row.get("measure"),
            "extended": _b(row.get("extended")), "guarantee_tier": tier, "speaker_profile": band,
            "score": _f(row.get("score")), "reason_code": code, "root_cause": row.get("root_cause", "") or "",
            "guarantee": None, "hint": None, "measurement": None}
    if tier == NOT_ASSESSABLE:
        item.update(decision="not_assessed", reason_code="not_audible")
    elif verdict == "not_judged":
        item.update(decision="not_assessed")
    elif verdict == "suppressed":
        item.update(decision="see_root_cause")
    elif tier == PROVISIONAL:
        d, h = _provisional(row)
        item.update(decision=d, hint=h, reason_code=item["reason_code"] or ("rule_not_calibrated" if d == "uncertain" else ""))
        if d == "correct":
            item["guarantee"] = {"type": "provisional", "note": "uncalibrated rule: green only when the written "
                                 "reading clearly dominates; never red"}
    elif band == "child":
        s, ta, tr = _f(row.get("score")), _f(row.get("t_accept_adult")), _f(row.get("t_reject_adult"))
        if s is not None and ta is not None and s < ta:
            item.update(decision="correct", guarantee={"type": "child_adult_threshold", **(child_empirical or {})})
        elif s is not None and tr is not None and s > tr:
            item.update(decision="practice_hint", hint="likely_needs_correction")
        else:
            item.update(decision="uncertain", reason_code=item["reason_code"] or "child_calibration_unavailable")
    elif verdict == "accept":
        scope = "family" if "family" in str(row.get("level_accept", "")) else "rule"
        item.update(decision="correct", guarantee={"type": "conformal", "max_false_pass": mode_beta, "scope": scope})
    elif verdict == "reject":
        if str(row.get("rule")) == "madd_monfasel" and 2.5 <= _est_len(row) < 3.5:
            item.update(decision="practice_hint", hint="borderline_3h")
        else:
            item.update(decision="needs_correction",
                        guarantee={"type": "conformal", "max_false_flag": _f(row.get("alpha_eff"))})
    else:
        item.update(decision="uncertain")
    if item["decision"] in ("correct", "needs_correction"):
        item["reason_code"] = ""
    if item["decision"] in ("needs_correction", "practice_hint"):
        item["measurement"] = measurement(row, duration_target)
    item["color"] = COLOR.get(item["decision"])
    item["graded"] = item["decision"] in ("correct", "needs_correction") and tier == CALIBRATED
    item["feedback_ar"] = feedback(row, item["decision"], gender, duration_target, item["hint"])
    return item


def consistency_hints(rows: list[dict], items: list[dict], gender: str = "m") -> list[dict]:
    """Taswiya: one rule's madds read at clearly different lengths in one recording."""
    out = []
    by = {}
    for r, it in zip(rows, items):
        if r.get("rule") in CONSISTENCY_RULES and it["decision"] not in ("not_assessed", "see_root_cause"):
            L = _est_len(r)
            if math.isfinite(L):
                by.setdefault(r["rule"], []).append((L, r, it))
    for rule, xs in by.items():
        if len(xs) < 2:
            continue
        lo, hi = min(x[0] for x in xs), max(x[0] for x in xs)
        if hi - lo >= CONSISTENCY_SPREAD:
            out.append({"rule": rule, "rule_name_ar": name_ar(rule), "min_harakat": round(lo, 2),
                        "max_harakat": round(hi, 2), "words": [x[1].get("word_text") for x in xs]})
            for L, r, it in xs:
                if it["decision"] in ("correct", "uncertain"):
                    it.update(decision="practice_hint", hint="inconsistent_length", color=None, graded=False,
                              feedback_ar=feedback(r, "practice_hint", gender, None, "inconsistent_length"))
    return out


def to_api_v1(assessment, mode_beta: float = 0.10, gender: str = "m", duration_target=None,
              child_empirical: dict | None = None, clip_extra: dict | None = None) -> dict:
    v = assessment.verdicts
    rows = v.to_dict("records")
    items = [item_for(r, mode_beta, gender, duration_target, child_empirical) for r in rows]
    consistency = consistency_hints(rows, items, gender)
    clip = {**assessment.clip, **(clip_extra or {})}
    flags = {f for f in str(clip.get("clip_flags", "")).split(",") if f}
    codes = [i["reason_code"] for i in items]
    reasons = sorted({c for c in codes if c in RERECORD} | {_code(f) for f in flags if _code(f) in RERECORD})
    judged = [i for i in items if i["decision"] != "not_assessed"]
    try:
        lahn = json.loads(clip.get("lahn_jali") or "[]")
    except (TypeError, ValueError):
        lahn = []
    try:
        waqf = [d for d in json.loads(clip.get("waqf_decisions") or "[]") if "error" not in d]
    except (TypeError, ValueError):
        waqf = []
    integrity = [{"word_index": int(x["word"]), "word": x.get("word_text"), "status": "lahn_jali",
                  "kind": x.get("kind", ""), "feedback_ar": word_feedback(x, gender)} for x in lahn]
    tiers = {t: sum(i["guarantee_tier"] == t for i in items) for t in (CALIBRATED, PROVISIONAL, NOT_ASSESSABLE)}
    return {"schema_version": SCHEMA_VERSION, "passage": assessment.passage, "profile": assessment.profile,
            "speaker_profile": items[0]["speaker_profile"] if items else "unknown",
            "rerecord_recommended": bool(reasons) and len(judged) < 0.7 * max(1, len(items))
            or "audio_cut_off" in reasons,
            "rerecord_reasons": reasons,
            "summary": {d: sum(i["decision"] == d for i in items) for d in DECISIONS},
            "tiers": tiers, "integrity": integrity,
            "waqf": [{"word_index": int(d["word"]), "decision": d["decision"], "p_waqf": _f(d["p_waqf"])} for d in waqf],
            "consistency": consistency,
            "timings_ms": getattr(assessment, "timings_ms", {}), "notes": list(assessment.notes), "items": items}
