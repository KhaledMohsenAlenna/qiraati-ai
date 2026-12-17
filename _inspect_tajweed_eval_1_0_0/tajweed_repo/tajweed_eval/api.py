"""Structured, JSON-ready output for an app or API: one item per rule slot plus a clip summary.

Decisions: correct | needs_correction | uncertain | not_assessed | see_root_cause | practice_hint.
Only `correct` and `needs_correction` are graded. Their `guarantee` states the calibrated bound behind them
(needs_correction: P(flagging a correct reading) <= alpha_eff; correct: P(passing a wrong reading) <= beta).

Child policy: there is no child calibration set (9 children in qdat_bench), so a child never gets a graded verdict
that the robust margin does not support. Where it does not, the item is a `practice_hint` with graded=False:
the adult threshold's reading of the score ('likely_needs_correction' / 'likely_correct' / 'unclear'), labelled as
an unvalidated hint for practice, never as an assessment."""
from __future__ import annotations

import math

import numpy as np

REASON_CODES = {
    "truncated_end": "audio_cut_off", "truncated_start": "audio_started_late", "unaligned_edge": "unclear_edges",
    "low_alignment_conf": "unclear_audio", "no_hypothesis_span": "reference_mismatch",
    "reference_mismatch": "reference_mismatch", "tempo_implausible": "tempo_out_of_range",
    "tempo_prior_only": "too_short_to_measure_tempo", "boundary_low_conf": "unclear_boundary",
    "robust child margin": "child_calibration_unavailable", "not calibrated for this rule": "rule_not_calibrated",
    "too few calibration scores": "rule_not_calibrated", "between thresholds": "borderline",
}
RERECORD = {"audio_cut_off", "audio_started_late", "unclear_edges", "unclear_audio"}


def _code(reason: str) -> str:
    parts = [p for p in str(reason or "").split(",") if p]
    return REASON_CODES.get(parts[0], parts[0]) if parts else ""


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(x) else round(x, 4)


def to_api(assessment, beta: float = 0.10) -> dict:
    v = assessment.verdicts
    items, codes = [], []
    for r in v.to_dict("records"):
        verdict, band = r.get("verdict"), r.get("band", "unknown")
        code = _code(r.get("reason", "")) if verdict in ("uncertain", "not_judged") else ""
        item = {"slot_id": r.get("slot_id"), "word_index": int(r.get("word", -1)), "word": r.get("word_text"),
                "rule": r.get("rule"), "score": _f(r.get("score")), "speaker_profile": band,
                "graded": verdict in ("accept", "reject"), "reason_code": code, "root_cause": r.get("root_cause", ""),
                "guarantee": None, "hint": None}
        if verdict == "accept" and r.get("reason") == "child tier":
            item.update(decision="correct", guarantee={"max_false_pass": _f(r.get("child_bound")),
                                                       "unit": "per child speaker"})
        elif verdict == "accept":
            item.update(decision="correct", guarantee={"max_false_pass": beta})
        elif verdict == "reject":
            item.update(decision="needs_correction", guarantee={"max_false_flag": _f(r.get("alpha_eff"))})
        elif verdict == "suppressed":
            item.update(decision="see_root_cause")
        elif verdict == "not_judged":
            item.update(decision="not_assessed")
        elif band == "child" and code == "child_calibration_unavailable":
            s, tr, ta = _f(r.get("score")), _f(r.get("t_reject_adult")), _f(r.get("t_accept_adult"))
            hint = ("likely_needs_correction" if s is not None and tr is not None and s > tr else
                    "likely_correct" if s is not None and ta is not None and s < ta else "unclear")
            item.update(decision="practice_hint", hint=hint)
        else:
            item.update(decision="uncertain")
        codes.append(code); items.append(item)
    clip = assessment.clip
    flags = {f for f in str(clip.get("clip_flags", "")).split(",") if f}
    reasons = sorted({c for c in codes if c in RERECORD} | {_code(f) for f in flags if _code(f) in RERECORD})
    judged = [i for i in items if i["decision"] != "not_assessed"]
    return {"passage": assessment.passage, "profile": assessment.profile,
            "speaker_profile": items[0]["speaker_profile"] if items else "unknown",
            "rerecord_recommended": bool(reasons) and len(judged) < 0.7 * max(1, len(items)) or "audio_cut_off" in reasons,
            "rerecord_reasons": reasons,
            "summary": {d: sum(i["decision"] == d for i in items) for d in
                        ("correct", "needs_correction", "uncertain", "practice_hint", "not_assessed", "see_root_cause")},
            "timings_ms": getattr(assessment, "timings_ms", {}), "notes": list(assessment.notes), "items": items}
