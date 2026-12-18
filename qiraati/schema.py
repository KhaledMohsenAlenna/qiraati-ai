"""Reading-aware response contract on top of the frozen API schema v1.

The core `to_api_v1` response (and the golden Hafs response) is not changed. Reading endpoints pass it through
`with_reading()`, which only ADDS fields (the v1 validator ignores unknown fields, so a wrapped response is still a
valid v1 response) and can only LOWER what an item claims:

    reading               {"profile", "riwayah", "tariq", "maturity"}
    rule_status           {rule: calibration_status} for the rules present
    items[].calibration_status

Rule-level calibration_status and the per-slot guarantee_tier:

    calibrated               the reading's judge holds this rule's pools  -> core decisions unchanged
    partial                  pools for some cells only (adults, some allowed values)
                             -> core decisions unchanged; red only where guarantee_tier is calibrated (core rule)
    uncalibrated_drill_only  measured, never graded -> no colour at all: green and red become practice hints, the
                             guarantee is dropped, guarantee_tier is at most provisional
    planned                  not assessable yet -> with_reading() refuses the response
"""
from __future__ import annotations

from enum import Enum

from tajweed_eval.api_schema import validate as validate_v1
from tajweed_eval.api_v1 import DECISIONS

TIER_ORDER = ("not_assessable", "provisional", "calibrated")


class CalibrationStatus(str, Enum):
    CALIBRATED = "calibrated"
    PARTIAL = "partial"
    UNCALIBRATED_DRILL_ONLY = "uncalibrated_drill_only"
    PLANNED = "planned"


STATUSES = tuple(s.value for s in CalibrationStatus)
_TIER_CAP = {"calibrated": "calibrated", "partial": "calibrated", "uncalibrated_drill_only": "provisional"}


class ReadingResponseError(ValueError):
    pass


def effective_tier(status: str, judge_tier: str) -> str:
    """The slot's guarantee tier under the rule's calibration status: the lower of the two, never higher than what
    the judge established."""
    status = CalibrationStatus(status).value
    if status == "planned":
        raise ReadingResponseError("a planned reading has no assessable tier")
    cap = _TIER_CAP[status]
    return min(judge_tier, cap, key=TIER_ORDER.index)


def apply_status(item: dict, status: str) -> dict:
    """A copy of a v1 item under `status`; never raises what the item claims."""
    status = CalibrationStatus(status).value
    out = dict(item)
    out["calibration_status"] = status
    out["guarantee_tier"] = effective_tier(status, item["guarantee_tier"])
    if status == "uncalibrated_drill_only" and item["decision"] in ("correct", "needs_correction"):
        out.update(decision="practice_hint", color=None, graded=False, guarantee=None,
                   hint="likely_correct" if item["decision"] == "correct" else "likely_needs_correction")
    if out["decision"] != "needs_correction" and out["color"] == "red":
        out["color"] = None
    return out


def with_reading(response: dict, spec) -> dict:
    """The v1 response for a reading's endpoint: reading metadata, per-rule status, items under their status, and
    summary / tiers recounted from the items. `spec` is a qiraati.registry.ReadingSpec."""
    if spec.maturity == "planned":
        raise ReadingResponseError(f"{spec.name} is planned: it cannot be assessed yet")
    items = [apply_status(i, spec.status_of(i["rule"])) for i in response.get("items", [])]
    out = dict(response)
    out["items"] = items
    out["profile"] = spec.name
    out["reading"] = {"profile": spec.name, "riwayah": spec.riwayah, "tariq": spec.tariq, "maturity": spec.maturity}
    out["rule_status"] = {i["rule"]: i["calibration_status"] for i in items}
    out["summary"] = {d: sum(i["decision"] == d for i in items) for d in DECISIONS}
    out["tiers"] = {t: sum(i["guarantee_tier"] == t for i in items) for t in reversed(TIER_ORDER)}
    validate_reading_response(out)
    return out


def errors(response: dict) -> list[str]:
    out = []
    for k in ("reading", "rule_status"):
        if k not in response:
            out.append(f"$: missing {k}")
    rs = response.get("rule_status", {})
    for n, it in enumerate(response.get("items", [])):
        where = f"$.items[{n}] {it.get('slot_id')}"
        st = it.get("calibration_status")
        if st not in STATUSES or st == "planned":
            out.append(f"{where}: calibration_status {st!r}")
            continue
        if rs.get(it.get("rule")) != st:
            out.append(f"{where}: calibration_status {st!r} disagrees with rule_status")
        red = it.get("decision") == "needs_correction" or it.get("color") == "red"
        if red and not (st in ("calibrated", "partial") and it.get("guarantee_tier") == "calibrated"):
            out.append(f"{where}: red under {st!r} / {it.get('guarantee_tier')!r}")
        if st == "uncalibrated_drill_only" and (it.get("color") or it.get("graded")):
            out.append(f"{where}: drill-only rule shows a colour or a grade")
        if TIER_ORDER.index(it.get("guarantee_tier", "calibrated")) > TIER_ORDER.index(_TIER_CAP[st]):
            out.append(f"{where}: guarantee_tier above its status cap")
    return out


def validate_reading_response(response: dict) -> None:
    """Schema v1 (including its own no-red-outside-the-calibrated-adult-tier check) plus the reading rules."""
    validate_v1(response)
    e = errors(response)
    if e:
        raise ReadingResponseError("response breaks the reading contract:\n  " + "\n  ".join(e[:30]))


__all__ = ["CalibrationStatus", "ReadingResponseError", "STATUSES", "apply_status", "effective_tier", "errors",
           "validate_reading_response", "with_reading"]
