"""JSON Schema (draft 2020-12 subset) of the frozen v1 response, and a dependency-free validator for it.
Changing a field's name, type or allowed values is a breaking change: it needs schema_version 2.0."""
from __future__ import annotations

from .api_v1 import DECISIONS, SCHEMA_VERSION

_NUM = {"type": ["number", "null"]}
_STR = {"type": "string"}
_STRN = {"type": ["string", "null"]}

ITEM = {
    "type": "object",
    "required": ["slot_id", "word_index", "word", "rule", "rule_name_ar", "measure", "extended", "guarantee_tier",
                 "speaker_profile", "score", "reason_code", "root_cause", "guarantee", "hint", "measurement",
                 "decision", "color", "graded", "feedback_ar"],
    "properties": {
        "slot_id": _STR, "word_index": {"type": "integer"}, "word": _STRN, "rule": _STR, "rule_name_ar": _STR,
        "measure": {"enum": ["duration", "identity", "sifa", "none"]}, "extended": {"type": "boolean"},
        "guarantee_tier": {"enum": ["calibrated", "provisional", "not_assessable"]},
        "speaker_profile": {"enum": ["adult", "child", "unknown"]}, "score": _NUM, "reason_code": _STR,
        "root_cause": _STR, "guarantee": {"type": ["object", "null"]},
        "hint": {"enum": [None, "likely_needs_correction", "likely_correct", "borderline_3h", "inconsistent_length"]},
        "measurement": {"type": ["object", "null"]}, "decision": {"enum": list(DECISIONS)},
        "color": {"enum": [None, "green", "red"]}, "graded": {"type": "boolean"}, "feedback_ar": _STRN},
}
RESPONSE = {
    "type": "object",
    "required": ["schema_version", "status", "mode", "preflight", "items"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION}, "status": {"enum": ["ok", "rerecord"]},
        "mode": {"enum": ["strict", "standard", "gentle"]}, "preflight": {"type": "object"},
        "passage": _STR, "profile": _STR, "speaker_profile": {"enum": ["adult", "child", "unknown"]},
        "rerecord_recommended": {"type": "boolean"}, "rerecord_reasons": {"type": "array", "items": _STR},
        "summary": {"type": "object", "required": list(DECISIONS)},
        "tiers": {"type": "object", "required": ["calibrated", "provisional", "not_assessable"]},
        "integrity": {"type": "array", "items": {"type": "object",
                                                 "required": ["word_index", "word", "status", "kind", "feedback_ar"]}},
        "waqf": {"type": "array"}, "consistency": {"type": "array"}, "timings_ms": {"type": "object"},
        "notes": {"type": "array"}, "items": {"type": "array", "items": ITEM}},
}

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list,
          "null": type(None)}


def _type_ok(x, t) -> bool:
    ts = t if isinstance(t, list) else [t]
    for name in ts:
        if name == "integer" and isinstance(x, bool):
            continue
        if name == "number" and isinstance(x, bool):
            continue
        if isinstance(x, _TYPES[name]):
            return True
    return False


def errors(x, schema: dict = RESPONSE, path: str = "$") -> list[str]:
    out = []
    if "const" in schema and x != schema["const"]:
        out.append(f"{path}: {x!r} != {schema['const']!r}")
    if "enum" in schema and x not in schema["enum"]:
        out.append(f"{path}: {x!r} not in {schema['enum']}")
    if "type" in schema and not _type_ok(x, schema["type"]):
        out.append(f"{path}: {type(x).__name__} is not {schema['type']}")
        return out
    if isinstance(x, dict):
        for k in schema.get("required", []):
            if k not in x:
                out.append(f"{path}: missing {k}")
        for k, sub in schema.get("properties", {}).items():
            if k in x:
                out += errors(x[k], sub, f"{path}.{k}")
    if isinstance(x, list) and "items" in schema:
        for i, v in enumerate(x):
            out += errors(v, schema["items"], f"{path}[{i}]")
    return out


def validate(response: dict) -> None:
    """Raises ValueError listing every violation; returns None when the response matches schema v1."""
    e = errors(response)
    if e:
        raise ValueError("response does not match schema v1:\n  " + "\n  ".join(e[:30]))
    for it in response.get("items", []):
        if it["decision"] == "needs_correction" and (it["guarantee_tier"] != "calibrated" or
                                                     it["speaker_profile"] == "child"):
            raise ValueError(f"{it['slot_id']}: red outside the calibrated adult tier")
