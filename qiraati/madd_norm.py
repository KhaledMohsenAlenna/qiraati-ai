"""Tempo-aware, per-speaker madd normaliser for UNCALIBRATED duration hints.

The harakah unit is measured on light syllables (tajweed_eval.acoustic.tempo), so a slow reader's madds are already
divided by a slow unit. What the unit cannot see is *style*: expert murattal readers (al-Husary, al-Dosary) hold
every long madd well past its canonical count, evenly, while their light syllables stay short. Measured against the
unit alone, each of those madds looks over-long, and on the real-reciter evaluation that was the main source of false
"likely needs correction" hints on clean recitation (docs/READINESS.md section 2).

The check: a reader who holds their *other* long madds at s times the canonical length is held to s here too.

  ratio(slot)    estimated harakat / the longest allowed length, for every measured madd whose longest allowed
                 length is >= LONG_MIN (lazim, muttasil, munfasil, 'arid, badal-tul, silah...). Natural madds (2) are
                 never a style reference and never relaxed: stretching a natural madd stays a finding.
  scale(slot)    median ratio of the clip's long madds EXCEPT this one (leave-one-out, so a single over-long madd
                 cannot excuse itself), blended with an optional per-speaker prior (earlier clips of the same reader,
                 weight PRIOR_WEIGHT), clamped to [1, SCALE_MAX]. Never below 1: a fast reader is not made stricter.
  relaxed        an overshoot hint whose length divided by scale is within the overshoot margin becomes `uncertain`
                 (reason_code `tempo_style`), never `likely_correct`: style explains the length, it does not prove the
                 madd right.

Scope: only provisional, ungraded duration items (Warsh, Shu'bah, and Hafs madds without conformal pools). Graded
Hafs verdicts of the frozen judge are never touched, and nothing here can produce red.
"""
from __future__ import annotations

import json
import math
from statistics import median

LONG_MIN = 4.0          # longest allowed length (harakat) that makes a madd a style reference
SCALE_MAX = 2.0         # the most a style may stretch a madd before it is a finding again
PRIOR_WEIGHT = 2.0      # a per-speaker prior counts as this many observations of the clip
PRIOR_RANGE = (0.5, 3.0)
REASON = "tempo_style"


def _finite(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _allowed(row: dict) -> list[float]:
    try:
        return [float(x) for x in json.loads(row.get("allowed") or "[]") if not isinstance(x, bool)]
    except (TypeError, ValueError):
        return []


def observations(rows, estimate) -> dict[str, dict]:
    """slot_id -> {est, longest, ratio, long} for every duration slot with a finite estimate and allowed lengths.
    `estimate(row)` returns the estimated harakat (tajweed_eval.service.feedback_ar.madd_estimate)."""
    out = {}
    for r in rows:
        if r.get("measure") not in (None, "duration") or not r.get("slot_id"):
            continue
        allowed = _allowed(r)
        try:
            est = _finite(estimate(r))
        except (TypeError, ValueError, KeyError):
            est = None
        if est is None or est <= 0 or not allowed:
            continue
        longest = max(allowed)
        if longest <= 0:
            continue
        out[str(r["slot_id"])] = {"est": est, "longest": longest, "ratio": est / longest, "long": longest >= LONG_MIN}
    return out


def check_prior(prior) -> float | None:
    """A caller-supplied per-speaker scale, or None. Out-of-range or non-numeric values are refused (ValueError)."""
    if prior is None or prior == "":
        return None
    p = _finite(prior)
    if p is None or not PRIOR_RANGE[0] <= p <= PRIOR_RANGE[1]:
        raise ValueError(f"madd_scale must be a number in [{PRIOR_RANGE[0]}, {PRIOR_RANGE[1]}]")
    return p


def style_scale(obs: dict[str, dict], exclude: str | None = None, prior: float | None = None) -> tuple[float, int]:
    """(scale, n_reference_madds) for a slot: leave-one-out median over the clip's other long madds, blended with the
    prior, clamped to [1, SCALE_MAX]."""
    ratios = [o["ratio"] for k, o in obs.items() if o["long"] and k != exclude]
    n = len(ratios)
    if n == 0 and prior is None:
        return 1.0, 0
    if n == 0:
        s = prior
    elif prior is None:
        s = median(ratios)
    else:
        s = (n * median(ratios) + PRIOR_WEIGHT * prior) / (n + PRIOR_WEIGHT)
    return float(min(SCALE_MAX, max(1.0, s))), n


def clip_scale(obs: dict[str, dict]) -> float | None:
    """This clip's own madd style (median ratio over its long madds), for the caller to keep as a speaker prior; None
    with fewer than two long madds (one madd is not a style)."""
    ratios = [o["ratio"] for o in obs.values() if o["long"]]
    return round(float(median(ratios)), 3) if len(ratios) >= 2 else None


def relax(items: list[dict], rows, estimate, *, margin: float, prior: float | None = None) -> dict:
    """Withdraw overshoot hints that the reader's own madd style explains. Mutates `items`; returns the summary that
    goes into the response as `madd_style`."""
    rows = list(rows)
    obs = observations(rows, estimate)
    relaxed = []
    for it in items:
        if it.get("measure") != "duration" or it.get("graded") or it.get("hint") != "likely_needs_correction":
            continue
        if it.get("guarantee_tier") not in (None, "provisional"):
            continue
        o = obs.get(str(it.get("slot_id")))
        if o is None or not o["long"] or o["est"] <= o["longest"]:
            continue                                   # natural madds and undershoots are never relaxed
        s, n = style_scale(obs, exclude=str(it.get("slot_id")), prior=prior)
        if s <= 1.0:
            continue
        normalised = o["est"] / s
        if normalised - o["longest"] < margin:
            it.update(decision="uncertain", hint=None, color=None, graded=False, reason_code=REASON,
                      measurement={"estimated_harakat": round(o["est"], 2), "style_scale": round(s, 3),
                                   "normalised_harakat": round(normalised, 2), "reference_madds": n,
                                   "allowed": sorted(_allowed(next((r for r in rows if str(r.get("slot_id")) ==
                                                                    str(it.get("slot_id"))), {})))})
            relaxed.append(str(it.get("slot_id")))
    return {"clip_scale": clip_scale(obs), "long_madds": sum(o["long"] for o in obs.values()), "prior": prior,
            "relaxed": relaxed, "scale_max": SCALE_MAX}


__all__ = ["LONG_MIN", "PRIOR_WEIGHT", "REASON", "SCALE_MAX", "check_prior", "clip_scale", "observations", "relax",
           "style_scale"]
