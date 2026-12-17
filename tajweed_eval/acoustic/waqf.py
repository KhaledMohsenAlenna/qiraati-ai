"""Waqf vs wasl at a permitted stop (M1): which reading did the reader choose?

Two kinds of evidence, combined in one logistic score:
  acoustic  dll = log P(audio | waqf reading) - log P(audio | wasl reading), both whole-passage CTC likelihoods (the
            waqf reading is the two chunks' phonemes with their stop forms and the ibtida on the next word);
  pause     the silence at the word's aligned end (seconds), saturating at 0.5 s.
logit P(waqf) = dll / DLL_TEMP + PAUSE_W * min(pause, 0.5) / 0.5 + logit(prior)
The temperature and weight are design values (verify on recordings with labelled stops)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

DLL_TEMP = 3.0
PAUSE_W = 4.0
DECIDE = 0.9              # P(waqf) needed to add a stop the pause detector missed


@dataclass(frozen=True)
class WaqfDecision:
    word: int
    mark: str
    dll: float
    pause_s: float
    prior: float
    p_waqf: float
    decision: str           # "waqf" | "wasl" | "unclear"

    def to_dict(self) -> dict: return asdict(self)


def combine(dll: float, pause_s: float, prior: float = 0.5) -> float:
    prior = min(max(prior, 1e-3), 1 - 1e-3)
    z = (dll / DLL_TEMP if math.isfinite(dll) else 0.0) + PAUSE_W * min(max(pause_s, 0.0), 0.5) / 0.5 - PAUSE_W / 2 \
        + math.log(prior / (1 - prior))
    return 1 / (1 + math.exp(-z))


def decide(word: int, mark: str, dll: float, pause_s: float, prior: float = 0.5) -> WaqfDecision:
    p = combine(dll, pause_s, prior)
    return WaqfDecision(word, mark, dll, pause_s, prior, p,
                        "waqf" if p >= DECIDE else "wasl" if p <= 1 - DECIDE else "unclear")


def gap_at(pauses: list[tuple[float, float]], t_end: float, tol_s: float = 0.3) -> float:
    """Length of the silence that starts nearest the word's aligned end (0 if none within tol)."""
    best = 0.0
    for a, b in pauses:
        if abs(a - t_end) <= tol_s:
            best = max(best, b - a)
    return best


def score_stops(post, bench, first: int, last: int, layer_wasl, ends: dict, sig, stops) -> list[WaqfDecision]:
    """One decision per permitted stop inside [first, last). bench.reference(pause_after) phonetizes the waqf
    reading; its chunk layers are concatenated and scored against the same frames as the wasl layer."""
    from .ctc import log_likelihood
    from .passage import detect_pauses
    short = detect_pauses(sig, min_pause_s=0.08)
    try:
        ll_wasl = log_likelihood(post.phonemes, post.vocab.ids(layer_wasl.phonemes), post.vocab.blank)
    except KeyError:
        return []
    out = []
    for st in stops:
        if not (first <= st.word < last) or st.word not in ends:
            continue
        try:
            ref = bench.reference(tuple(sorted({first - 1, st.word} - {-1})))
            lays = [l for l in ref.phonetic if first <= l.first_word and l.last_word <= last]
            ph = "".join(l.phonemes for l in sorted(lays, key=lambda l: l.first_word))
            ll_waqf = log_likelihood(post.phonemes, post.vocab.ids(ph), post.vocab.blank)
        except Exception:          # a reading the vocabulary cannot express: no acoustic evidence
            ll_waqf = float("nan")
        out.append(decide(st.word, st.mark, ll_waqf - ll_wasl, gap_at(short, ends[st.word]), st.prior_waqf))
    return out
