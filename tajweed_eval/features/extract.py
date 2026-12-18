"""Per-measure features for every slot, joint scoring for overlapping groups, quality flags attached first."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..acoustic.boundaries import BoundaryEstimate, estimate_boundaries
from ..acoustic.ctc import Alignment, log_likelihood, log_likelihood_batch
from ..acoustic.measures import lowband_ratio, nasal_murmur
from ..acoustic.model import Posteriors
from ..acoustic.signal import SpeakerSignal
from ..acoustic.tempo import VOWEL_TO_HARAKAH, Tempo, estimate_tempo
from ..acoustic.vocab import HARAKAT, MADD_TOKENS, QALQALA
from ..rules.types import Measure, Rule, Slot, SlotGroup
from ..text.reference import PhoneticLayer, Reference
from . import FeatureRecord
from .hypotheses import apply_edits, slot_edits
from .quality import (ALIGN_MIN, BOUNDARY_LOW, BOUNDARY_MIN, LOW_ALIGNMENT, NO_HYPOTHESIS, TEMPO_IMPLAUSIBLE,
                      TEMPO_PRIOR, TRUNCATED_END, TRUNCATED_START, UNALIGNED_EDGE, clip_flags, duration_evidence,
                      qalqala_evidence, slot_truncated)

JOINT_MAX = 512


@dataclass
class ClipContext:
    alignment: Alignment
    tempo: Tempo
    signal: SpeakerSignal
    boundaries: dict
    flags: set


def span_in_layer(ref: Reference, layer: PhoneticLayer, units: tuple[int, int]) -> tuple[int, int] | None:
    a, b = ref.uthmani_span(units)
    kept = []
    for c in range(a, b):
        k = c - layer.char_offset
        if 0 <= k < len(layer.mappings):
            s, e, deleted = layer.mappings[k]
            if not deleted and e > s:
                kept.append((s, e))
    return (min(s for s, _ in kept), max(e for _, e in kept)) if kept else None


def _heard(post: Posteriors, frames, nasal: str) -> dict:
    """What the model itself emits (greedy CTC) over the slot's frames, one frame of margin each side: how many
    copies of the expected nasal token it hears relative to the reference, and whether it hears a plain ن/م
    instead (izhar). The notebook's ghunna classifiers used these cues (n_, hasnoon)."""
    if frames is None:
        return {}
    f0, f1 = max(0, frames[0] - 1), min(post.n_frames, frames[1] + 1)
    ids = np.asarray(post.phonemes[f0:f1]).argmax(1)
    toks, prev = [], None
    for i in ids:
        if i != prev and i != post.vocab.blank:
            toks.append(post.vocab.id2tok[int(i)])
        prev = i
    heard = "".join(toks)
    plain = "م" if nasal in ("م", "۾") else "ن"
    return {"heard_nasal_n": float(heard.count(nasal)), "heard_plain": float(plain in heard and plain != nasal),
            "heard_any_nasal": float(any(c in heard for c in "ںنم۾"))}


def _evidence_complete(s: Slot, e: dict, sp, post: Posteriors, al: Alignment, sig) -> bool:
    """What each rule needs from the audio: a duration needs its end (the next sound's onset); qalqala needs the
    burst plus 30 ms; anything else needs its tokens not squeezed into the final frames."""
    if e and s.measure == Measure.DURATION:
        return duration_evidence(post, al, next(iter(e.values()))[1])
    if e and s.rule in (Rule.QALQALA_SUGHRA, Rule.QALQALA_KUBRA):
        return qalqala_evidence(post, al, sig, e["qalqala"][0])
    return not slot_truncated(post, al, sp, True)


def word_window(ref: Reference, layer: PhoneticLayer, word: int) -> tuple[int, int] | None:
    """The word's phoneme range plus the next word's first 3 phonemes (cross-word ikhfa / idgham / iqlab)."""
    sp = span_in_layer(ref, layer, ref.word_spans[word])
    if sp is None:
        return None
    end = sp[1]
    if word + 1 <= layer.last_word:
        nx = span_in_layer(ref, layer, ref.word_spans[word + 1])
        if nx is not None:
            end = max(end, nx[0] + 3)
    return sp[0], end


def _head_frac(post: Posteriors, level: str, frames: tuple[int, int] | None) -> float:
    lp = post.heads.get(level); ids = post.vocab.sifa.get(level)
    if lp is None or ids is None or frames is None:
        return float("nan")
    p = np.exp(lp[max(0, frames[0] - 1):frames[1] + 1]); a, b = p[:, ids[0]].sum(), p[:, ids[1]].sum()
    return float(a / (a + b)) if a + b > 0 else float("nan")


def _lse(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.logaddexp.reduce(x)) if len(x) else float("-inf")


def joint_scores(group: SlotGroup, edits: dict, phonemes: str, ll_of) -> dict:
    """Score every combination of the group's hypotheses over the same frames; return per-slot marginal
    posteriors and the best joint combination. A slot's marginal accounts for its neighbours' alternatives, so an
    added vowel after a qalqala is explained by the qalqala's `full_vowel` and not by a longer madd."""
    members = [s for s in group.slots if edits.get(s.id)]
    choices = [list(edits[s.id].items()) for s in members]
    if not members or int(np.prod([len(c) for c in choices])) > JOINT_MAX:
        return {}
    lls, combos = [], []
    for combo in product(*choices):
        toks = apply_edits(phonemes, [e for _, e in combo])
        if toks is None:
            return {}
        lls.append(ll_of(toks)); combos.append(tuple(lab for lab, _ in combo))
    L = np.asarray(lls); Z = _lse(L)
    out = {}
    for i, s in enumerate(members):
        out[s.id] = {lab: float(np.exp(_lse(L[[c[i] == lab for c in combos]]) - Z)) for lab in edits[s.id]}
    best = combos[int(np.nanargmax(np.where(np.isfinite(L), L, -np.inf)))]
    out["_best"] = {s.id: lab for s, lab in zip(members, best)}
    return out


def _duration_values(al, sig, tempo, phon, run, right_t):
    from ..acoustic.tempo import local_unit
    rs, re_ = run
    left = rs - 1 if rs > 0 and phon[rs - 1] in HARAKAT else rs
    on = al.onset(left)
    t_left = on / al.fps if on is not None else float("nan")
    if right_t is None:
        nxt = al.onset(re_) if re_ < len(phon) else None
        right_t = nxt / al.fps if nxt is not None else (al.hard_span(left, re_ - 1) or (0, 0))[1] / al.fps
    hs = al.hard_span(left, re_ - 1)
    v = {"dur_vit_s": (hs[1] - hs[0]) / al.fps if hs else np.nan,
         "dur_soft_s": al.soft_frames(left, re_ - 1) / al.fps,
         "dur_bounded_s": right_t - t_left,
         "dur_voiced_s": sig.voiced_extent(t_left, right_t),
         "n_tokens_ref": re_ - rs}
    for k in ("dur_vit_s", "dur_soft_s", "dur_bounded_s", "dur_voiced_s"):
        v["ratio_" + k[4:-2]] = v[k] / tempo.unit_s
    lu = local_unit(al, (t_left + right_t) / 2 if np.isfinite(t_left) else float("nan"), tempo)
    v["tempo_local_s"] = lu
    v["ratio_bounded_local"], v["ratio_voiced_local"] = v["dur_bounded_s"] / lu, v["dur_voiced_s"] / lu
    return v


def extract_features(ref: Reference, layer: PhoneticLayer, slots: list[Slot], groups: tuple[SlotGroup, ...],
                     post: Posteriors, session_prior: Tempo | None = None,
                     sig: SpeakerSignal | None = None) -> tuple[list[FeatureRecord], ClipContext]:
    phon = layer.phonemes
    al = Alignment.fit(post.phonemes, phon, post.vocab, post.fps)
    tempo = estimate_tempo(al, session_prior)
    sig = sig if sig is not None else SpeakerSignal(post.wave)     # reuse the passage-level analysis when given
    bounds: dict[str, BoundaryEstimate] = estimate_boundaries(ref, groups, al, sig)
    cflags = clip_flags(post, al, tempo, sig)
    cut = TRUNCATED_END in cflags
    cache: dict[str, float] = {}
    cache_lb: dict = {}

    def ll_of(toks: str) -> float:
        if toks not in cache:
            try:
                cache[toks] = log_likelihood(post.phonemes, post.vocab.ids(toks), post.vocab.blank)
            except KeyError:
                cache[toks] = float("nan")
        return cache[toks]

    cache[phon] = al.ll
    spans = {s.id: span_in_layer(ref, layer, s.units) for s in slots}
    edits = {s.id: (slot_edits(s, phon, spans[s.id], ref.units[s.units[1] - 1].vowel, ref.units[s.units[0]].char)
                    if spans[s.id] else {}) for s in slots}
    # score every hypothesis of the clip in one batched CTC pass: record the sequences first, then fill the cache
    wanted = set()
    for e_ in edits.values():
        for lab in list(e_)[1:]:
            t_ = apply_edits(phon, [e_[lab]])
            if t_ is not None:
                wanted.add(t_)
    for g in groups:
        if g.overlapping:
            joint_scores(g, edits, phon, lambda t_: wanted.add(t_) or 0.0)
    todo = []
    for t_ in wanted - set(cache):
        try:
            todo.append((t_, post.vocab.ids(t_)))
        except KeyError:
            cache[t_] = float("nan")
    if todo:
        for (t_, _), ll in zip(todo, log_likelihood_batch(post.phonemes, [i for _, i in todo], post.vocab.blank)):
            cache[t_] = float(ll)
    joint = {g.id: joint_scores(g, edits, phon, ll_of) for g in groups if g.overlapping}
    group_of = {s.id: g for g in groups for s in g.slots}
    right_bound = {b.left: b for g in groups for b in g.boundaries}
    touching = {}
    for g in groups:
        for b in g.boundaries:
            touching.setdefault(b.left, []).append(b.id); touching.setdefault(b.right, []).append(b.id)

    records = []
    for s in slots:
        v = {"tempo_unit_s": tempo.unit_s, "tempo_tier": tempo.tier, "tempo_conf": tempo.confidence,
             "vowel_to_harakah": VOWEL_TO_HARAKAH}           # the tier-2 scale these ratios were computed with
        flags = set()
        if s.word == layer.first_word and TRUNCATED_START in cflags:
            flags.add(TRUNCATED_START)
        if UNALIGNED_EDGE in cflags and s.word in (layer.first_word, layer.last_word):
            flags.add(UNALIGNED_EDGE)
        e, sp = edits[s.id], spans[s.id]
        if cut and s.word == layer.last_word and not _evidence_complete(s, e, sp, post, al, sig):
            flags.add(TRUNCATED_END)                      # slot level: only if this rule's own evidence is cut
        if TEMPO_IMPLAUSIBLE in cflags and s.measure == Measure.DURATION:
            flags.add(TEMPO_IMPLAUSIBLE)
        if not e or sp is None:
            records.append(FeatureRecord(s.id, v, frozenset(flags | {NO_HYPOTHESIS}))); continue
        labels = list(e)
        for lab in labels[1:]:
            v[f"dll_{lab}"] = ll_of(apply_edits(phon, [e[lab]])) - al.ll
        a, b = sp
        v["align_conf"] = al.confidence(a, b - 1)
        if v["align_conf"] < ALIGN_MIN:
            flags.add(LOW_ALIGNMENT)
        frames = al.hard_span(a, b - 1)
        if s.measure == Measure.DURATION:
            cs, ce, _ = e[labels[0]]
            rb = right_bound.get(s.id)
            right_t = bounds[rb.id].t_s if rb is not None and np.isfinite(bounds[rb.id].t_s) else None
            v.update(_duration_values(al, sig, tempo, phon, (cs, ce), right_t))
            if tempo.tier == 3 and tempo.confidence == 0.0:
                flags.add(TEMPO_PRIOR)
        elif s.rule in (Rule.QALQALA_SUGHRA, Rule.QALQALA_KUBRA):
            k = e["qalqala"][0]
            letter_on = al.onset(k - 1) if k > 0 else None
            hs = al.hard_span(max(0, k - 1), k)
            v["qal_frac"] = _head_frac(post, "qalqla", hs)
            if letter_on is not None and hs is not None:
                v.update(sig.burst_features((letter_on - 2) / al.fps, min(len(sig.wave) / 16000, (hs[1] + 3) / al.fps)))
        elif isinstance(s.rule, Rule):                   # ghunna rules (a reading's identity rule keeps only dll_*)
            v["ghunna_frac"] = _head_frac(post, "ghonna", frames)
            cs, ce, canon = e[labels[0]]
            v["run_soft_s"] = al.soft_frames(cs, ce - 1) / al.fps
            v["run_ratio"] = v["run_soft_s"] / tempo.unit_s
            v.update(_heard(post, al.hard_span(cs, ce - 1), canon[:1]))
            if s.rule in (Rule.IKHFA, Rule.IQLAB, Rule.IKHFA_SHAFAWI):     # M3: tempo-normalised nasal murmur
                if "lowband" not in cache_lb:
                    cache_lb["lowband"] = lowband_ratio(sig.wave)
                v.update(nasal_murmur(post, al, sig, tempo, (cs, ce), cache_lb["lowband"]))
        if any(bounds[bid].confidence < BOUNDARY_MIN for bid in touching.get(s.id, [])):
            flags.add(BOUNDARY_LOW)
        g = group_of.get(s.id)
        if g is not None and g.overlapping and joint.get(g.id):
            for lab, p in joint[g.id].get(s.id, {}).items():
                v[f"jp_{lab}"] = p
            v["joint_best"] = joint[g.id]["_best"].get(s.id)
        records.append(FeatureRecord(s.id, v, frozenset(flags)))
    return records, ClipContext(al, tempo, sig, bounds, cflags)
