"""Stage 2 on synthetic audio: F0 adaptation, tempo tiers, truncation flags, joint hypotheses, boundaries, passage
selection, pauses, padding. The real-model path runs in tajweed_eval.runner.stage2.run_qdat (notebook or script)."""
import dataclasses

import numpy as np
import pytest

from tajweed_eval.acoustic import (Alignment, SpeakerSignal, Tempo, assign_pauses, detect_pauses, estimate_tempo, pad_clip,
                                   select_passage)
from tajweed_eval.acoustic.padding import SR
from tajweed_eval.acoustic.synth import FPS, make_vocab, synthesize
from tajweed_eval.features import extract_features
from tajweed_eval.features.quality import TRUNCATED_END
from tajweed_eval.rules import Rule, group_overlaps, tag
from tajweed_eval.text import PhoneticLayer, build_reference

WAW = "ۥ"
CANON = "ءَلبُرُ" + WAW * 4 + "ج" + "ڇ"            # ٱلْبُرُوجِ read alone: ibtida ءَ, aared 4, qalqala kubra
CANON_FRAMES = [3, 2, 3, 3, 2, 3, 2] + [3] * 4 + [4, 2]


def buruj():
    """85:1 read with a stop after word 1, so word 2 (ٱلْبُرُوجِ) is its own chunk. Hand-written phonetic layer."""
    r = build_reference(85, 1, pause_after=(1,), phonetize=False)
    a, b = r.tokens.word_char_spans[2]
    text = r.uthmani[a:b]
    per_char = {"ٱ": (0, 2, False), "ل": (2, 3, False), "ْ": (3, 3, True), "ب": (3, 4, False), "ر": (5, 6, False),
                "و": (7, 11, False), "ج": (11, 13, False), "ِ": (13, 13, True)}
    dammas = iter([(4, 5, False), (6, 7, False)])
    maps = tuple(next(dammas) if c == "ُ" else per_char[c] for c in text)
    layer = PhoneticLayer(2, 2, text, a, CANON, (), maps, ())
    ref = dataclasses.replace(r, phonetic=(layer,))
    slots = tag(ref, 2, 2)
    return ref, layer, slots, group_overlaps(ref, slots)


def voice(f0, segments, amp=0.25):
    """segments: list of (seconds, voiced?)"""
    out = []
    for dur, v in segments:
        n = int(dur * SR); t = np.arange(n) / SR
        out.append(amp * (np.sin(2 * np.pi * f0 * t) + 0.5 * np.sin(4 * np.pi * f0 * t)) if v else np.zeros(n))
    return (np.concatenate(out) + np.random.default_rng(0).normal(0, 0.002, sum(len(o) for o in out))).astype(np.float32)


@pytest.mark.parametrize("f0", [110.0, 220.0, 320.0, 450.0])
def test_f0_adaptation_is_continuous(f0):
    sig = SpeakerSignal(voice(f0, [(0.2, False), (0.5, True), (0.2, False), (0.3, True), (0.2, False)]))
    assert abs(sig.median_f0 - f0) / f0 < 0.06
    lo, hi = sig.f0_bounds
    assert lo == pytest.approx(max(60, 0.5 * sig.median_f0)) and hi == pytest.approx(min(700, 2 * sig.median_f0))
    assert sig.voiced_extent(0.1, 0.8) == pytest.approx(0.5, abs=0.04)


def test_fixed_400hz_ceiling_halves_f0_but_adaptive_does_not():
    """With a fixed 100-400 Hz range a 450 Hz voice is read an octave low (2 periods); the adaptive range is not."""
    from tajweed_eval.acoustic.signal import _autocorr_f0, _frames
    w = voice(450.0, [(0.2, False), (0.5, True), (0.3, False)])
    adaptive = SpeakerSignal(w)
    peak, f0 = _autocorr_f0(_frames(w, 0.04, 0.01), 100.0, 400.0)
    fixed_median = float(np.median(f0[peak > 0.45]))
    assert abs(adaptive.median_f0 - 450) / 450 < 0.06 and abs(fixed_median - 225) / 225 < 0.1


def test_tempo_tier1_from_light_syllables():
    toks = "بَتَكَدَبَتَكَدَبَتَ"
    post = synthesize(toks, [3, 2] * (len(toks) // 2))
    al = Alignment.fit(post.phonemes, toks, post.vocab, post.fps)
    tempo = estimate_tempo(al)
    assert tempo.tier == 1 and tempo.unit_s == pytest.approx(5 / FPS, abs=0.02) and tempo.confidence > 0.5


def test_tempo_falls_back_to_prior_without_syllables():
    toks = "ا" * 2
    post = synthesize(toks, [3, 3])
    tempo = estimate_tempo(Alignment.fit(post.phonemes, toks, post.vocab, post.fps))
    assert tempo.tier == 3 and tempo.unit_s == pytest.approx(0.19) and tempo.confidence == 0.0


SESSION = Tempo(0.2, 1, 0.9, 12)        # a tempo already measured earlier in the session


def _features(tokens, frames, session_prior=SESSION, **kw):
    ref, layer, slots, groups = buruj()
    post = synthesize(tokens, frames, vocab=make_vocab(CANON + "\u0650"), **kw)
    recs, ctx = extract_features(ref, layer, slots, groups, post, session_prior=session_prior)
    by_rule = {next(s.rule for s in slots if s.id == r.slot_id): r for r in recs}
    return by_rule, ctx, groups


def test_group_and_boundary_on_buruj():
    _, _, slots, groups = buruj()
    g = next(g for g in groups if g.overlapping)
    assert g.rules == (Rule.MADD_AARED, Rule.QALQALA_KUBRA) and g.boundaries[0].kind == "plosive_closure"


def test_joint_scoring_separates_added_vowel_from_madd():
    clean, ctx_a, _ = _features(CANON, CANON_FRAMES)
    vowel_tokens = CANON[:-1] + "ِ"                       # the reader adds a kasra after ج instead of qalqala
    added, ctx_b, _ = _features(vowel_tokens, CANON_FRAMES[:-1] + [4])
    aa, qa = clean[Rule.MADD_AARED], clean[Rule.QALQALA_KUBRA]
    ab, qb = added[Rule.MADD_AARED], added[Rule.QALQALA_KUBRA]
    assert aa.values["joint_best"] == "len_4" and ab.values["joint_best"] == "len_4"
    assert qa.values["joint_best"] == "qalqala" and qb.values["joint_best"] == "full_vowel"
    assert qb.values["jp_full_vowel"] > 0.9 and ab.values["jp_len_4"] > 0.9
    # the madd ends at the shared closure boundary, so the added vowel does not lengthen it
    assert abs(aa.values["dur_bounded_s"] - ab.values["dur_bounded_s"]) <= 1 / FPS
    (b,) = ctx_a.boundaries.values()
    assert b.method == "closure_onset" and b.confidence > 0.5


def test_boundary_sits_at_the_closure():
    clean, ctx, _ = _features(CANON, CANON_FRAMES)
    (b,) = ctx.boundaries.values()
    jeem_start = (10 + sum(CANON_FRAMES[:11])) / FPS            # lead 10 frames + tokens before ج
    assert b.t_s == pytest.approx(jeem_start, abs=0.03)


def test_truncated_ending_is_flagged_before_scoring():
    clean, ctx_ok, _ = _features(CANON, CANON_FRAMES)
    assert TRUNCATED_END not in ctx_ok.flags and clean[Rule.QALQALA_KUBRA].usable
    cut, ctx_cut, _ = _features(CANON[:-2], CANON_FRAMES[:-2], trail=2)    # audio stops after the madd
    assert TRUNCATED_END in ctx_cut.flags
    assert TRUNCATED_END in cut[Rule.QALQALA_KUBRA].quality_flags and not cut[Rule.MADD_AARED].usable


def test_quality_flags_do_not_fire_on_clean_audio():
    clean, ctx, _ = _features(CANON, CANON_FRAMES)
    assert all(r.usable for r in clean.values()), {k: r.quality_flags for k, r in clean.items()}


def test_select_passage_prefers_what_was_read():
    post = synthesize(CANON, CANON_FRAMES, vocab=make_vocab(CANON))
    cands = {(2, 2): CANON, (2, 2, "short"): CANON[:-4], (1, 2): "ذَاتِ" + CANON}
    best = select_passage(post.phonemes, post.vocab, cands)
    assert best[0].key == (2, 2)


def test_detect_and_assign_pauses():
    sig = SpeakerSignal(voice(180.0, [(0.2, False), (0.6, True), (0.45, False), (0.6, True), (0.2, False)]))
    pauses = detect_pauses(sig)
    assert len(pauses) == 1 and pauses[0][0] == pytest.approx(0.8, abs=0.05)
    assert assign_pauses(pauses, {3: 0.82, 4: 1.5, 5: 1.9}) == (3,)


def test_padding_is_click_free_and_offset_correct():
    w = voice(200.0, [(0.5, True)])
    p, off = pad_clip(w)
    k = int(round(off * SR))
    assert len(p) == len(w) + 2 * int(0.4 * SR) - 2 * int(0.01 * SR)
    assert np.allclose(p[k + 200:k + 400], w[200:400] - w.mean(), atol=1e-6)
    assert np.abs(np.diff(p)).max() < 0.2


def test_tempo_flag_only_when_nothing_is_known():
    no_prior, _, _ = _features(CANON, CANON_FRAMES, session_prior=None)
    assert "tempo_prior_only" in no_prior[Rule.MADD_AARED].quality_flags


def test_closure_not_confused_with_trailing_silence():
    clean, ctx, _ = _features(CANON, CANON_FRAMES, trail=30)        # 1.2 s of silence after the qalqala
    (b,) = ctx.boundaries.values()
    assert b.t_s == pytest.approx((10 + sum(CANON_FRAMES[:11])) / FPS, abs=0.03)     # closure starts the ج


def test_runner_core_on_one_word_clip():
    """process_clip() (passage choice -> features) on a one-word synthetic clip with a wrong second candidate."""
    from tajweed_eval.runner.demo import DEMO_85_1
    from tajweed_eval.runner.stage2 import process_clip
    ref, layer, slots, groups = buruj()
    other = dataclasses.replace(layer, phonemes=CANON[:-4] + "ا")          # a wrong candidate
    post = synthesize(CANON, CANON_FRAMES, vocab=make_vocab(CANON + "ِ"))
    rows, clip = process_clip("synthetic", post, {(2, 2): (ref, layer), (1, 2): (ref, other)}, DEMO_85_1)
    assert (clip["first_word"], clip["last_word"]) == (2, 2) and clip["n_pauses"] == 0
    by = {r["rule"]: r for r in rows if not r.get("extended")}             # core rows (extended: test_v1)
    assert set(by) == {"madd_aared", "qalqala_kubra"} and by["qalqala_kubra"]["usable"]
    assert by["madd_aared"]["quality_flags"] == "tempo_prior_only"   # one word, no syllables, no prior: held back
