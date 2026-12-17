"""Regression tests for the qdat_bench findings: iwad span at a stop (99:7), hypotheses found from the slot's own
sound when the mapped span misses it, slot-level truncation that spares trimmed silence, rule-level finite reject
thresholds, separate_madd judged against Hafs {4, 5}."""
import math

import numpy as np
import pytest

from tajweed_eval.features.hypotheses import anchored_edits, slot_edits
from tajweed_eval.rules import tag
from tajweed_eval.rules.types import Measure, Rule, Slot
from tajweed_eval.text import PhoneticLayer, Reference, build_reference


# ---------------------------------------------------------------- Stage 1: madd iwad at a stop

def _layer_like_quran_transcript(ref: Reference, first: int, last: int) -> PhoneticLayer:
    """Identity mapping, except what quran-transcript's MaddAlewad does at a stop: the tanween fath becomes
    fatha + alif (here 'َاا', two harakat) and the written carrier alif is deleted; small marks and spaces vanish."""
    a0, b0 = ref.tokens.word_char_spans[first][0], ref.tokens.word_char_spans[last][1]
    text = ref.uthmani[a0:b0]
    out, maps, pos = [], [], 0
    for i, ch in enumerate(text):
        if ch == "ً":
            ph = "َاا"
        elif ch in " ْۭ" or (ch == "ا" and i > 0 and ref.uthmani[i - 1] in "ًۭ"):
            ph = ""
        else:
            ph = ch
        maps.append((pos, pos + len(ph), not ph)); out.append(ph); pos += len(ph)
    return PhoneticLayer(first, last, text, a0, "".join(out), (), tuple(maps), ())


def test_iwad_slot_covers_the_tanween_and_maps_to_the_alif():
    ref = build_reference(99, 7, pause_after=(4,), phonetize=False)        # the golden "stop on khayra" case
    ref = Reference(ref.sura, ref.aya, ref.riwayah, ref.uthmani, ref.tokens, ref.pause_variants,
                    (_layer_like_quran_transcript(ref, 0, 4),))
    (s,) = [s for s in tag(ref, 0, 4) if s.rule == Rule.MADD_IWAD]
    a, b = ref.uthmani_span(s.units)
    assert "ً" in ref.uthmani[a:b]                 # their ELEWAD_MADD pivot is inside our slot
    sp = ref.phoneme_span(s.units)
    assert sp is not None and "اا" in ref.phonetic[0].phonemes[sp[0]:sp[1]]
    assert "len_2" in slot_edits(s, ref.phonetic[0].phonemes, sp)


# ---------------------------------------------------------------- Stage 2: letter-anchored hypotheses

def _slot(rule, measure):
    return Slot("t", rule, measure, 5, 109, 12, (0, 1), frozenset({True}), True, False, "")


def test_anchored_ikhfa_when_the_mapped_span_misses_the_nasal():
    ph = "ءَںںتَ"
    s = _slot(Rule.IKHFA, Measure.IDENTITY)
    assert slot_edits(s, ph, (4, 6)) == {}                     # a span that landed on تَ
    e = anchored_edits(s, ph, (0, len(ph)), "ن")
    assert set(e) == {"ikhfa", "izhar"} and e["ikhfa"][:2] == (2, 4)


def test_anchored_tashdeed_needs_its_own_letter_doubled():
    ph = "عَللَاامُ"
    s = _slot(Rule.TASHDEED, Measure.DURATION)
    assert slot_edits(s, ph, (2, 3)) == {}                     # span holding a single ل
    e = anchored_edits(s, ph, (0, len(ph)), "ل")
    assert set(e) == {"doubled", "single"} and e["doubled"][:2] == (2, 4)
    assert anchored_edits(s, "عَلَاامُ", (0, 8), "ل") == {}    # not doubled anywhere: still no hypothesis


def test_span_report_marks_status():
    from tajweed_eval.runner.demo import build_85_1
    from tajweed_eval.runner.stage1 import span_report
    rep = span_report(build_85_1(), 0, 2)
    assert (rep.status == "ok").all() and rep.char_maps.str.len().gt(0).all()


# ---------------------------------------------------------------- Stage 2: truncation at the slot level

def _run(post):
    from tajweed_eval.runner.demo import DEMO_85_1
    from tajweed_eval.runner.stage2 import candidate_layers, process_clip
    rows, clip = process_clip("x", post, candidate_layers(DEMO_85_1), DEMO_85_1)
    return {r["rule"]: r for r in rows}, clip


def test_trimmed_trailing_silence_is_not_truncation():
    from tajweed_eval.runner.demo import read
    rows, clip = _run(read(4))                       # speech decays right at the end of the original audio
    assert "truncated_end" not in clip["clip_flags"]
    assert rows["madd_aared"]["usable"] and rows["qalqala_kubra"]["usable"]


def test_cut_mid_madd_flags_only_the_slots_it_reaches():
    from tajweed_eval.acoustic.synth import synthesize
    from tajweed_eval.runner.demo import VOCAB, _frames, said
    t = said(truncated=True)                         # audio stops inside the madd, before ج
    rows, clip = _run(synthesize(t, _frames(t), vocab=VOCAB, trail=2))
    assert "truncated_end" in clip["clip_flags"]
    assert "truncated_end" in rows["madd_aared"]["quality_flags"]
    assert "truncated_end" not in rows["madd_muttasil"]["quality_flags"]      # earlier slots stay judgeable


# ---------------------------------------------------------------- Stage 3: thresholds and truth

def test_small_rule_pool_rejects_above_its_max_instead_of_never():
    from tajweed_eval.judge import MondrianConformal
    keys = [{"rule": "qalqala_kubra", "tier": "-", "family": "qalqala"}] * 98
    cal = MondrianConformal(0.01, 0.10, alpha_cap=0.02).fit(np.linspace(0, .5, 98), np.zeros(98), keys)
    th = cal.thresholds(keys[0])
    assert th.t_reject == pytest.approx(0.5) and th.level_reject.endswith("(max)")
    assert th.alpha_eff == pytest.approx(1 / 99)              # the FR bound it gives, reported, not hidden
    strict = MondrianConformal(0.01, 0.10, alpha_cap=0.01).fit(np.linspace(0, .5, 98), np.zeros(98), keys)
    assert math.isinf(strict.thresholds(keys[0]).t_reject)
    tiny = MondrianConformal(0.01, 0.10, alpha_cap=0.02).fit(np.linspace(0, .5, 30), np.zeros(30), keys[:30])
    assert math.isinf(tiny.thresholds(keys[0]).t_reject)      # 1/31 > 2%: no threshold rather than a loose one


def test_children_never_get_the_max_relaxation():
    from tajweed_eval.judge import MondrianConformal, ShiftRadius
    keys = [{"rule": "qalqala_kubra", "tier": "-", "family": "qalqala"}] * 98
    cal = MondrianConformal(0.01, 0.10, alpha_cap=0.02).fit(np.linspace(0, .5, 98), np.zeros(98), keys)
    assert math.isinf(cal.thresholds(keys[0], ShiftRadius(0.2, 0.2, 50, 9, "chi2")).t_reject)


def test_separate_madd_truth_follows_the_reading_detected():
    """A munfasil read in wasl is correct at 4 or 5; read with a stop at the pause mark it is a natural madd at a
    stop, correct at 2. The label's meaning depends on the slot Stage 2 actually found."""
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, QDAT_TRUTH, is_correct
    spec = QDAT_TRUTH["separate_madd"]
    wasl, stop = {"allowed": "[4, 5]"}, {"allowed": "[2]"}
    assert [is_correct(spec, y, wasl) for y in (2, 4, 5, 6)] == [False, True, True, False]
    assert [is_correct(spec, y, stop) for y in (2, 4)] == [True, False]
    assert QDAT_CONFIG.duration_target["*"] == "allowed"


@pytest.fixture(scope="module")
def sim_compare():
    import dataclasses
    from tajweed_eval.eval.cv import cross_validate, report
    from tajweed_eval.eval.simulate import simulate_qdat_like
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, labelled_rows
    long, clips, meta = simulate_qdat_like(seed=5)
    rows = labelled_rows(long, clips, meta)
    old = dataclasses.replace(QDAT_CONFIG, alpha_cap=QDAT_CONFIG.alpha, score_mode="final", borrow_family=True)
    out = {}
    for name, cfg in (("old", old), ("new", QDAT_CONFIG)):
        rep = report(cross_validate(rows, 5, 2, cfg, progress=False))
        out[name] = rep[rep.band == "all"].set_index("label")
    return out


def test_rule_level_thresholds_fix_pooled_false_rejects_and_zero_catch(sim_compare):
    old, new = sim_compare["old"], sim_compare["new"]
    assert old.FR["madd_aared_len"] > 0.02 and new.FR["madd_aared_len"] < old.FR["madd_aared_len"]
    assert old.caught["qalqalah"] == 0 and new.caught["qalqalah"] > 0.266
    assert new.FR["ALL"] <= 0.012


def test_a_decaying_qalqala_burst_is_not_a_cut():
    """closure silence, burst at -8 dB, decay to -20 dB at the end: loud enough, but decayed from its peak."""
    from types import SimpleNamespace
    from tajweed_eval.features.quality import end_is_loud
    env = np.r_[np.full(200, -14.0), np.full(40, -54.0), np.full(3, -8.0), np.linspace(-9, -20, 22)]
    sig = SimpleNamespace(env2ms=env, voiced_db=-14.0)
    assert not end_is_loud(sig, len(env) * 0.002)
    flat = SimpleNamespace(env2ms=np.r_[np.full(200, -14.0), np.full(60, -13.0)], voiced_db=-14.0)
    assert end_is_loud(flat, 260 * 0.002)                      # still at speech level and not decaying: a cut


def test_qdat_speakers_come_from_the_original_reader_ids():
    # qdat_bench's own original_id is '<reader>_<take>' (rows 0-1 of the real table: 95dae92b -> s0_1, 5851eb12 -> s1_8)
    import pandas as pd
    from tajweed_eval.runner.stage2 import qdat_speakers, reader_ids, with_readers
    meta = pd.DataFrame({"id": ["95dae92b", "5851eb12", "c", "d"], "original_id": ["s0_1", "s1_8", "s0_10", "zz"]})
    assert qdat_speakers(meta).tolist() == ["s0", "s1", "s0", "clip:d"]
    assert reader_ids(meta)[1] == "original_id (1 of 4 unparsed: clip ids)"
    assert reader_ids(meta.iloc[:3])[1] == "original_id"
    assert reader_ids(meta.drop(columns="original_id"))[1].startswith("clip_id")
    old = meta.iloc[:3].assign(speaker=meta.id.iloc[:3])          # a Stage 2 table written by <= 0.6.1
    assert with_readers(old).speaker.tolist() == ["s0", "s1", "s0"]
    assert with_readers(with_readers(old)).equals(with_readers(old))


def test_recitation_profile_decides_whether_qasr_is_an_error():
    import pandas as pd
    from tajweed_eval.runner.stage3 import QDAT_TRUTH, apply_profile, is_correct
    rows = pd.DataFrame({"rule": ["madd_monfasel", "madd_tabii", "madd_aared"], "at_pause": [False, False, True],
                         "allowed": ["[]"] * 3, "expected": ["null"] * 3})
    sh, ty = apply_profile(rows, "hafs_shatibiyyah"), apply_profile(rows, "hafs_tayyibah")
    spec = QDAT_TRUTH["separate_madd"]
    assert not is_correct(spec, 2, sh.iloc[0]) and is_correct(spec, 2, ty.iloc[0])
    assert not is_correct(spec, 3, ty.iloc[0])                    # 3 harakat is wrong in both
    assert sh.allowed.iloc[1] == ty.allowed.iloc[1] == "[2]" and sh.allowed.iloc[2] == "[2, 4, 6]"
