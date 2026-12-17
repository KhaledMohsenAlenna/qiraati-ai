"""0.5: strict fail-closed spans, recitation profiles, local tempo + plausibility gate, ordinal madd scoring,
evidence-based truncation, the speaker-level child tier, the 10% clip false-alarm target."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tajweed_eval.features.hypotheses import slot_edits
from tajweed_eval.rules.types import Measure, Rule, Slot


def _slot(rule, measure, note=""):
    return Slot("t", rule, measure, 1, 1, 0, (0, 1), frozenset({True}), True, False, note)


# ---------------------------------------------------------------- strict spans

@pytest.mark.parametrize("rule,measure,ph,span", [
    (Rule.MADD_TABII, Measure.DURATION, "عَلَاامُ", (2, 4)),        # the shifted dagger alif: 'لَ' holds no madd
    (Rule.IKHFA, Measure.IDENTITY, "كَءَںںںت", (0, 3)),             # 'كَء' instead of 'ںںں'
    (Rule.QALQALA_KUBRA, Measure.SIFA, "بڇ", (0, 1)),              # echo one past the span: no longer tolerated
])
def test_a_sound_outside_the_span_is_a_mismatch(rule, measure, ph, span):
    assert slot_edits(_slot(rule, measure), ph, span) == {}


def test_tashdeed_needs_its_own_letter_doubled():
    s = _slot(Rule.TASHDEED, Measure.DURATION)
    assert slot_edits(s, "تَعَللَ", (2, 6), letter="ل")["doubled"][:2] == (4, 6)
    assert slot_edits(s, "تَععَ", (0, 4), letter="ل") == {}          # a doubled 'ع' is not this slot's sound


def test_only_the_names_madd_may_look_past_its_span():
    ph = "للَااهُ"
    assert slot_edits(_slot(Rule.MADD_TABII, Measure.DURATION, "lafz al-jalalah: unwritten alif"), ph, (0, 3))
    assert slot_edits(_slot(Rule.MADD_TABII, Measure.DURATION), ph, (0, 3)) == {}


def test_mismatch_is_not_judged_with_a_reason():
    from tajweed_eval.eval.test_stage2_acoustic import CANON, CANON_FRAMES, buruj
    from tajweed_eval.acoustic.synth import make_vocab, synthesize
    from tajweed_eval.features import extract_features
    from tajweed_eval.judge.gating import gate_reason
    import dataclasses
    ref, layer, slots, groups = buruj()
    w = layer.text.index("و")
    maps = list(layer.mappings); s0, e0, d = maps[w]; maps[w] = (s0 - 3, s0 - 1, d)    # map the madd onto 'رُ'
    bad = dataclasses.replace(layer, mappings=tuple(maps))
    post = synthesize(CANON, CANON_FRAMES, vocab=make_vocab(CANON + "ِ"))
    recs, _ = extract_features(ref, bad, slots, groups, post)
    madd = next(r for r, s in zip(recs, slots) if s.rule.value.startswith("madd"))
    assert "reference_mismatch" in madd.quality_flags
    assert gate_reason(",".join(madd.quality_flags), "duration") == "reference_mismatch"


# ---------------------------------------------------------------- tempo

def _fake_alignment(frames_per_syllable):
    toks, on = [], []
    t = 0
    for i, f in enumerate(frames_per_syllable):
        toks += ["د" if i % 2 else "ب", "َ"]; on += [t, t + f // 2]; t += f
    toks.append("ت"); on.append(t)
    return SimpleNamespace(tokens="".join(toks), onset=lambda k: on[k], fps=25)


def test_local_tempo_follows_the_reader_and_shrinks_to_the_clip():
    from tajweed_eval.acoustic.tempo import Tempo, light_syllable_intervals, local_unit
    al = _fake_alignment([4] * 8 + [8] * 8)                      # 0.16 s syllables, then 0.32 s
    clip = Tempo(float(np.median(light_syllable_intervals(al))), 1, 0.8, 16)
    fast, slow = local_unit(al, 0.5, clip), local_unit(al, 3.5, clip)
    assert fast < clip.unit_s < slow and 0.16 < fast and slow < 0.32          # shrunk, not raw
    assert local_unit(al, 3.5, Tempo(0.2, 2, 0.5, 4)) == 0.2                  # no tier-1 syllables: clip unit


def test_implausible_tempo_blocks_durations_only():
    from tajweed_eval.acoustic.tempo import plausible
    from tajweed_eval.judge.gating import gate_reason
    assert not plausible(0.08) and plausible(0.2) and not plausible(0.6)
    assert gate_reason("tempo_implausible", "duration") == "tempo_implausible"
    assert gate_reason("tempo_implausible", "sifa") == ""


# ---------------------------------------------------------------- truncation evidence

def _env_case(end_after_burst_s, burst=True):
    """closure silence from 0.0 s, burst at 0.10 s (or none), audio ending end_after_burst_s after it."""
    n_end = int((0.10 + end_after_burst_s) / 0.002)
    env = np.full(n_end, -54.0)
    if burst:
        env[50:] = np.linspace(-8, -20, n_end - 50)
    sig = SimpleNamespace(env2ms=env, voiced_db=-14.0)
    post = SimpleNamespace(orig_end_s=n_end * 0.002)
    al = SimpleNamespace(onset=lambda k: 0, fps=25, tokens="بڇ")
    return post, al, sig


def test_qalqala_is_judgeable_once_burst_plus_30ms_is_in_the_audio():
    from tajweed_eval.features.quality import qalqala_evidence
    assert qalqala_evidence(*_env_case(0.05), echo_token=1)
    assert not qalqala_evidence(*_env_case(0.01), echo_token=1)
    assert not qalqala_evidence(*_env_case(0.05, burst=False), echo_token=1)


def test_a_duration_is_complete_once_the_next_sound_starts():
    from tajweed_eval.features.quality import duration_evidence
    al = SimpleNamespace(onset=lambda k: {5: 40, 6: 49}.get(k), fps=25, tokens="x" * 7)
    post = SimpleNamespace(orig_end_s=2.0)
    assert duration_evidence(post, al, 5) and not duration_evidence(post, al, 6) and not duration_evidence(post, al, 7)


# ---------------------------------------------------------------- ordinal madd

def test_ordinal_length_posterior_and_features():
    from tajweed_eval.judge.scorers import feature_vector, ordinal_lengths
    row = {"rule": "madd_monfasel", "allowed": "[4, 5]", "expected": "4"}
    assert int(np.argmax(ordinal_lengths(row, 3.0, False))) + 1 == 3
    out = lambda r: feature_vector({**row, "ratio_voiced_local": r}, "madd", "allowed")
    assert out(2.0)["logit_ord_out"] > out(3.2)["logit_ord_out"] > out(4.3)["logit_ord_out"]
    assert out(4.3)["ord_dist"] < out(3.2)["ord_dist"] < out(2.0)["ord_dist"]


# ---------------------------------------------------------------- child tier

@pytest.fixture(scope="module")
def judged():
    from tajweed_eval.eval.simulate import simulate_qdat_like
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, labelled_rows
    rows = labelled_rows(*simulate_qdat_like(seed=1))
    j = Judge(QDAT_CONFIG).fit(rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())
    return rows, j, j.predict(rows)


def test_child_tier_is_speaker_level_and_counts_children_without_errors(judged):
    rows, j, p = judged
    assert j.child_tier["n_speakers"] == 9 and j.child_tier["k"] == 1 and j.child_tier["bound"] == pytest.approx(0.1)
    kids = p[p.band == "child"]
    tier = kids.reason == "child tier"
    assert tier.any() and (kids.verdict_raw[tier] == "accept").all() and (kids.child_bound[tier] == 0.1).all()
    assert set(kids.verdict[tier]) <= {"accept", "suppressed"}     # attribution may still suppress, as for adults
    assert not (kids.verdict == "reject").any()                  # never a graded child reject


def test_child_tier_switches_off_below_its_minimum_speaker_count(judged):
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.stage3 import QDAT_CONFIG
    rows, _, _ = judged
    kid_spk = sorted(rows[rows.age < 12].speaker.unique())
    fewer = rows[~rows.speaker.isin(kid_spk[:2])]                # 7 children: floor(0.1 * 8) = 0
    j = Judge(QDAT_CONFIG).fit(fewer, ~fewer.correct.to_numpy(), fewer.speaker.to_numpy())
    assert j.child_tier["k"] == 0 and math.isinf(j.child_tier["tau"])
    assert not (j.predict(fewer).reason == "child tier").any()


def test_child_tier_survives_export(judged, tmp_path):
    from tajweed_eval.judge import Judge
    rows, j, p = judged
    j.save(tmp_path / "j.json")
    q = Judge.load(tmp_path / "j.json").predict(rows)
    assert (q.verdict == p.verdict).all() and (q.reason == p.reason).all()


def test_api_reports_the_per_speaker_guarantee(judged):
    from types import SimpleNamespace
    from tajweed_eval.api import to_api
    rows, j, p = judged
    kid = p[(p.band == "child") & (p.reason == "child tier") & (p.verdict == "accept")].iloc[[0]]
    a = to_api(SimpleNamespace(verdicts=kid, clip={}, passage="5:109", profile="hafs_shatibiyya", notes=[]))
    g = a["items"][0]["guarantee"]
    assert a["items"][0]["decision"] == "correct" and g == {"max_false_pass": 0.1, "unit": "per child speaker"}


def test_clip_false_alarm_target_is_ten_percent():
    from tajweed_eval.eval.regression import BASELINES
    assert next(b for b in BASELINES if b[0] == "clip_false_alarm")[3] == 0.10


def test_assess_warns_when_the_judge_was_calibrated_under_other_rules():
    import tajweed_eval
    from tajweed_eval.runner.demo import DEMO_85_1, demo_judge, read
    j = demo_judge(); j.info["rules_version"] = "000000000000"
    a = tajweed_eval.assess(read(4).wave, DEMO_85_1, judge=j, posteriors=read(4), age=40)
    assert any("recalibrate" in n for n in a.notes)
