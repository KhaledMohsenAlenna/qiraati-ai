"""Self-auditing guards: mapping drift, zero leakage and determinism of the CV, the Stage 2 -> 3 consistency check,
and the API contract (decisions, child policy, re-record routing)."""
import numpy as np
import pandas as pd
import pytest

from tajweed_eval.text.mapping_check import check_mappings


# ---------------------------------------------------------------- mapping drift guard

@pytest.fixture(scope="module")
def layer():
    from tajweed_eval.runner.demo import build_85_1
    return next(l for l in build_85_1().phonetic if l.first_word == 0)


@pytest.mark.parametrize("shift", [-4, -2, 2, 3])
def test_constant_drift_is_found_and_repaired(layer, shift):
    start = layer.text.index("ذ")
    bad = tuple((s + shift, e + shift, d) if i >= start else (s, e, d) for i, (s, e, d) in enumerate(layer.mappings))
    fixed, rep = check_mappings(layer.text, layer.phonemes, bad)
    assert rep.repaired and rep.mismatches_after == 0 and fixed == layer.mappings
    assert rep.method in ("lengths", "offsets", "lengths+offsets")


def test_clean_mappings_are_untouched(layer):
    fixed, rep = check_mappings(layer.text, layer.phonemes, layer.mappings)
    assert fixed == layer.mappings and not rep.repaired and rep.mismatches_before == 0


def test_unexplainable_mappings_are_reported_not_patched(layer, caplog):
    rng = np.random.default_rng(0)
    junk = tuple((int(s), int(s) + 1, False) for s in rng.integers(0, len(layer.phonemes) - 1, len(layer.mappings)))
    with caplog.at_level("ERROR", logger="tajweed_eval.mapping"):
        fixed, rep = check_mappings(layer.text, layer.phonemes, junk)
    assert not rep.consistent and not rep.repaired and fixed == junk and "inconsistent" in caplog.text
    assert rep.residual and len(rep.residual[0]) == 4            # which anchors, where, and the phonemes around them


def test_spans_hold_their_phonetic_targets_after_repair(layer):
    """ikhfa/tashdeed/madd/qalqala spans must contain their own sound: here, the drifted layer is repaired at build
    time and span_report shows every slot 'ok' (no fallback)."""
    from tajweed_eval.runner.demo import build_85_1
    from tajweed_eval.runner.stage1 import span_report
    from tajweed_eval.text import PhoneticLayer, Reference
    ref = build_85_1()
    start = layer.text.index("ذ")
    bad = tuple((s - 4, e - 4, d) if i >= start else (s, e, d) for i, (s, e, d) in enumerate(layer.mappings))
    fixed, _ = check_mappings(layer.text, layer.phonemes, bad)
    lay = PhoneticLayer(0, 2, layer.text, layer.char_offset, layer.phonemes, (), fixed, ())
    rep = span_report(Reference(ref.sura, ref.aya, ref.riwayah, ref.uthmani, ref.tokens, ref.pause_variants,
                                (lay,)), 0, 2)
    assert (rep.status == "ok").all()
    drifted = span_report(Reference(ref.sura, ref.aya, ref.riwayah, ref.uthmani, ref.tokens, ref.pause_variants,
                                    (PhoneticLayer(0, 2, layer.text, layer.char_offset, layer.phonemes, (), bad, ()),)),
                          0, 2)
    assert (drifted.status != "ok").any()            # without the guard the drift is visible as fallback/no-hyp


# ---------------------------------------------------------------- zero leakage, determinism

@pytest.fixture(scope="module")
def rows():
    from tajweed_eval.eval.simulate import simulate_qdat_like
    from tajweed_eval.runner.stage3 import labelled_rows
    return labelled_rows(*simulate_qdat_like(seed=7))


def test_no_speaker_is_in_its_own_training_fold_for_any_seed(rows, monkeypatch):
    from tajweed_eval.eval import cv
    from tajweed_eval.judge import Judge
    seen = []
    orig_fit, orig_pred = Judge.fit, Judge.predict

    def fit(self, r, *a, **k):
        seen.append({"train": set(r.speaker)}); return orig_fit(self, r, *a, **k)

    def pred(self, r, *a, **k):
        seen[-1]["test"] = set(r.speaker); return orig_pred(self, r, *a, **k)
    monkeypatch.setattr(Judge, "fit", fit); monkeypatch.setattr(Judge, "predict", pred)
    oof = cv.cross_validate(rows, k=5, seeds=10, config=None, progress=False)
    assert len(seen) == 50 and all(not (s["train"] & s["test"]) for s in seen)
    per_seed = oof.groupby("seed").slot_id.size()
    assert (per_seed == len(rows)).all()                          # every slot tested exactly once per seed
    assert oof.groupby(["seed", "speaker"]).fold.nunique().max() == 1


def test_cv_is_deterministic(rows):
    from tajweed_eval.eval.cv import cross_validate
    from tajweed_eval.runner.stage3 import QDAT_CONFIG
    a = cross_validate(rows, 5, 1, QDAT_CONFIG, progress=False)
    b = cross_validate(rows, 5, 1, QDAT_CONFIG, progress=False)
    assert (a.verdict == b.verdict).all() and np.allclose(a.score.fillna(-1), b.score.fillna(-1))


def test_feature_choice_is_made_inside_training_data(rows):
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.stage3 import QDAT_CONFIG
    tr = rows[rows.speaker < "spk080"]
    j = Judge(QDAT_CONFIG).fit(tr, ~tr.correct.to_numpy(), tr.speaker.to_numpy())
    assert j.info["feature_choice"]["madd"]["features"] in QDAT_CONFIG.features["madd"]
    assert j.info["n_rows"] == len(tr)


# ---------------------------------------------------------------- Stage 2 -> 3 consistency guard

def test_consistency_guard_reports_every_label_and_flags_a_drop(rows):
    from tajweed_eval.eval.consistency import consistency_report
    from tajweed_eval.eval.cv import cross_validate
    from tajweed_eval.runner.stage3 import QDAT_CONFIG
    oof = cross_validate(rows, 5, 1, QDAT_CONFIG, progress=False)
    rep = consistency_report(rows, oof, QDAT_CONFIG.duration_target)
    assert set(rep.label) == set(rows.label) and rep.fold_auc_sd.notna().all()
    assert "madd_tabii" in rep.set_index("label").labels_by_rule["separate_madd"]   # stop readers are visible
    broken = oof.copy(); m = broken.label == "qalqalah"
    broken.loc[m, "score"] = np.random.default_rng(0).uniform(size=m.sum())        # a scorer that lost the signal
    assert consistency_report(rows, broken, QDAT_CONFIG.duration_target).set_index("label").flag["qalqalah"]


# ---------------------------------------------------------------- API contract

@pytest.fixture(scope="module")
def judge():
    from tajweed_eval.runner.demo import demo_judge
    return demo_judge()


def test_api_adult_child_and_uncalibrated_rules(judge):
    import tajweed_eval
    from tajweed_eval.runner.demo import DEMO_85_1, read
    a = tajweed_eval.assess(read(6).wave, DEMO_85_1, judge=judge, posteriors=read(6), age=40).to_api()
    by = {i["rule"]: i for i in a["items"]}
    assert by["madd_aared"]["decision"] == "needs_correction" and by["madd_aared"]["graded"]
    assert by["madd_aared"]["guarantee"]["max_false_flag"] is not None
    assert by["madd_muttasil"]["decision"] == "uncertain" and by["madd_muttasil"]["reason_code"] == "rule_not_calibrated"
    assert a["timings_ms"]["total_ms"] > 0 and not a["rerecord_recommended"]
    c = tajweed_eval.assess(read(6).wave, DEMO_85_1, judge=judge, posteriors=read(6), age=8).to_api()
    ch = {i["rule"]: i for i in c["items"]}["madd_aared"]
    assert c["speaker_profile"] == "child" and ch["decision"] == "practice_hint" and not ch["graded"]
    assert ch["hint"] == "likely_needs_correction"


def test_api_recommends_rerecording_a_cut_clip(judge):
    import tajweed_eval
    from tajweed_eval.acoustic.synth import synthesize
    from tajweed_eval.runner.demo import DEMO_85_1, VOCAB, _frames, said
    t = said(truncated=True); post = synthesize(t, _frames(t), vocab=VOCAB, trail=2)
    a = tajweed_eval.assess(post.wave, DEMO_85_1, judge=judge, posteriors=post, age=40).to_api()
    assert a["rerecord_recommended"] and "audio_cut_off" in a["rerecord_reasons"]
    assert {i["decision"] for i in a["items"] if i["rule"] == "madd_aared"} == {"not_assessed"}


# ---------------------------------------------------------------- the real qdat drift, rebuilt from the Colab probe

QDAT_7_14 = [["ق", "َ", "اا", "ل", "ُ", "ۥۥ", "", ""], ["ل", "َ", "اا"], ["ع", "ِ", "ل", "", "م", "َ"],
             ["ل", "َ", "ن", "َ", "اااا", ""], ["ء", "ِ", "نننن", "", "َ", "ك", "َ"], ["ء", "َ", "ںںں", "ت", "َ"],
             ["ع", "َ", "لل", "", "َ", "", "اا", "م", "ُ"], ["", "ل", "", "غ", "ُ", "ي", "ُ", "ۥۥۥۥ", "بڇ", ""]]


def _qdat_chunk():
    from tajweed_eval.text import build_reference
    ref = build_reference(5, 109, pause_after=(6,), phonetize=False)
    a, b = ref.tokens.word_char_spans[7][0], ref.tokens.word_char_spans[14][1]
    flat = []
    for i, w in enumerate(QDAT_7_14):
        flat += w + ([""] if i < 7 else [])
    text = ref.uthmani[a:b]
    assert len(flat) == len(text)
    maps, pos = [], 0
    for ph in flat:
        maps.append((pos, pos + len(ph), not ph)); pos += len(ph)
    return ref, text, a, "".join(flat), tuple(maps)


def test_the_observed_qdat_displacement_is_rebuilt_exactly():
    """Colab probe, 5:109 words 7-14 (61 phonemes): ن of إِنَّكَ at 27-31 and ٱلْغُيُوبِ at 55-61 are right, while
    everything from ك of إِنَّكَ through عَلَّـٰمُ sits 4 early (ن of أَنتَ at 32-35, ل of عَلَّـٰمُ at 39-41)."""
    ref, text, a, ph, good = _qdat_chunk()
    assert len(ph) == 61 and good[text.index("ب")][:2] == (59, 61)
    k0, k1 = text.index("ك"), text.index("ٱ", text.index("ٰ"))
    bad = tuple((s - 4, e - 4, d) if k0 <= i < k1 else (s, e, d) for i, (s, e, d) in enumerate(good))
    assert bad[text.index("ن", k0)][:2] == (32, 35) and bad[text.index("ل", text.index("ع", k0 + 5))][:2] == (39, 41)
    fixed, rep = check_mappings(text, ph, bad)
    assert fixed == good and rep.method == "lengths" and rep.consistent and rep.mismatches_after == 0


def test_repaired_qdat_layer_gives_every_slot_its_own_sound():
    from tajweed_eval.runner.stage1 import span_report
    from tajweed_eval.text import PhoneticLayer, Reference
    ref, text, a, ph, good = _qdat_chunk()
    k0, k1 = text.index("ك"), text.index("ٱ", text.index("ٰ"))
    bad = tuple((s - 4, e - 4, d) if k0 <= i < k1 else (s, e, d) for i, (s, e, d) in enumerate(good))
    lay = lambda m: Reference(ref.sura, ref.aya, ref.riwayah, ref.uthmani, ref.tokens, ref.pause_variants,
                              (PhoneticLayer(7, 14, text, a, ph, (), m, ()),))
    drifted = span_report(lay(bad), 7, 14).set_index("rule")
    assert drifted.status["ikhfa"] != "ok"                                 # reproduces the Colab probe
    rep = span_report(lay(check_mappings(text, ph, bad)[0]), 7, 14)
    assert (rep.status == "ok").all(), rep[["word_text", "rule", "phonemes", "status"]].to_string()
