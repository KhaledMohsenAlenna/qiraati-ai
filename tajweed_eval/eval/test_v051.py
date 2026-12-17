"""0.5.1: leen madd written as a repeated glide (106:1, 2:4), heard-token ghunna features, tier-2 scale provenance."""
import numpy as np
import pandas as pd
import pytest

from tajweed_eval.features.hypotheses import slot_edits
from tajweed_eval.rules.types import Measure, Rule, Slot


def _leen():
    return Slot("t", Rule.MADD_LEEN, Measure.DURATION, 106, 1, 0, (0, 1), frozenset({2, 4, 6}), 4, True, "")


@pytest.mark.parametrize("ph,span", [("قُرَيييش", (4, 7)),     # 106:1 قُرَيْشٍ at a stop: ي:16-19 'ييي' in the run
                                     ("ءِلَيييك", (4, 7))])    # 2:4 إِلَيْكَ at a stop
def test_leen_madd_is_the_glide_repeated_length_minus_one_times(ph, span):
    e = slot_edits(_leen(), ph, span)
    assert list(e)[0] == "len_4" and e["len_4"][2] == "ييي"            # canonical: 4 harakat = 3 glides
    assert e["len_2"][2] == "ي" and e["len_6"][2] == "ييييي" and "len_1" not in e


def test_non_leen_madds_still_need_madd_tokens():
    s = Slot("t", Rule.MADD_TABII, Measure.DURATION, 1, 1, 0, (0, 1), frozenset({2}), 2, False, "")
    assert slot_edits(s, "ييي", (0, 3)) == {}


def test_heard_tokens_separate_ikhfa_from_izhar():
    from tajweed_eval.acoustic import Alignment
    from tajweed_eval.acoustic.synth import make_vocab, synthesize
    from tajweed_eval.features.extract import _heard
    ref = "ءَںںںتَ"
    vocab = make_vocab(ref + "ن")
    for said, frames, plain in (("ءَںںںتَ", [2, 3, 3, 3, 3, 2, 3], 0.0), ("ءَنتَ", [2, 3, 6, 2, 3], 1.0)):
        post = synthesize(said, frames, vocab=vocab)
        al = Alignment.fit(post.phonemes, ref, vocab, post.fps)
        h = _heard(post, al.hard_span(2, 4), "ں")
        assert h["heard_plain"] == plain
        assert (h["heard_nasal_n"] >= 2) == (plain == 0.0)


def test_tier2_rescale_uses_the_scale_each_row_was_computed_with():
    from tajweed_eval.judge.tempo_fit import apply_tier2_scale
    rows = pd.DataFrame({"tempo_tier": [2, 2], "tempo_conf": [.5, .5], "tempo_unit_s": [0.16, 0.16],
                         "ratio_voiced": [4.0, 4.0], "vowel_to_harakah": [1.6, 1.333]})
    out = apply_tier2_scale(rows, 1.333)
    assert out.ratio_voiced.iloc[0] == pytest.approx(4.0 * 1.6 / 1.333) and out.ratio_voiced.iloc[1] == pytest.approx(4.0)
    assert (out.vowel_to_harakah == 1.333).all()
