"""Run where quran-transcript is installed (Colab). Skipped here.
1. Every slot maps to a phoneme span in its chunk's phonetic layer.
2. Cross-check: quran_transcript's own tajweed tags (when its version exposes them) against ours, per rule family."""
import pytest

from tajweed_eval.eval.golden.expectations import CASES
from tajweed_eval.rules import tag
from tajweed_eval.rules.types import GHUNNA_RULES, MADD_RULES, QALQALA_RULES, Rule
from tajweed_eval.text import build_reference

qt = pytest.importorskip("quran_transcript")

THEIRS_TO_OURS = {   # their rule type name -> our rule family
    "NORMAL_MADD": "madd", "LAZIM_MADD": "madd", "ELEWAD_MADD": "madd", "MONFASEL_MADD": "madd",
    "MOTTASEL_MADD": "madd", "LEEN_MADD": "madd", "AARED_MADD": "madd",
    "IDGHAM_GONNAH_NOON": "ghunna", "IQLAB_NOON": "ghunna", "IKHFAA_NOON": "ghunna", "IDGHAM_MEEM": "ghunna",
    "IKHFAA_MEEM": "ghunna", "MOSHADAD_NOON": "ghunna", "MOSHADAD_MEEM": "ghunna", "QALQALAH": "qalqala",
}


def family(rule: Rule) -> str:
    return "madd" if rule in MADD_RULES else "ghunna" if rule in GHUNNA_RULES else "qalqala" if rule in QALQALA_RULES else "other"


@pytest.mark.parametrize("name", list(CASES))
def test_slots_map_to_phonemes(name):
    (sura, aya), (a, b), _ = CASES[name]
    r = build_reference(sura, aya, pause_after=tuple(p for p in (a - 1, b) if p >= 0), phonetize=True)
    unmapped = [s.id for s in tag(r, a, b) if r.phoneme_span(s.units) is None]
    assert not unmapped, unmapped


@pytest.mark.parametrize("name", list(CASES))
def test_cross_check_with_quran_transcript(name):
    (sura, aya), (a, b), _ = CASES[name]
    r = build_reference(sura, aya, pause_after=tuple(p for p in (a - 1, b) if p >= 0), phonetize=True)
    layer = next(l for l in r.phonetic if l.first_word == a and l.last_word == b)
    if not layer.tajweed_rules:
        pytest.skip("this quran_transcript version does not expose tajweed rules")
    ours = [(family(s.rule), r.uthmani_span(s.units)) for s in tag(r, a, b)]
    disagreements = []
    for name_t, u0, u1 in layer.tajweed_rules:
        fam = THEIRS_TO_OURS.get(name_t)
        if fam and not any(f == fam and s0 < u1 and u0 < s1 for f, (s0, s1) in ours):
            disagreements.append((name_t, r.uthmani[u0:u1]))
    assert not disagreements, f"theirs without ours: {disagreements}"


QDAT_CHUNK = {"qdat 5:109 w7-14": ((5, 109), (7, 14), None)}


@pytest.mark.parametrize("name", list(CASES) + list(QDAT_CHUNK))
def test_mappings_are_consistent_after_the_guard(name):
    """quran_transcript's char->phoneme positions, after check_mappings: no unexplained drift in any chunk."""
    (sura, aya), (a, b), _ = {**CASES, **QDAT_CHUNK}[name]
    r = build_reference(sura, aya, pause_after=tuple(p for p in (a - 1, b) if p >= 0), phonetize=True)
    for layer in r.phonetic:
        assert layer.mapping_report is None or layer.mapping_report.consistent, layer.mapping_report.summary


@pytest.mark.parametrize("name", list(CASES) + list(QDAT_CHUNK))
def test_slot_spans_hold_their_phonetic_targets(name):
    """Every slot's mapped span contains its own sound (ikhfa: ں, tashdeed: the doubled letter, madd: madd tokens,
    qalqala: the echo), so no slot needs the letter-anchored fallback. Fallback rate allowed: 0."""
    from tajweed_eval.runner.stage1 import span_report
    (sura, aya), (a, b), _ = {**CASES, **QDAT_CHUNK}[name]
    r = build_reference(sura, aya, pause_after=tuple(p for p in (a - 1, b) if p >= 0), phonetize=True)
    rep = span_report(r, a, b)
    bad = rep[rep.status != "ok"]
    assert bad.empty, bad[["word_text", "rule", "char_maps", "phonemes", "word_phonemes", "status"]].to_string()
