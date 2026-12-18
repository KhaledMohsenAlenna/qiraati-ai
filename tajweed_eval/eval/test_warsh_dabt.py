"""2c: the KFGQPC Warsh dabt mapping (qiraati/readings/warsh_azraq/dabt.py). Golden words per rule, the source map
back to the verbatim text, the full-corpus coverage (pinned: a rule change must show up here, reviewed), and the
switch: the mapping exists but nothing uses it until the reviewer signs DABT.md."""
import pytest

from qiraati.readings.warsh_azraq import dabt
from qiraati.readings.warsh_azraq import text as wt

GOLDEN = [  # verbatim KFGQPC Warsh -> Tanzil convention the core reads, rules that fire, meta
    ("اِ۬لْحَمْدُ", "ٱلْحَمْدُ", {"R1"}, ((0, "wasl_link", "i"),)),            # 1:1, after the basmala's kasra
    ("اُ۬لْمُفْلِحُونَ", "ٱلْمُفْلِحُونَ", {"R1"}, ((0, "wasl_link", "u"),)),
    ("اِ۪سْتَوْقَدَ", "ٱسْتَوْقَدَ", {"R1"}, ((0, "wasl_link", "i"),)),
    ("اُ۟عْبُدُواْ", "ٱعْبُدُوا۟", {"R1b", "R3"}, ((0, "wasl_link", "u"),)),
    ("بِالْغَيْبِ", "بِٱلْغَيْبِ", {"R2"}, ()),
    ("وَبِالْيَوْمِ", "وَبِٱلْيَوْمِ", {"R2"}, ()),
    ("وَادْعُواْ", "وَٱدْعُوا۟", {"R2", "R3"}, ()),
    ("فَاتَّقُواْ", "فَٱتَّقُوا۟", {"R2", "R3"}, ()),
    ("لَا", "لَا", set(), ()),                                                  # a madd alif after a prefix stays
    ("كَفَرُواْ", "كَفَرُوا۟", {"R3"}, ()),
    ("مِاْئَةَ", "مِا۟ئَةَ", {"R3"}, ()),
    ("أُوْلَٰٓئِكَ", "أُو۟لَٰٓئِكَ", {"R3b"}, ()),
    ("قَدِيرٞ", "قَدِيرٌ", {"R4"}, ()),
    ("بِسُورَةٖ", "بِسُورَةٍ", {"R4"}, ()),
    ("مَرَضاٗ", "مَرَضًا", {"R4", "R4b"}, ()),
    ("هُدىٗ", "هُدًى", {"R4", "R4b"}, ()),
    ("رَغَداً", "رَغَدًا", {"R4b"}, ()),
    ("سَمِيعاَۢ", "سَمِيعًۢا", {"R4b"}, ()),
    ("فِے", "فِى", {"R5"}, ()),
    ("شَےْءٖ", "شَىْءٍ", {"R5", "R4"}, ()),
    ("مُوس۪ىٰٓ", "مُوسَىٰٓ", {"R7"}, ((3, "taqlil_or_imala", ""),)),
    ("وَأَبْصٰ۪رِهِمُۥٓ", "وَأَبْصَٰرِهِمُۥٓ", {"R7"}, ((6, "taqlil_or_imala", ""),)),
    ("يُوَ۬اخِذُكُمُ", "يُوَ۬اخِذُكُمُ", {"R6"}, ()),                              # the core's TASHEEL mark already
    ("اَفْلَحَ", "اَفْلَحَ", {"U2_vowel_only_initial_alif"}, ((0, "naql_site?", "a"),)),   # left for the reviewer
]
KNOWN_GAPS = [  # documented in DABT.md; these assert today's behaviour so adding R8 / R9 shows up as a test change
    ("لِلهِ", "lafz al-jalala after a prefix without shadda (Tanzil: لِلَّهِ)"),
    ("مَنْ يَّقُولُ", "idgham written with sukun on noon + shadda (Tanzil: مَن يَقُولُ); core reads the sukun as izhar"),
]
COVERAGE = {"R1": 10709, "R1b": 147, "R2": 2653, "R3": 3714, "R3b": 220, "R4": 6666, "R4b": 3168, "R5": 2996,
            "R6": 34, "R7": 1877, "U1_bare_zero_initial_alif": 119, "U2_vowel_only_initial_alif": 1906,
            "U3_dagger_initial_alif": 177}


@pytest.mark.parametrize("src,want,rules,meta", GOLDEN, ids=[g[1] for g in GOLDEN])
def test_golden_words(src, want, rules, meta):
    n = dabt.normalise(src)
    assert n.text == want and set(n.hits) == rules and n.meta == meta


@pytest.mark.parametrize("src,why", KNOWN_GAPS, ids=[g[0] for g in KNOWN_GAPS])
def test_known_gaps_are_left_unchanged(src, why):
    assert dabt.normalise(src).text == src, why


def test_whole_text_coverage_is_pinned_and_every_ayah_maps_back():
    from tajweed_eval.text import tokenize
    total = {}
    for s, a in wt.ayat():
        raw = wt.aya_text(s, a)
        n = dabt.normalise(raw)
        assert len(n.src) == len(n.text) and len(set(n.src)) == len(n.src)            # each source char used once
        assert all(0 <= i < len(raw) for i in n.src)
        assert n.text.split().__len__() == raw.split().__len__()                         # word indices do not move
        for c, i in zip(n.text, n.src):                                                   # unchanged chars map home
            if c == raw[i]:
                continue
            assert c in ("ٱ", "۟", "ً", "ٌ", "ٍ", "ى", "َ"), (s, a, c)
        tokenize(n.text)
        for k, v in n.hits.items():
            total[k] = total.get(k, 0) + v
    assert total == COVERAGE


def test_switched_off_until_signed():
    assert dabt.ENABLED is False and wt.DABT_SIGNED is False
    ref = wt.build_warsh_reference(1, 1)
    assert ref.uthmani == wt.aya_text(1, 1) and "ٱ" not in ref.uthmani     # verbatim, not normalised


@pytest.mark.slow
def test_crosscheck_against_tanzil_hafs():
    """Word agreement with Tanzil's Hafs text for words with the same skeleton (scripts/warsh_dabt_crosscheck.py):
    54.5% verbatim, 76.4% after the mapping; the rest are reading differences, Tanzil-only marks, or the known gaps."""
    pytest.importorskip("quran_transcript")
    import importlib.util
    import sys
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "warsh_dabt_crosscheck.py"
    spec = importlib.util.spec_from_file_location("warsh_dabt_crosscheck", path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    hafs = mod.hafs_suras()
    raw_same, pairs, _, _ = mod.compare(hafs, mod.warsh_suras(False))
    map_same, pairs2, _, _ = mod.compare(hafs, mod.warsh_suras(True))
    assert pairs == pairs2 == 77085
    assert raw_same / pairs == pytest.approx(0.545, abs=0.001) and map_same / pairs >= 0.764
