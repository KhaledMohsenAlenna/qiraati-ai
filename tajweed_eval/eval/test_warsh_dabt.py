"""The KFGQPC Warsh dabt mapping (qiraati/readings/warsh_azraq/dabt.py): golden words per rule, the source map back
to the verbatim text, the full-text coverage (pinned: a rule change must show up here, reviewed), the sign-off flag,
and the cross-check against Tanzil's Hafs text."""
import pytest

from qiraati.readings.warsh_azraq import dabt
from qiraati.readings.warsh_azraq import text as wt

HA, HB = "ٔ", "ٕ"
SF = "َّ"                                      # R8 writes shadda then fatha (Tanzil order)
GOLDEN = [  # verbatim KFGQPC Warsh -> Tanzil convention the core reads, rules that fire, meta (wasl_link kept)
    ("اِ۬لْحَمْدُ", "ٱلْحَمْدُ", {"R1"}, ((0, "wasl_link", "i"),)),            # 1:1, after the basmala's kasra
    ("اُ۬لْمُفْلِحُونَ", "ٱلْمُفْلِحُونَ", {"R1"}, ((0, "wasl_link", "u"),)),
    ("اِ۪سْتَوْقَدَ", "ٱسْتَوْقَدَ", {"R1"}, ((0, "wasl_link", "i"),)),
    ("اُ۟عْبُدُواْ", "ٱعْبُدُوا۟", {"R1b", "R3"}, ((0, "wasl_link", "u"),)),
    ("بِالْغَيْبِ", "بِٱلْغَيْبِ", {"R2"}, ()),
    ("وَبِالْيَوْمِ", "وَبِٱلْيَوْمِ", {"R2"}, ()),
    ("وَادْعُواْ", "وَٱدْعُوا۟", {"R2", "R3"}, ()),
    ("فَاتَّقُواْ", "فَٱتَّقُوا۟", {"R2", "R3"}, ()),
    ("فَانفَجَرَتْ", "فَٱنفَجَرَتْ", {"R2"}, ()),                                 # bare noon = hidden sakin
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
    ("صُمُّۢ", "صُمٌّۢ", {"R4c"}, ()),                                          # iqlab tanween as vowel + meem
    ("فِے", "فِى", {"R5"}, ()),
    ("شَےْءٖ", "شَىْءٍ", {"R5", "R4"}, ()),
    ("مُوس۪ىٰٓ", "مُوسَىٰٓ", {"R7"}, ((3, "taqlil_or_imala", ""),)),
    ("وَأَبْصٰ۪رِهِمُۥٓ", "وَأَبْصَٰرِهِمُۥٓ", {"R7"}, ((6, "taqlil_or_imala", ""),)),
    ("يُوَ۬اخِذُكُمُ", "يُوَ۬اخِذُكُمُ", {"R6"}, ()),                              # the core's TASHEEL mark already
    ("لِلهِ", "لِل" + SF + "هِ", {"R8"}, ()),                                  # the Name after a prefix
    ("وَلِلهِ", "وَلِل" + SF + "هِ", {"R8"}, ()),
    ("اَ۬لذِينَ", "ٱل" + SF + "ذِينَ", {"R1", "R8"}, ((0, "wasl_link", "a"),)),
    ("لِلذِينَ", "لِل" + SF + "ذِينَ", {"R8"}, ()),
    ("اَ۬لتِے", "ٱل" + SF + "تِى", {"R1", "R5", "R8"}, ((0, "wasl_link", "a"),)),
    ("مَنْ يَّقُولُ", "مَنْ يَّقُولُ", set(), ()),                                # core already reads idgham here
    ("قَدَ اَفْلَحَ", "قَدَ ا۟فْلَحَ", {"R10b"}, ((5, "naql", "a"),)),
    ("فَقَدُ ا۟وتِيَ", "فَقَدُ ا۟وتِيَ", {"R10a"}, ((7, "naql", "u"),)),
    ("وَإِذَ اٰتَيْنَا", "وَإِذَ اٰتَيْنَا", {"R10c"}, ((7, "naql_badal", "a"),)),
    ("فِے اِ۬لَارْضِ", "فِى ٱلَا۟رْضِ", {"R5", "R1", "R10d"}, ((4, "wasl_link", "i"), (7, "naql", "a"))),
    ("اَفْلَحَ", "أَفْلَحَ", {"R10s"}, ((0, "naql_ibtida", "a"),)),               # ayah start: the hamza is said
    ("جَآءَ اَجَلُهُمْ", "جَآءَ اَجَلُهُمْ", {"R11"}, ((6, "hamzatain", "a"),)),
    ("جَآءَ امْرُنَا", "جَآءَ امْرُنَا", {"R11"}, ((6, "hamzatain", ""),)),
    ("أَنۢبِي" + HA + "ْهُم", "أَنۢبِئْهُم", {"R12"}, ()),                     # ya + combining hamza -> ئ
    ("يَسْتَهْزِے" + HA + "ُ", "يَسْتَهْزِئُ", {"R12"}, ()),
    ("اَ۬لنَّبِيٓـِ" + HB + "ۧنَ", "ٱلنَّبِيٓـِ" + HA + "ۧنَ", {"R1", "R12"}, ((0, "wasl_link", "a"),)),
]
COVERAGE = {"R1": 10709, "R10a": 102, "R10b": 1593, "R10c": 173, "R10d": 1282, "R10s": 332, "R11": 47, "R12": 666,
            "R1b": 147, "R2": 2734, "R3": 3714, "R3b": 356, "R4": 6666, "R4b": 3164, "R4c": 233, "R5": 2969,
            "R6": 34, "R7": 1877, "R8": 1685}


@pytest.mark.parametrize("src,want,rules,meta", GOLDEN, ids=[g[1] for g in GOLDEN])
def test_golden_words(src, want, rules, meta):
    n = dabt.normalise(src)
    assert n.text == want and set(n.hits) == rules and n.meta == meta


def test_article_naql_hint_keeps_the_badal_alif():
    """الَاخِرة (hamza + madd alif in Hafs) vs الَامَٰنَٰت (hamza alone): the text cannot tell them apart; the hint
    from sites/warsh_sites.json can."""
    assert dabt.normalise("وَبِالَاخِرَةِ").text == "وَبِٱلَا۟خِرَةِ"
    n = dabt.normalise("وَبِالَاخِرَةِ", {0: "naql_badal"})
    assert n.text == "وَبِٱلَاخِرَةِ" and n.meta == ((7, "naql_badal", "a"),)
    assert wt.normalised(2, 3).text.endswith("وَبِٱلَاخِرَةِ هُمْ يُوقِنُونَ")             # 2:3 uses the hint


def test_whole_text_coverage_is_pinned_and_every_ayah_maps_back():
    from tajweed_eval.text import tokenize
    total = {}
    for s, a in wt.ayat():
        raw = wt.aya_text(s, a)
        n = wt.normalised(s, a)
        assert len(n.src) == len(n.text) and all(0 <= i < len(raw) for i in n.src)
        assert len(n.text.split()) == len(raw.split())                                  # word indices do not move
        tokenize(n.text)
        for k, v in dabt.normalise(raw).hits.items():
            total[k] = total.get(k, 0) + v
    assert total == COVERAGE and not set(total) - set(dabt.RULES) - set(dabt.UNCLASSIFIED)


def test_not_signed_and_inspection_builder_stays_verbatim():
    assert dabt.SIGNED is False and wt.DABT_SIGNED is False
    ref = wt.build_warsh_reference(1, 1)
    assert ref.uthmani == wt.aya_text(1, 1) and "ٱ" not in ref.uthmani     # verbatim, not mapped


@pytest.mark.slow
def test_crosscheck_against_tanzil_hafs():
    """Word agreement with Tanzil's Hafs text for words with the same skeleton (scripts/warsh_dabt_crosscheck.py):
    54.5% verbatim, 79.4% mapped; the rest are reading differences, Tanzil-only marks, or spelling variants."""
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
    assert raw_same / pairs == pytest.approx(0.545, abs=0.001) and map_same / pairs >= 0.794
