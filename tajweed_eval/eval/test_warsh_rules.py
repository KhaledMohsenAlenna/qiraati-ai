"""Warsh (al-Azraq) rules on the dabt-mapped KFGQPC text, in the explicit drill mode: golden slots per rule (Warsh
ayah numbers), the shared Hafs v1 rules on Warsh text, the raw-text refusal, and the judging status (every Warsh slot
is drill-only: tagged deterministically, never scored)."""
import unicodedata

import pytest

from qiraati.readings.warsh_azraq import rules_registry as RR
from qiraati.readings.warsh_azraq import text as wt
from tajweed_eval.rules import WARSH_AZRAQ, Rule
from tajweed_eval.rules.extended import tag_all

_CACHE = {}


def nfc(t: str) -> str:
    return unicodedata.normalize("NFC", t)              # mark order differs between typed words and the text


def tagged(s, a):
    if (s, a) not in _CACHE:
        ref = wt.build_warsh_drill_reference(s, a)
        _CACHE[(s, a)] = (ref, tag_all(ref, profile=WARSH_AZRAQ))
    return _CACHE[(s, a)]


def on(s, a, word, rule):
    """Slots of `rule` on the ayah's word whose text starts with `word`."""
    ref, slots = tagged(s, a)
    ks = [k for k, w in enumerate(ref.words) if nfc(w).startswith(nfc(word))]
    assert ks, f"{s}:{a}: no word {word!r} in {ref.words}"
    return [x for x in slots if x.word in ks and x.rule.value == rule]


def one(s, a, word, rule):
    got = on(s, a, word, rule)
    assert len(got) == 1, f"{s}:{a} {word} {rule}: {got}"
    return got[0]


def allowed(x):
    return set(x.allowed)


# --------------------------------------------------------------------------------------------- Warsh-only rules
def test_naql_across_words_into_the_article_and_at_ibtida():
    assert allowed(one(23, 1, "قَدَ", "warsh.naql")) == {"naql"}
    assert not on(23, 1, "قَدَ", "ikhfa")                                   # the dal carries the vowel
    assert allowed(one(2, 10, "ٱلَا۟رْضِ", "warsh.naql")) == {"naql"}
    assert not [x for x in tagged(2, 10)[1] if x.rule.value.startswith("madd_lazim")]   # carrier alif is silent
    x = one(20, 85, "أَفَطَالَ", "warsh.naql")
    assert allowed(x) == {"tahqiq"} and "ibtida" in x.note                  # ayah start: the hamza is said
    assert not [x for x in tagged(23, 1)[1] if x.rule == Rule.WAQF_CHANGE and "never said" in x.note]


def test_badal_after_naql_and_badal_exceptions():
    assert "then badal" in one(2, 3, "وَبِٱلَاخِرَةِ", "warsh.naql").note
    assert allowed(one(2, 3, "وَبِٱلَاخِرَةِ", "madd_badal")) == {2, 4, 6}
    assert allowed(one(2, 52, "اٰتَيْنَا", "madd_badal")) == {2, 4, 6}       # وَإِذَ اٰتَيْنَا
    assert allowed(one(2, 8, "ءَامَنُوا۟", "madd_badal")) == {2, 4, 6}
    assert allowed(one(2, 39, "إِسْرَآءِيلَ", "madd_badal")) == {2}          # exception word
    assert allowed(one(2, 184, "ٱلْقُرْءَانُ", "madd_badal")) == {2}         # sakin sahih before the hamza
    assert allowed(one(10, 51, "ءَالَٰنَ", "madd_badal")) == {2, 4, 6}       # khulf site kept for the reviewer


def test_muttasil_munfasil_silah_and_leen_mahmuz():
    assert allowed(one(2, 18, "ٱلسَّمَآءِ", "madd_muttasil")) == {6}
    assert allowed(one(2, 3, "بِمَآ", "madd_monfasel")) == {6}
    x = one(2, 5, "عَلَيْهِمُۥٓ", "warsh.silat_mim_jam")
    assert allowed(x) == {6} and not on(2, 5, "عَلَيْهِمُۥٓ", "madd_monfasel")
    assert allowed(one(2, 19, "شَىْءٍ", "warsh.leen_mahmuz")) == {4, 6}


def test_hamza_rules():
    assert allowed(one(2, 2, "يُومِنُونَ", "warsh.ibdal")) == {"ibdal"}
    assert allowed(one(3, 145, "مُّوَ۬جَّلًا", "warsh.ibdal")) == {"ibdal"}
    assert allowed(one(2, 5, "ءَآنذَرْتَهُمُۥٓ", "warsh.hamzatain")) == {"tashil", "ibdal"}
    assert not on(2, 5, "ءَآنذَرْتَهُمُۥٓ", "madd_badal")                    # the second hamza, not a badal
    assert one(11, 40, "امْرُنَا", "warsh.hamzatain")                       # جَآءَ امْرُنَا: across words


def test_lam_taghliz():
    assert allowed(one(2, 2, "ٱلصَّلَوٰةَ", "warsh.lam_taghliz")) == {"taghliz"}
    both = on(2, 58, "ظَلَمُوا۟", "warsh.lam_taghliz")                        # the word occurs twice in 2:58
    assert len(both) == 2 and all(allowed(x) == {"taghliz"} for x in both)
    assert allowed(one(97, 5, "مَطْلَعِ", "warsh.lam_taghliz")) == {"taghliz"}
    assert allowed(one(20, 85, "أَفَطَالَ", "warsh.lam_taghliz")) == {"taghliz", "tarqiq"}
    assert allowed(one(2, 231, "فِصَالًا", "warsh.lam_taghliz")) == {"taghliz", "tarqiq"}
    assert not on(1, 1, "لِلَّهِ", "warsh.lam_taghliz")                       # the Name is not this rule


def test_ra_azraq():
    light = lambda s, a, w: one(s, a, w, "warsh.ra").expected == "tarqiq"
    assert light(2, 179, "خَيْرًا") and light(4, 57, "بَصِيرًا")             # after ya sakin / madd ya
    assert light(2, 3, "وَبِٱلَاخِرَةِ")                                     # after a fixed kasra
    assert not light(1, 5, "ٱلصِّرَٰطَ")                                     # isti'la follows
    two = on(2, 229, "ضِرَارًا", "warsh.ra")                                  # both ras heavy (repeated ra)
    assert len(two) == 2 and all(x.expected == "tafkhim" for x in two) and "repeated" in two[0].note
    assert not light(2, 123, "إِبْرَٰهِـيمَ")                                 # foreign name
    assert light(3, 16, "ٱلنَّارِ")                                          # stop after a taqlil alif
    ref, slots = tagged(2, 179)
    assert not [x for x in slots if x.rule in (Rule.TARQEEQ, Rule.TAFKHEEM) and ref.units[x.units[0]].char == "ر"]


def test_taqlil_classes():
    assert allowed(one(2, 50, "مُوسَىٰٓ", "warsh.taqlil")) == {"fath", "taqlil"}   # dhawat al-ya: khulf
    assert allowed(one(3, 16, "ٱلنَّارِ", "warsh.taqlil")) == {"taqlil"}           # alif before ra with kasra
    assert allowed(one(2, 61, "وَٱلنَّصَٰرَىٰ", "warsh.taqlil")) == {"taqlil"}     # dhawat al-ra
    assert allowed(one(20, 1, "طَهَ", "warsh.taqlil")) == {"imala"}                # imala kubra
    assert not [x for x in tagged(20, 1)[1] if x.rule == Rule.IMALAH]


def test_particles_get_no_taqlil_even_with_a_prefix():
    """عَلَىٰ / إِلَىٰ / حَتَّىٰ / لَدَى are never inclined, bare or after و / ف (regression: وَعَلَىٰ in 2:6)."""
    assert not on(2, 6, "وَعَلَىٰ", "warsh.taqlil") and not on(2, 6, "عَلَىٰ", "warsh.taqlil")
    assert RR.is_no_taqlil_particle("وعلي") and RR.is_no_taqlil_particle("فالي")
    assert not RR.is_no_taqlil_particle("موسي") and not RR.is_no_taqlil_particle("وموسي")
    assert on(2, 6, "أَبْصَٰرِهِمْ", "warsh.taqlil")                        # the ayah's real taqlil is kept


def test_khulf_badal_is_scoped_to_its_word():
    """10:51 has آلآن (khulf, kept for the reviewer) and ءَامَنتُم (an ordinary badal): only the first is a khulf
    site (regression: the exception was keyed by the whole ayah)."""
    assert "khulf" in one(10, 51, "ءَالَٰنَ", "madd_badal").note
    assert "khulf" not in one(10, 51, "ءَامَنتُم", "madd_badal").note
    assert "khulf" in one(10, 91, "ءَالَٰنَ", "madd_badal").note
    assert "khulf" in one(53, 49, "ٱلُّا۟ولَىٰ", "madd_badal").note


def test_warsh_idgham_doubled_lam_and_iqlab_tanween():
    assert one(4, 115, "فَقَد", "warsh.idgham_farshi")                     # فَقَد ضَّلَّ
    assert on(2, 2, "ٱلَّذِينَ", "tashdeed")                                 # the doubled lam R8 restored
    assert one(2, 17, "صُمٌّۢ", "iqlab")                                     # iqlab tanween (R4c)


# --------------------------------------------------------------------------------------------- safety and status
def test_raw_text_is_refused():
    from qiraati.readings.warsh_azraq.tagger import WarshRawText, register
    register()
    with pytest.raises(WarshRawText):
        tag_all(wt.build_warsh_reference(2, 2), profile=WARSH_AZRAQ)


def test_no_hafs_only_slots_and_every_warsh_slot_is_drill_only():
    from qiraati import registry
    from tajweed_eval.rules.reading_rules import ReadingRule
    spec = registry.get("warsh_azraq")
    for s, a in [(1, 1), (2, 2), (2, 5), (2, 19), (3, 16), (20, 1), (23, 1), (97, 5)]:
        for x in tagged(s, a)[1]:
            assert x.rule not in (Rule.SAKT, Rule.TASHEEL, Rule.IMALAH, Rule.IBDAL)
            assert spec.status_of(x.rule) == "uncalibrated_drill_only"
            if x.rule.value.startswith("warsh."):
                assert isinstance(x.rule, ReadingRule) and x.rule.tier_ceiling == "provisional"
    assert set(RR.STATUS) == {r.value for r in RR.READING_RULES}
    assert all(v[1].startswith("unjudged") for v in RR.STATUS.values())


FEATURE_RULES = {  # drill feature -> slot rules that realise it
    "tafkheem": {"warsh.ra"}, "tarqeeq": {"warsh.ra"}, "imalah": {"warsh.taqlil"}, "tasheel": {"warsh.hamzatain"},
    "ibdal": {"warsh.ibdal", "warsh.hamzatain"}, "idgham_mutaqaribain": {"warsh.idgham_farshi"},
    "madd_leen": {"warsh.leen_mahmuz"},
    "madd_badal": {"madd_badal", "madd_aared"},          # at the drill's stop a badal before the last letter is 'arid
}


def test_every_drill_feature_is_tagged_on_its_focus_word():
    """With a stop allowed after the focus (as a drill does): taqlil of مُوسَى in 2:52 is heard only at the stop."""
    for item in wt.drill_ayat()["items"]:
        s, a = (int(x) for x in item["warsh_ref"].split(":"))
        raw_words = wt.aya_text(s, a).split()
        ks = {k for k, w in enumerate(raw_words) if w in item["focus"].split()}
        ref = wt.build_warsh_drill_reference(s, a, pause_after=(max(ks),) if max(ks) < len(raw_words) - 1 else ())
        slots = [x for v in ref.pause_variants for x in tag_all(ref, v.first_word, v.last_word, v.stop, WARSH_AZRAQ)]
        for f in item["features"]:
            if f == "word_integrity":
                continue
            want = FEATURE_RULES.get(f, {f})
            assert any(x.rule.value in want and x.word in ks for x in slots), (item["id"], f, item["focus"])


# --------------------------------------------------------------------------------------------- whole text (slow)
@pytest.mark.slow
def test_whole_warsh_text_tags_and_shared_rules_match_hafs():
    """Every Warsh ayah tags without error, and the Hafs v1 rules tag 34,763 identical-context words exactly as they
    tag the same Hafs words (scripts/warsh_shared_rules_check.py)."""
    pytest.importorskip("quran_transcript")
    import importlib.util
    import sys
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "warsh_shared_rules_check.py"
    spec = importlib.util.spec_from_file_location("warsh_shared_rules_check", path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    compared, same, diffs, examples = mod.run()
    assert compared >= 34000 and same == compared, diffs.most_common(5)
