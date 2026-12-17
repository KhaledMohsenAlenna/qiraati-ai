"""Stage 1 golden suite: context tagger, stop/start variants, overlap groups, root-cause table, cache keys."""
import unicodedata
from collections import Counter

import pytest

from tajweed_eval.cache import cache_key, rules_version
from tajweed_eval.eval.golden.expectations import ALLOWED, CASES, GROUPS
from tajweed_eval.rules import HAFS_TAYYIBA_QASR, REGISTRY, Measure, Rule, group_overlaps, resolve, tag
from tajweed_eval.rules.spec import RuleSpec
from tajweed_eval.text import build_reference, ibtida_prefix, pause_variants

_REFS = {}


def ref(sura, aya):
    if (sura, aya) not in _REFS:
        _REFS[(sura, aya)] = build_reference(sura, aya, phonetize=False)
    return _REFS[(sura, aya)]


def slots_for(name):
    (sura, aya), (a, b), _ = CASES[name]
    return tag(ref(sura, aya), a, b)


@pytest.mark.parametrize("name", list(CASES))
def test_slots_exact(name):
    expected = CASES[name][2]
    got = Counter((s.word, s.rule.value) for s in slots_for(name))
    missing, extra = expected - got, got - expected
    assert not missing and not extra, f"{name}\n  missing: {dict(missing)}\n  extra:   {dict(extra)}"


@pytest.mark.parametrize("name", list(ALLOWED))
def test_allowed_values(name):
    got = {(s.word, s.rule.value): set(s.allowed) for s in slots_for(name)}
    for key, allowed in ALLOWED[name].items():
        assert got[key] == allowed, f"{name} {key}: {got[key]} != {allowed}"


@pytest.mark.parametrize("name", list(GROUPS))
def test_overlap_groups(name):
    (sura, aya), _, _ = CASES[name]
    groups = [g for g in group_overlaps(ref(sura, aya), slots_for(name)) if g.overlapping]
    got = [(tuple(s.rule.value for s in g.slots), tuple(b.kind for b in g.boundaries)) for g in groups]
    for exp in GROUPS[name]:
        assert exp in got, f"{name}: expected group {exp}, got {got}"


def test_shared_boundary_is_one_object():
    r = ref(85, 20)
    g = next(g for g in group_overlaps(r, tag(r)) if Rule.MADD_AARED in g.rules)
    (b,) = g.boundaries
    aared, qalqala = g.slots
    assert (b.left, b.right) == (aared.id, qalqala.id) and aared.units[1] == qalqala.units[0] == b.unit


def test_mapping_back_to_uthmani():
    r = ref(5, 109)
    s = next(s for s in tag(r, 7, 14) if s.rule == Rule.MADD_AARED)
    a, b = r.uthmani_span(s.units)
    assert r.uthmani[a:b] == "و" and r.words[14] == "ٱلْغُيُوبِ"
    sh = next(s for s in tag(r, 7, 14) if s.rule == Rule.NOON_MOSHADDADAH)
    a, b = r.uthmani_span(sh.units)
    assert unicodedata.normalize("NFC", r.uthmani[a:b]) == unicodedata.normalize("NFC", "نَّ")


@pytest.mark.parametrize("word,prefix", [
    ("ٱلْغُيُوبِ", "ءَ"), ("ٱدْعُهُنَّ", "ءُ"), ("ٱبْنَ", "ءِ"), ("ٱمْشُوا۟", "ءِ"), ("ٱسْتَقَـٰمُوا۟", "ءِ"),
    ("إِنَّكَ", ""), ("وَٱنْحَرْ", "")])
def test_ibtida_prefix(word, prefix):
    assert ibtida_prefix(word) == prefix


def test_pause_variants_split_and_ibtida():
    r = ref(5, 109)
    v = pause_variants(r.words, (10, 13))
    assert [(x.first_word, x.last_word, x.ibtida_prefix) for x in v] == [(0, 10, ""), (11, 13, ""), (14, 14, "ءَ")]


def test_iqlab_and_qalqala_change_with_the_stop():
    r = ref(30, 4)
    cont = {(s.word, s.rule) for s in tag(r)}
    stop = {(s.word, s.rule) for s in tag(r, 3, 8)}
    assert (8, Rule.QALQALA_KUBRA) in stop and (8, Rule.QALQALA_KUBRA) not in cont


def test_profile_changes_allowed_not_slots():
    r = ref(2, 4)
    a = {s.id: s for s in tag(r)}
    b = {s.id: s for s in tag(r, profile=HAFS_TAYYIBA_QASR)}
    assert a.keys() == b.keys()
    mon = [k for k in a if a[k].rule == Rule.MADD_MONFASEL]
    assert mon and all(b[k].allowed == {2} and a[k].allowed == {4, 5} for k in mon)


def test_root_cause_suppression():
    r = ref(85, 20)
    groups = group_overlaps(r, tag(r))
    g = next(g for g in groups if Rule.MADD_AARED in g.rules)
    aared, qalqala = g.slots
    sup = resolve(groups, failed={qalqala.id})                 # failed qalqala (e.g. a full vowel added)
    assert sup[aared.id].root_cause == qalqala.id and qalqala.id not in sup
    sup = resolve(groups, failed={aared.id})                   # a long madd never hides the qalqala verdict
    assert qalqala.id not in sup
    sup = resolve(groups, failed=set(), jali_words={3})
    assert {aared.id, qalqala.id} <= set(sup) and sup[aared.id].root_cause == "lahn_jali:w3"


def test_registry_specs_cover_every_slot_once():
    r = ref(5, 109)
    every = tag(r)
    by_spec = [s for spec in REGISTRY for s in spec.tag(r)]
    assert all(isinstance(spec, RuleSpec) for spec in REGISTRY)
    assert sorted(s.id for s in every) == sorted(s.id for s in by_spec)
    madd = next(spec for spec in REGISTRY if spec.id == "madd")
    s = next(s for s in every if s.rule == Rule.MADD_MONFASEL)
    assert {h.value for h in madd.hypotheses(s) if h.valid} == {4, 5}


def test_measures():
    r = ref(5, 109)
    m = {s.rule: s.measure for s in tag(r)}
    assert m[Rule.MADD_AARED] == Measure.DURATION and m[Rule.IKHFA] == Measure.IDENTITY
    assert m[Rule.QALQALA_KUBRA] == Measure.SIFA and m[Rule.NOON_MOSHADDADAH] == Measure.SIFA


def test_cache_key():
    k = cache_key("ab12", "muaalem-0.3.0")
    assert k == f"ab12:muaalem-0.3.0:{rules_version()}" and k != cache_key("ab12", "muaalem-0.3.0", "other")


def test_tasheel_alif_is_not_a_madd():
    r = ref(41, 44)
    w = next(i for i, x in enumerate(r.words) if "\u06EC" in x)          # ءَا۬عْجَمِىٌّ
    assert not [s for s in tag(r) if s.word == w and s.rule.value.startswith("madd_lazim")]


def test_whole_quran_smoke_if_available():
    """Every ayah tags without error (runs where quran_transcript's Tanzil XML is installed)."""
    import importlib.util, pathlib, xml.etree.ElementTree as ET
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        pytest.skip("quran_transcript not installed")
    xml = pathlib.Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"
    n = 0
    for s in ET.parse(xml).getroot().iter("sura"):
        for a in s.iter("aya"):
            tag(build_reference(int(s.get("index")), int(a.get("index")), uthmani=a.get("text"), phonetize=False)); n += 1
    assert n == 6236
