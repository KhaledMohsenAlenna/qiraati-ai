"""Step 2a-2b: riwayah dispatch, phonetizer protocol, ReadingRule, apply_profile for non-Hafs rows, the qiraati
registry and the reading-aware response contract. Hafs itself is covered by test_hafs_freeze.py; here every Hafs
assertion is about "unchanged", every non-Hafs one about "explicit, or it raises"."""
import json

import pandas as pd
import pytest

from tajweed_eval.rules import HAFS_SHATIBIYYA, WARSH_AZRAQ, Measure, Rule
from tajweed_eval.rules import dispatch
from tajweed_eval.rules.reading_rules import (ReadingRule, reading_rule, register_reading_rule, resolve_rule,
                                              unregister_reading_rule)
from tajweed_eval.text import build_reference, load_uthmani

AYAH = (2, 4)            # bimaa unzila (monfasel), wa bil-akhirati (badal): enough shared rules for plumbing


@pytest.fixture
def warsh_ref():
    return build_reference(*AYAH, uthmani=load_uthmani(*AYAH), riwayah="warsh", phonetize=False)


@pytest.fixture
def naql():
    r = register_reading_rule(ReadingRule("warsh.naql", "warsh", Measure.IDENTITY, "النقل",
                                          alternatives=("naql", "tahqiq")))
    yield r
    unregister_reading_rule("warsh.naql")


@pytest.fixture
def no_warsh():
    """Set the real Warsh plugin's registration aside (other tests may have registered it) and restore it after."""
    saved = dispatch._TAGGERS.pop("warsh", None)
    yield
    dispatch._TAGGERS.pop("warsh", None)
    if saved is not None:
        dispatch._TAGGERS["warsh"] = saved


@pytest.fixture
def warsh_tagger(no_warsh):
    calls = []

    def core(ref, first_word, last_word, stop, profile):
        calls.append(profile.name)
        return dispatch.tag_core(ref, first_word, last_word, stop, profile)
    dispatch.register_tagger("warsh", core=core)
    yield calls
    dispatch.unregister_tagger("warsh")


# ------------------------------------------------------------------------------------------------ ReadingRule
def test_reading_rule_is_namespaced_and_never_a_core_rule(naql):
    assert naql.value == "warsh.naql" and str(naql) == "warsh.naql" and naql.tier_ceiling == "provisional"
    assert naql != "warsh.naql" and all(naql != r for r in Rule)
    assert {naql: frozenset({"naql"})}[reading_rule("warsh.naql")] == frozenset({"naql"})       # hashable key
    for bad in [("naql", "warsh"), ("qalun.naql", "warsh"), ("hafs.x", "hafs")]:
        with pytest.raises(ValueError):
            ReadingRule(bad[0], bad[1], Measure.IDENTITY, "x")
    with pytest.raises(ValueError, match="different definition"):
        register_reading_rule(ReadingRule("warsh.naql", "warsh", Measure.DURATION, "النقل"))


def test_resolve_rule_prefers_core_rules(naql):
    assert resolve_rule("madd_badal") is Rule.MADD_BADAL and resolve_rule(Rule.IKHFA) is Rule.IKHFA
    assert resolve_rule("warsh.naql") is naql
    with pytest.raises(ValueError):
        resolve_rule("warsh.unknown")


def test_catalog_answers_for_reading_rules_and_is_unchanged_for_core(naql):
    from tajweed_eval.rules.catalog import CATALOG, info, name_ar, tier_ceiling
    assert len(CATALOG) == 44 and "warsh.naql" not in {r.value for r in CATALOG}
    assert name_ar("warsh.naql") == "النقل" and tier_ceiling("warsh.naql") == "provisional"
    assert info("warsh.naql") is naql and info("warsh.naql").measure is Measure.IDENTITY
    assert name_ar("madd_badal") == CATALOG[Rule.MADD_BADAL].name_ar and tier_ceiling("ishmam") == "not_assessable"
    assert name_ar("warsh.unregistered") == "warsh.unregistered" and tier_ceiling("warsh.unregistered") == "provisional"


@pytest.mark.parametrize("measure", [Measure.IDENTITY, Measure.DURATION])
def test_core_branches_fall_through_to_no_hypotheses(measure):
    """Agreed default: a reading rule gets no hypotheses until its reading registers some (2e), so the slot is
    reported uncertain / not judged and never graded, whatever its measure (warsh.silat_mim_jam is DURATION)."""
    from tajweed_eval.features.hypotheses import slot_edits
    from tajweed_eval.rules.types import Slot
    r = ReadingRule("warsh.probe", "warsh", measure, "اختبار")
    slot = Slot(id="warsh:2:4:w0:u0:warsh.probe", rule=r, measure=r.measure, sura=2, aya=4, word=0, units=(0, 1),
                allowed=frozenset({True}), expected=True)
    assert slot_edits(slot, "aaannnmmm", (0, 9)) == {}


# ------------------------------------------------------------------------------------------------ dispatch
def test_unregistered_riwayah_raises_as_before(warsh_ref, no_warsh):
    from tajweed_eval.rules import tag
    from tajweed_eval.rules.extended import tag_all, tag_extended
    for fn in (tag, tag_extended, tag_all):
        with pytest.raises(NotImplementedError, match="'warsh' is not implemented"):
            fn(warsh_ref, profile=WARSH_AZRAQ)


def test_hafs_cannot_be_registered():
    with pytest.raises(ValueError, match="built in"):
        dispatch.register_tagger("Hafs", core=lambda *a: [])
    assert dispatch.registered()[0] == "hafs"


def test_registered_tagger_is_used_with_the_readings_own_profile(warsh_ref, warsh_tagger):
    from tajweed_eval.rules import tag
    from tajweed_eval.rules.extended import tag_all
    slots = tag(warsh_ref, profile=WARSH_AZRAQ)
    assert warsh_tagger == ["warsh_azraq"] and slots and all(s.id.startswith("warsh:2:4:") for s in slots)
    by_rule = {s.rule: s for s in slots}
    assert by_rule[Rule.MADD_MONFASEL].allowed == frozenset({6})          # Warsh values, not Hafs {4, 5}
    assert tag_all(warsh_ref, profile=WARSH_AZRAQ) == slots                # no extended tagger registered: core only
    with pytest.raises(ValueError, match="already registered"):
        dispatch.register_tagger("warsh", core=lambda *a: [])


def test_profile_must_match_the_reference(warsh_ref):
    from tajweed_eval.rules import tag
    with pytest.raises(ValueError, match="does not match"):
        tag(warsh_ref)                                                     # default Hafs profile on a Warsh reference
    with pytest.raises(ValueError, match="own profile"):
        dispatch.tag_core(warsh_ref, 0, None, True, HAFS_SHATIBIYYA)


def test_hafs_tagging_goes_through_the_built_in_path():
    from tajweed_eval.rules import tag
    ref = build_reference(*AYAH, phonetize=False)
    assert tag(ref) == dispatch.tag_core(ref, 0, None, True, HAFS_SHATIBIYYA)


# ------------------------------------------------------------------------------------------------ reference
class _FakePhonetizer:
    riwayah = "warsh"

    def __init__(self):
        self.variants = []

    def phonetize(self, text, tokens, variant):
        from tajweed_eval.text.reference import PhoneticLayer
        self.variants.append(variant)
        a, b = tokens.word_char_spans[variant.first_word][0], tokens.word_char_spans[variant.last_word][1]
        chunk = text[a:b]
        return PhoneticLayer(variant.first_word, variant.last_word, chunk, a, chunk,
                             (), tuple((i, i + 1, False) for i in range(len(chunk))))


def test_phonetizer_protocol_and_reading_reference():
    from tajweed_eval.text.phonetizer import Phonetizer, QuranTranscriptHafs
    p = _FakePhonetizer()
    assert isinstance(p, Phonetizer) and isinstance(QuranTranscriptHafs(), Phonetizer)
    ref = build_reference(*AYAH, uthmani=load_uthmani(*AYAH), riwayah="warsh", pause_after=(2,), phonetizer=p)
    assert len(ref.phonetic) == len(ref.pause_variants) == len(p.variants) and ref.key == "warsh:2:4"


def test_reading_reference_guards():
    text = load_uthmani(*AYAH)
    with pytest.raises(ValueError, match="riwayah-specific"):
        build_reference(*AYAH, uthmani=text, riwayah="warsh")              # no phonetizer, no moshaf: as before
    with pytest.raises(ValueError, match="phonetizer is for"):
        build_reference(*AYAH, uthmani=text, riwayah="hafs", phonetizer=_FakePhonetizer())
    with pytest.raises(ValueError, match="not both"):
        build_reference(*AYAH, uthmani=text, riwayah="warsh", phonetizer=_FakePhonetizer(), moshaf=object())


# ------------------------------------------------------------------------------------------------ apply_profile
def _rows(*rules):
    return pd.DataFrame({"rule": list(rules), "at_pause": [False] * len(rules)})


def test_apply_profile_hafs_keeps_skipping_unknown_rules():
    from tajweed_eval.runner.stage3 import apply_profile
    out = apply_profile(_rows("madd_monfasel", "not_a_rule"), "hafs_shatibiyyah")
    assert json.loads(out.allowed[0]) == [4, 5] and pd.isna(out.allowed[1]) and set(out.profile) == {"hafs_shatibiyya"}


def test_apply_profile_reading_resolves_reading_rules_and_raises_on_unknown(naql):
    from tajweed_eval.runner.stage3 import apply_profile
    out = apply_profile(_rows("madd_monfasel", "warsh.naql"), "warsh_azraq")
    assert json.loads(out.allowed[0]) == [6] and json.loads(out.allowed[1]) == [True]
    with pytest.raises(ValueError, match="warsh.bogus"):
        apply_profile(_rows("madd_badal", "warsh.bogus"), "warsh_azraq")


# ------------------------------------------------------------------------------------------------ registry
def test_registry_is_consistent_and_covers_the_ten():
    from qiraati import registry as reg
    assert reg.check_registry() == []
    assert len(reg.planned()) == 17 and {s.name for s in reg.assessable()} == {
        "hafs_shatibiyya", "hafs_tayyiba", "hafs_tayyiba_qasr", "warsh_azraq", "shuba_shatibiyya"}
    assert {s.riwayah for s in reg.READINGS.values()} >= {"hafs", "warsh", "qalun", "shuba", "idris"}
    assert all(s.judge_artifact is None and s.profile is None for s in reg.planned())


def test_registry_lookup_and_judges():
    from qiraati import registry as reg
    assert reg.canonical_name("Hafs-Shatibiyyah") == "hafs_shatibiyya" and reg.get(WARSH_AZRAQ).riwayah == "warsh"
    assert reg.judge_artifact("hafs_tayyibah") == "judge.json"
    assert reg.judge_artifact("warsh_azraq") == "judge_warsh_v1.json"
    with pytest.raises(LookupError, match="planned"):
        reg.judge_artifact("qalun_shatibiyya")
    with pytest.raises(KeyError, match="unknown recitation profile"):
        reg.get("qalun")
    assert reg.judge_filename("qalun", "shatibiyya") == "judge_qalun_shatibiyya_v1.json"


def test_registry_rejects_bad_tables():
    from qiraati import registry as reg
    s = reg.READINGS["warsh_azraq"]
    import dataclasses
    bad = (*reg.READINGS.values(), dataclasses.replace(s, name="warsh_x", aliases=("warsh_azraq",),
                                                      judge_artifact="judge.json"))
    problems = reg.check_registry(bad)
    assert any("alias" in p for p in problems) and any("reserved for Hafs" in p for p in problems)


def test_rule_status_defaults():
    from qiraati import registry as reg
    h, w = reg.get("hafs_shatibiyya"), reg.get("warsh_azraq")
    assert h.status_of(Rule.MADD_MONFASEL) == "partial" and h.status_of("tafkheem") == "uncalibrated_drill_only"
    assert w.status_of("madd_monfasel") == "uncalibrated_drill_only" and w.status_of("warsh.naql") == \
        "uncalibrated_drill_only"
    with pytest.raises(KeyError):
        reg.get("qalun_shatibiyya").status_of("madd_badal")


def test_calibration_delegates_to_the_registry():
    from qiraati import calibration as cal
    with pytest.raises(cal.JudgeTargetError, match="qalun_shatibiyya"):
        cal.judge_artifact("qalun_shatibiyya")
    assert cal.canonical_profile("qalun_shatibiyya") == "qalun_shatibiyya"


# ------------------------------------------------------------------------------------------------ schema
@pytest.fixture(scope="module")
def demo():
    from tajweed_eval.eval.test_v1 import _demo_response
    return _demo_response()


def test_effective_tier_only_lowers():
    from qiraati.schema import ReadingResponseError, effective_tier
    assert effective_tier("calibrated", "calibrated") == "calibrated"
    assert effective_tier("partial", "provisional") == "provisional"
    assert effective_tier("uncalibrated_drill_only", "calibrated") == "provisional"
    assert effective_tier("uncalibrated_drill_only", "not_assessable") == "not_assessable"
    with pytest.raises(ReadingResponseError):
        effective_tier("planned", "calibrated")


def test_hafs_wrapper_keeps_decisions_and_validates(demo):
    from qiraati import registry as reg
    from qiraati.schema import with_reading
    before = json.dumps(demo, sort_keys=True, default=str)
    out = with_reading(demo, reg.get("hafs_shatibiyya"))
    assert json.dumps(demo, sort_keys=True, default=str) == before                    # input not mutated
    core = {i["slot_id"]: i["decision"] for i in demo["items"]}
    ext = {i["slot_id"]: (i["decision"], i["calibration_status"]) for i in out["items"]}
    for sid, (d, st) in ext.items():
        if st == "partial":
            assert d == core[sid]                                                     # calibrated-cell decisions kept
    assert any(i["decision"] == "needs_correction" for i in out["items"])             # red survives where earned
    assert out["reading"]["riwayah"] == "hafs" and sum(out["summary"].values()) == len(out["items"])


def test_drill_only_reading_has_no_colour_and_no_grade(demo):
    from qiraati import registry as reg
    from qiraati.schema import validate_reading_response, with_reading
    out = with_reading(demo, reg.get("warsh_azraq"))
    assert all(i["color"] is None and not i["graded"] and i["guarantee_tier"] != "calibrated" for i in out["items"])
    assert out["summary"]["needs_correction"] == out["summary"]["correct"] == 0
    assert out["tiers"]["calibrated"] == 0 and set(out["rule_status"].values()) == {"uncalibrated_drill_only"}
    validate_reading_response(out)


def test_contract_catches_red_outside_a_calibrated_cell(demo):
    from qiraati import registry as reg
    from qiraati.schema import ReadingResponseError, validate_reading_response, with_reading
    out = with_reading(demo, reg.get("warsh_azraq"))
    i = out["items"][0]
    i.update(decision="needs_correction", color="red")
    with pytest.raises((ReadingResponseError, ValueError)):
        validate_reading_response(out)
    with pytest.raises(ReadingResponseError, match="planned"):
        with_reading(demo, reg.get("qalun_shatibiyya"))
