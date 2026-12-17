"""v1.0 (M1-M5): 44-rule catalogue and golden tags, waqf / wasl, upstream mapping, whole-Mushaf scan, reading
integrity, M3 measurements, conformal changes, guarantee tiers, Arabic feedback, frozen schema v1, held-out gate."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from tajweed_eval.rules.types import CORE_RULES, EXTENDED_RULES, MEASURE, Measure, Rule

_REFS = {}


def ref(s, a):
    from tajweed_eval.text import build_reference
    if (s, a) not in _REFS:
        _REFS[(s, a)] = build_reference(s, a, phonetize=False)
    return _REFS[(s, a)]


def _has_qt():
    try:
        import quran_transcript  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------------------ M1
def test_catalogue_has_44_rules_with_measures_and_tiers():
    from tajweed_eval.rules.catalog import CATALOG, NOT_ASSESSABLE, PHONEME_IDENTITY_RULES, PROVISIONAL
    assert len(Rule) == len(CATALOG) == 44 and len(CORE_RULES) == 25 and len(EXTENDED_RULES) == 19
    assert set(MEASURE) == set(Rule)
    assert {r: i.measure for r, i in CATALOG.items()} == MEASURE
    assert CATALOG[Rule.ISHMAM].tier_ceiling == NOT_ASSESSABLE and MEASURE[Rule.ISHMAM] == Measure.NONE
    assert all(CATALOG[r].tier_ceiling == PROVISIONAL for r in EXTENDED_RULES - {Rule.ISHMAM})
    assert 18 <= len(PHONEME_IDENTITY_RULES) <= 22                      # "~20 phoneme-identity rules"
    assert all(CATALOG[r].alternatives for r in PHONEME_IDENTITY_RULES)


def test_non_hafs_phonetic_reference_requires_explicit_moshaf():
    from tajweed_eval.text import build_reference
    with pytest.raises(ValueError, match="explicit riwayah-specific moshaf"):
        build_reference(5, 109, riwayah="warsh_azraq", phonetize=True)


def test_warsh_tagging_fails_closed_until_its_rules_are_implemented():
    from tajweed_eval.rules.profiles import Profile
    from tajweed_eval.rules.extended import tag_extended
    from tajweed_eval.rules.tagger import tag
    from tajweed_eval.text import build_reference
    ref = build_reference(5, 109, riwayah="warsh_azraq", phonetize=False)
    profile = Profile("warsh_azraq", "warsh_azraq", {}, {})
    for tagger in (tag, tag_extended):
        with pytest.raises(NotImplementedError, match="not implemented"):
            tagger(ref, profile=profile)


def test_every_upstream_rule_type_maps_to_our_rules():
    from tajweed_eval.rules.catalog import UPSTREAM_TYPES, rules_for_upstream
    assert len(UPSTREAM_TYPES) == 36 and all(rules_for_upstream(t) for t in UPSTREAM_TYPES)
    if _has_qt():
        from quran_transcript.phonetics.tajweed_rulses import TajweedRuleType
        assert {t.name for t in TajweedRuleType} == set(UPSTREAM_TYPES)


# one golden example per rule: (sura, aya), chunk (first, last) or None for the whole ayah, stop, word
GOLDEN_44 = {
    "madd_tabii": ((5, 109), None, True, 2), "madd_badal": ((2, 4), None, True, 9),
    "madd_iwad": ((99, 7), (0, 4), True, 4), "madd_silah_sughra": ((99, 7), None, False, 5),
    "madd_silah_kubra": ((41, 44), None, True, 7), "madd_monfasel": ((5, 109), None, True, 10),
    "madd_muttasil": ((85, 1), None, True, 0), "madd_aared": ((5, 109), None, True, 14),
    "madd_leen": ((106, 1), None, True, 1), "madd_lazim_kalimi_muthaqqal": ((1, 7), None, True, 8),
    "madd_lazim_kalimi_mukhaffaf": ((10, 51), None, True, 6), "madd_lazim_harfi_muthaqqal": ((2, 1), None, True, 0),
    "madd_lazim_harfi_mukhaffaf": ((2, 1), None, True, 0), "madd_harfi_tabii": ((19, 1), None, True, 0),
    "madd_leen_harfi": ((19, 1), None, True, 0), "noon_moshaddadah": ((5, 109), None, True, 11),
    "meem_moshaddadah": ((6, 143), None, True, 13), "ikhfa": ((5, 109), None, True, 12),
    "idgham_bighunnah": ((85, 20), None, True, 1), "iqlab": ((30, 4), None, True, 7),
    "ikhfa_shafawi": ((105, 4), None, True, 0), "idgham_shafawi": ((85, 20), None, True, 2),
    "qalqala_sughra": ((5, 109), None, True, 1), "qalqala_kubra": ((5, 109), None, True, 14),
    "tashdeed": ((1, 7), None, True, 1),
    "izhar_halqi": ((1, 7), None, True, 2), "izhar_shafawi": ((5, 109), None, True, 6),
    "idgham_bila_ghunnah": ((11, 41), None, True, 9), "idgham_mutamathilain": ((3, 154), None, True, 22),
    "idgham_mutajanisain": ((7, 189), None, True, 19), "idgham_mutaqaribain": ((77, 20), None, True, 1),
    "lam_shamsiya": ((1, 1), None, True, 2), "lam_qamariya": ((5, 109), None, True, 14),
    "hamzat_wasl": ((5, 109), None, True, 3), "iltiqaa_sakinain": ((1, 7), None, True, 7),
    "waqf_change": ((33, 10), None, True, 15), "sakt": ((36, 52), None, True, 5),
    "tasheel": ((41, 44), None, True, 8), "imalah": ((11, 41), None, True, 5), "ibdal": ((10, 59), None, True, 13),
    "tafkheem": ((5, 109), None, True, 2), "tarqeeq": ((1, 7), None, True, 4),
    "qalqala_akbar": ((111, 1), None, True, 4), "ishmam": ((12, 11), None, True, 5),
}


def test_golden_covers_all_44_rules():
    assert set(GOLDEN_44) == {r.value for r in Rule}


@pytest.mark.parametrize("rule", sorted(GOLDEN_44))
def test_golden_rule_is_tagged(rule):
    from tajweed_eval.rules.extended import tag_all
    (s, a), chunk, stop, word = GOLDEN_44[rule]
    r = ref(s, a)
    first, last = chunk or (0, len(r.words) - 1)
    got = {(x.word, x.rule.value) for x in tag_all(r, first, last, stop)}
    assert (word, rule) in got, f"{rule} not on word {word} ({r.words[word]}): {sorted(x for x in got if x[0] == word)}"


def test_core_tagging_is_unchanged_by_the_extension():
    from tajweed_eval.rules import tag
    from tajweed_eval.rules.extended import tag_all
    r = ref(5, 109)
    core = tag(r, 7, 14)
    assert [s for s in tag_all(r, 7, 14) if s.rule in CORE_RULES] == core
    assert all(s.rule in CORE_RULES for s in core)


def test_special_readings_allow_both_and_are_noted():
    from tajweed_eval.rules.extended import tag_all
    ib = [s for s in tag_all(ref(10, 59)) if s.rule == Rule.IBDAL]
    assert len(ib) == 1 and ib[0].allowed == frozenset({"ibdal", "tasheel"})
    assert any(s.rule == Rule.LAM_SHAMSIYA and s.word == 9 for s in tag_all(ref(6, 143)))    # ءَآلذَّكَرَيْنِ
    assert not any(s.rule == Rule.IDGHAM_BILA_GHUNNAH for s in tag_all(ref(75, 27)))         # مَنْ رَاقٍ: sakt
    sakt_stop = [s for s in tag_all(ref(18, 1)) if s.rule == Rule.SAKT]
    sakt_wasl = [s for s in tag_all(ref(18, 1), stop=False) if s.rule == Rule.SAKT]
    assert not sakt_stop and len(sakt_wasl) == 1                     # عِوَجَا: only when reading on into 18:2


def test_ra_and_jalalah_heavy_light():
    from tajweed_eval.rules.extended import tag_all
    by = {(s.word, s.rule.value) for s in tag_all(ref(1, 7))}
    assert (4, "tarqeeq") in by                                        # غَيْرِ: ra with kasra
    one = {(s.word, s.rule.value) for s in tag_all(ref(1, 1))}
    assert (1, "tarqeeq") in one                                       # بِسْمِ ٱللَّهِ: lam of the Name after kasra
    five = {(s.word, s.rule.value) for s in tag_all(ref(5, 109))}
    assert (2, "tafkheem") in five                                     # يَجْمَعُ ٱللَّهُ: after damma


def test_waqf_marks_and_decision():
    from tajweed_eval.acoustic.waqf import combine, decide
    from tajweed_eval.text.waqf import candidate_stop, permitted_stops
    st = permitted_stops(ref(5, 109).tokens, (5, 109))
    assert [(s.word, s.kind) for s in st] == [(10, "sila_awla")]
    assert candidate_stop(3, ref(5, 109).tokens, (5, 109)).kind == "unmarked"
    assert combine(8, 0.4) > 0.9 and combine(-8, 0.0) < 0.1
    assert combine(0, 0.5) > combine(0, 0.1) and combine(5, 0.2) > combine(-5, 0.2)       # monotone in both
    assert decide(10, "ۖ", 9.0, 0.45).decision == "waqf" and decide(10, "ۖ", -9.0, 0.0).decision == "wasl"


@pytest.mark.skipif(not _has_qt(), reason="quran-transcript not installed")
def test_upstream_spans_agree_with_our_tagger_on_5_109():
    from tajweed_eval.rules.upstream import cross_check
    from tajweed_eval.text import build_reference
    r = build_reference(5, 109, pause_after=(6,))
    t = cross_check(r, 7, 14)
    assert t.n_upstream.sum() >= 10 and t.matched.sum() / t.n_upstream.sum() >= 0.95


@pytest.mark.skipif(not _has_qt(), reason="quran-transcript not installed")
def test_whole_mushaf_is_tagged_without_a_crash():
    from quran_transcript import Aya
    from tajweed_eval.rules.extended import tag_all
    from tajweed_eval.text import build_reference
    seen, n = set(), 0
    for sura in range(1, 115):
        aya = 1
        while True:
            try:
                txt = Aya(sura, aya).get().uthmani
            except Exception:
                break
            r = build_reference(sura, aya, uthmani=txt, phonetize=False)
            for stop in (True, False):
                seen |= {s.rule for s in tag_all(r, stop=stop)}
            n += 1; aya += 1
    assert n == 6236 and seen == set(Rule)


# ------------------------------------------------------------------------------------------------------ M2
def test_skeleton_ignores_tajweed_variation_only():
    from tajweed_eval.features.integrity import skeleton
    assert skeleton("قَاالُۥۥ") == skeleton("قَاالُۥۥۥۥ") == skeleton("قَالُۥ")     # madd length: tajweed
    assert skeleton("ءَںںںتَ") == skeleton("ءَنتَ")                                # ikhfa vs izhar: tajweed
    assert skeleton("عِلڇمَ") == skeleton("عِلمَ")                                  # qalqala echo: tajweed
    assert skeleton("قَالُۥۥ") != skeleton("كَالُۥۥ")                              # a letter: integrity
    assert skeleton("لَنَا") != skeleton("لِنَا")                                   # a haraka: integrity
    assert skeleton("قَالُۥۥ") != skeleton("قَالَاا")                              # waw vs alif madd: integrity


def test_insertion_path_absorbs_a_repetition():
    from tajweed_eval.acoustic.ctc import viterbi_insertions
    from tajweed_eval.acoustic.synth import make_vocab, synthesize
    v = make_vocab()
    ids = v.ids("قَالَلَا")
    rep = synthesize("قَالَقَالَلَا", [3] * 14, vocab=v)
    clean = synthesize("قَالَلَا", [3] * 8, vocab=v)
    assert viterbi_insertions(rep.phonemes, ids, v.blank, [3, 7])[1][0] >= 3
    assert viterbi_insertions(clean.phonemes, ids, v.blank, [3, 7])[1].sum() == 0


def test_integrity_gate_on_synthetic_splices():
    from tajweed_eval.eval.integrity_synth import run, summary
    s = summary(run(n_per_kind=40, seed=1))
    assert s["detection_word_or_neighbour"] >= 0.90 and s["detection"] >= 0.85
    assert s["false_flag_clean_words"] <= 0.01


def test_lahn_jali_word_is_not_judged_never_red():
    from tajweed_eval.judge.gating import gate_reason
    assert gate_reason("lahn_jali", "duration") == "lahn_jali"
    from tajweed_eval.api_v1 import item_for
    it = item_for({"slot_id": "x", "word": 3, "word_text": "لَنَآ", "rule": "madd_monfasel", "measure": "duration",
                   "verdict": "not_judged", "reason": "lahn_jali", "band": "adult"}, 0.1)
    assert it["decision"] == "not_assessed" and it["reason_code"] == "lahn_jali" and it["color"] is None


@pytest.mark.parametrize("rule,alt", [("izhar_halqi", "ikhfa"), ("lam_shamsiya", "izhar"), ("hamzat_wasl", "pronounced_in_wasl"),
                                      ("idgham_bila_ghunnah", "izhar"), ("lam_qamariya", "idgham")])
def test_identity_hypotheses_are_edits_of_the_reference(rule, alt):
    from tajweed_eval.features.extended import identity_edits
    from tajweed_eval.rules.extended import tag_extended
    from tajweed_eval.runner.demo import build_85_1
    cases = {"izhar_halqi": (1, 7), "lam_shamsiya": (85, 1), "hamzat_wasl": (85, 1), "idgham_bila_ghunnah": (11, 41),
             "lam_qamariya": (85, 1)}
    if cases[rule] == (85, 1):
        r = build_85_1()
    else:
        if not _has_qt():
            pytest.skip("needs the phonetic layer")
        from tajweed_eval.text import build_reference
        r = build_reference(*cases[rule])
    layer = r.phonetic[0]
    slots = [s for s in tag_extended(r, layer.first_word, layer.last_word) if s.rule.value == rule]
    assert slots
    e = identity_edits(slots[0], r, layer)
    assert alt in e and list(e)[0] == __import__("tajweed_eval.rules.catalog", fromlist=["CATALOG"]).CATALOG[
        Rule(rule)].alternatives[0]
    s0, s1, canon = e[list(e)[0]]
    assert layer.phonemes[s0:s1] == canon                                      # canonical = no-op


# ------------------------------------------------------------------------------------------------------ M3
def _vowel(f1, f2, dur=0.12, f0=140, sr=16000):
    from scipy.signal import lfilter
    n = int(dur * sr); x = np.zeros(n); x[::int(sr / f0)] = 1.0
    for f, bw in ((f1, 80), (f2, 120), (2600, 200)):
        r = math.exp(-math.pi * bw / sr); th = 2 * math.pi * f / sr
        x = lfilter([1.0], [1, -2 * r * math.cos(th), r * r], x)
    return (x / np.abs(x).max()).astype(np.float32)


def test_f2_from_lpc_separates_heavy_from_light_vowels():
    from tajweed_eval.acoustic.measures import vowel_f2
    light, heavy = _vowel(650, 1700), _vowel(650, 1100)
    f_l, f_h = vowel_f2(light, 0, 0.12), vowel_f2(heavy, 0, 0.12)
    assert abs(f_l - 1700) < 200 and abs(f_h - 1100) < 200 and f_h < f_l


def test_nasal_murmur_is_tempo_normalised():
    from tajweed_eval.acoustic.ctc import Alignment
    from tajweed_eval.acoustic.measures import nasal_murmur
    from tajweed_eval.acoustic.signal import SpeakerSignal
    from tajweed_eval.acoustic.synth import make_vocab, synthesize
    from tajweed_eval.acoustic.tempo import estimate_tempo
    v = make_vocab()
    toks = "ءَںںںتَ"
    out = {}
    for n in (2, 6):
        post = synthesize(toks, [2, 3, n, n, n, 2, 3], vocab=v, seed=n)
        al = Alignment.fit(post.phonemes, toks, v, post.fps)
        tempo = estimate_tempo(al)
        out[n] = nasal_murmur(post, al, SpeakerSignal(post.wave), tempo, (2, 5))
    assert out[6]["murmur_s"] > out[2]["murmur_s"] and np.isfinite(out[6]["murmur_ratio"])


def test_per_rule_alpha_cap_and_family_accept():
    from tajweed_eval.judge.conformal import MondrianConformal
    rng = np.random.default_rng(0)
    ok = rng.uniform(0, 0.6, 45); err_rule = rng.uniform(0.5, 1, 3); err_fam = rng.uniform(0.4, 1, 60)
    keys = ([{"rule": "ikhfa", "tier": "-", "family": "g"}] * 48 + [{"rule": "iqlab", "tier": "-", "family": "g"}] * 60)
    s = np.r_[ok, err_rule, err_fam]; e = np.r_[np.zeros(45, bool), np.ones(63, bool)]
    k = {"rule": "ikhfa", "tier": "-", "family": "g"}
    plain = MondrianConformal(0.01, 0.10).fit(s, e, keys).thresholds(k)
    assert math.isinf(plain.t_reject) and math.isinf(-plain.t_accept)        # 1/46 > 2%, 3 errors < 9
    c = MondrianConformal(0.01, 0.10, alpha_cap_rules={"ikhfa": 0.025}, accept_family=True).fit(s, e, keys)
    th = c.thresholds(k)
    assert math.isfinite(th.t_reject) and th.alpha_eff == pytest.approx(1 / 46)
    assert math.isfinite(th.t_accept) and "family" in th.level_accept
    back = MondrianConformal.from_dict(json.loads(json.dumps(c.to_dict())))
    assert back.thresholds(k) == th


# ------------------------------------------------------------------------------------------------------ M4 / M5
def _row(**kw):
    base = {"slot_id": "s", "word": 10, "word_text": "لَنَآ", "rule": "madd_monfasel", "measure": "duration",
            "allowed": "[4, 5]", "expected": "4", "verdict": "reject", "reason": "", "band": "adult",
            "level_reject": "rule/tier", "level_accept": "rule/tier", "alpha_eff": 0.009, "score": 0.97,
            "ratio_voiced_local": 2.1}
    return {**base, **kw}


def test_feedback_quotes_measurement_against_target():
    from tajweed_eval.api_v1 import item_for
    it = item_for(_row(), 0.10)
    assert it["decision"] == "needs_correction" and it["color"] == "red" and it["guarantee_tier"] == "calibrated"
    assert it["feedback_ar"] == "مددتَ في «لَنَآ» نحو حركتين، والمطلوب ٤ أو ٥ حركات."
    assert it["measurement"]["rounded"] == 2 and it["measurement"]["target"] == [4, 5]
    f = item_for(_row(ratio_voiced_local=6.4), 0.10, gender="f")["feedback_ar"]
    assert f.startswith("مددتِ") and "٦ حركات" in f


def test_three_harakat_munfasil_is_a_hint_never_red():
    from tajweed_eval.api_v1 import item_for
    it = item_for(_row(ratio_voiced_local=3.1), 0.10)
    assert it["decision"] == "practice_hint" and it["hint"] == "borderline_3h" and it["color"] is None
    assert "٣ حركات" in it["feedback_ar"]


def test_tiers_children_and_provisional_never_red():
    from tajweed_eval.api_v1 import item_for
    child = item_for(_row(band="child", t_accept_adult=0.2, t_reject_adult=0.9), 0.10)
    assert child["decision"] == "practice_hint" and child["color"] is None
    green = item_for(_row(band="child", score=0.05, t_accept_adult=0.2, t_reject_adult=0.9), 0.10,
                     child_empirical={"empirical_error": 0.04, "ci95": [0.01, 0.15]})
    assert green["decision"] == "correct" and green["guarantee"]["empirical_error"] == 0.04
    prov = item_for({"slot_id": "p", "word": 2, "word_text": "ٱلْغُيُوبِ", "rule": "lam_qamariya", "measure": "identity",
                     "extended": True, "verdict": "uncertain", "reason": "not calibrated for this rule",
                     "p_canonical": 0.05, "band": "adult"}, 0.10)
    assert prov["guarantee_tier"] == "provisional" and prov["decision"] == "practice_hint"
    assert "اللام" in prov["feedback_ar"]
    ok = item_for({**_row(rule="lam_qamariya", measure="identity", extended=True, verdict="uncertain"),
                   "p_canonical": 0.97}, 0.10)
    assert ok["decision"] == "correct" and ok["guarantee"]["type"] == "provisional"
    ish = item_for({"slot_id": "i", "word": 5, "word_text": "تَأْمَ۫نَّا", "rule": "ishmam", "measure": "none",
                    "verdict": "not_judged", "reason": "not_audible"}, 0.10)
    assert ish["guarantee_tier"] == "not_assessable" and ish["decision"] == "not_assessed"


def test_madd_consistency_hint():
    from tajweed_eval.api_v1 import consistency_hints, item_for
    rows = [_row(slot_id="a", verdict="accept", ratio_voiced_local=4.0, word_text="بِمَآ"),
            _row(slot_id="b", verdict="accept", ratio_voiced_local=5.6, word_text="إِنَّآ")]
    items = [item_for(r, 0.1) for r in rows]
    c = consistency_hints(rows, items)
    assert c and c[0]["rule"] == "madd_monfasel" and all(i["hint"] == "inconsistent_length" for i in items)


def _demo_response(age=40):
    from tajweed_eval.runner.demo import DEMO_85_1, demo_judge, read
    from tajweed_eval.service.core import Service
    svc = Service(); svc.set_judge(_judge())
    post = read(6)
    wave = np.r_[np.zeros(4000, np.float32), post.wave, np.zeros(8000, np.float32)]
    return svc.handle(wave, DEMO_85_1, age=age, posteriors=post)


_J = {}


def _judge():
    if "j" not in _J:
        from tajweed_eval.runner.demo import demo_judge
        _J["j"] = demo_judge()
    return _J["j"]


def test_service_response_matches_schema_v1():
    from tajweed_eval.api_schema import errors, validate
    out = _demo_response()
    validate(out)
    assert out["schema_version"] == "1.0" and set(out["tiers"]) == {"calibrated", "provisional", "not_assessable"}
    by = {i["rule"]: i for i in out["items"]}
    assert by["madd_aared"]["decision"] == "needs_correction" and by["madd_aared"]["feedback_ar"].startswith("مددتَ")
    assert any(i["extended"] for i in out["items"])
    child = _demo_response(age=8)
    validate(child)
    assert not any(i["decision"] == "needs_correction" for i in child["items"])
    bad = json.loads(json.dumps(out)); bad["items"][0]["decision"] = "maybe"
    assert errors(bad)


def _normalise(resp: dict) -> dict:
    keep = ("rule", "word_index", "guarantee_tier", "decision", "color", "hint", "reason_code", "extended")
    return {"schema_version": resp["schema_version"], "summary": resp["summary"], "tiers": resp["tiers"],
            "items": sorted((tuple(i[k] for k in keep) for i in resp["items"]), key=str)}


def test_golden_api_response(tmp_path):
    """Frozen schema v1 on the synthetic 85:1 reading: decisions and tiers must not drift silently."""
    from pathlib import Path
    golden = Path(__file__).parent / "golden" / "api_v1_demo.json"
    got = json.loads(json.dumps(_normalise(_demo_response())))
    assert golden.exists(), "run python -m tajweed_eval.eval.test_v1 to write the golden response"
    assert got == json.loads(golden.read_text(encoding="utf-8"))


def test_holdout_is_evaluated_once(tmp_path):
    from tajweed_eval.eval import split as sp
    from tajweed_eval.eval.holdout import evaluate_holdout
    from tajweed_eval.eval.simulate import simulate_qdat_like
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.stage2 import with_readers
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, labelled_rows
    L, C, M = simulate_qdat_like(seed=2)
    M = M.assign(original_id=[f"s{i}_1" for i in range(len(M))])
    split = sp.make_split(with_readers(M)); path = sp.save_split(split, tmp_path / "split.json")
    rows = labelled_rows(L, C, with_readers(M))
    dev = rows[sp.part_of(rows.speaker, split) == "dev"]
    j = Judge(QDAT_CONFIG).fit(dev, ~dev.correct.to_numpy(), dev.speaker.to_numpy())
    with pytest.raises(sp.SplitError):
        evaluate_holdout(L, C, M, j, path, tmp_path / "h")
    r1 = evaluate_holdout(L, C, M, j, path, tmp_path / "h", unseal=True)
    assert r1["children"]["red"] == 0 and r1["readers_adult"] == len(split["holdout_adults"])
    assert 0 <= r1["clip_false_alarm"][0] <= 1
    r2 = evaluate_holdout(L, C, M, j, path, tmp_path / "h", unseal=True)
    assert "already evaluated" in r2["note"] and r2["clip_false_alarm"] == r1["clip_false_alarm"]


if __name__ == "__main__":       # write the golden API response
    from pathlib import Path
    p = Path(__file__).parent / "golden" / "api_v1_demo.json"
    p.write_text(json.dumps(_normalise(_demo_response()), ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", p)
