"""Stage 3 on simulated Stage 2 rows and on synthetic audio: gating before calibration, tier-2 refit, conformal
guarantees, shift-robust child margins, ACI updates, root-cause suppression, CV/report/regression, export, and
assess() end to end."""
import math

import numpy as np
import pandas as pd
import pytest

from tajweed_eval.eval.cv import clip_false_alarm_rate, cross_validate, report
from tajweed_eval.eval.metrics import auc, design_effect, wilson
from tajweed_eval.eval.regression import BASELINES, compare
from tajweed_eval.eval.simulate import TRUE_TIER2_SCALE, simulate_qdat_like
from tajweed_eval.judge import (MondrianConformal, NOT_JUDGED, REJECT, SUPPRESSED, UNCERTAIN, Judge, JudgeConfig,
                                apply_tier2_scale, attribute, estimate_radius, fit_tier2_scale, g_fn, g_inv)
from tajweed_eval.judge.conformal import divergence_from_uniform
from tajweed_eval.runner.stage3 import QDAT_CONFIG, labelled_rows

CFG = QDAT_CONFIG


@pytest.fixture(scope="module")
def sim():
    long, clips, meta = simulate_qdat_like(seed=1)
    return labelled_rows(long, clips, meta), clips


@pytest.fixture(scope="module")
def judge(sim):
    rows, _ = sim
    return Judge(CFG).fit(rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())


# ---------------------------------------------------------------- gating

def test_gated_slots_are_not_judged_and_never_reach_calibration(sim, judge):
    rows, _ = sim
    pred = judge.predict(rows)
    flagged = rows.quality_flags.str.contains("truncated_end|low_alignment_conf")
    assert flagged.any() and (pred.verdict[flagged] == NOT_JUDGED).all() and pred.score[flagged].isna().all()
    # replace every gated slot's features with extreme garbage: thresholds must not move
    wild = rows.copy()
    num = [c for c in wild.columns if c.startswith(("ratio_", "dll_", "jp_", "qal_", "burst_", "ghunna_", "run_"))]
    wild.loc[flagged, num] = 1e6
    j2 = Judge(CFG).fit(wild, ~wild.correct.to_numpy(), wild.speaker.to_numpy())
    for key in judge.cal.pools:
        a, b = judge.cal.pools[key], j2.cal.pools[key]
        assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_tempo_prior_blocks_durations_only(sim, judge):
    rows, _ = sim
    pred = judge.predict(rows)
    tp = rows.quality_flags.str.contains("tempo_prior_only") & ~rows.quality_flags.str.contains("truncated|low_align")
    assert tp.any() and (pred.verdict[tp & (rows.measure == "duration")] == NOT_JUDGED).all()


# ---------------------------------------------------------------- tier-2 refit

def test_tier2_scale_is_refit_and_fixes_ratios(sim):
    rows, clips = sim
    scale, n = fit_tier2_scale(clips)
    assert n > 50 and scale == pytest.approx(TRUE_TIER2_SCALE, abs=0.05)
    madd = rows[(rows.measure == "duration") & (rows.tempo_tier == 2) & (rows.quality_flags == "")]
    before = (madd.ratio_bounded - madd.label_value).abs().median()
    after = (apply_tier2_scale(madd, scale).ratio_bounded - madd.label_value).abs().median()
    assert after < before * 0.8


# ---------------------------------------------------------------- conformal

def test_split_conformal_controls_false_rejects_and_false_accepts():
    rng = np.random.default_rng(0); fr, fa = [], []
    for t in range(300):
        ok, err = rng.normal(0, 1, 400), rng.normal(2.5, 1, 60)
        cal = MondrianConformal(0.05, 0.10).fit(np.r_[ok, err], np.r_[np.zeros(400), np.ones(60)],
                                               [{"rule": "r", "tier": "-", "family": "f"}] * 460)
        th = cal.thresholds({"rule": "r", "tier": "-", "family": "f"})
        fr.append((rng.normal(0, 1, 200) > th.t_reject).mean()); fa.append((rng.normal(2.5, 1, 200) < th.t_accept).mean())
    assert np.mean(fr) <= 0.05 + 0.005 and np.mean(fa) <= 0.10 + 0.01


def test_rules_are_graded_on_their_own_pool_unless_family_borrowing_is_on():
    from tajweed_eval.judge.conformal import FAMILY_LEVELS
    keys = [{"rule": "madd_tabii", "tier": 1, "family": "madd"}] * 20 + [{"rule": "madd_aared", "tier": 1, "family": "madd"}] * 200
    own = MondrianConformal(0.01, 0.10).fit(np.linspace(0, 1, 220), np.zeros(220), keys)
    assert math.isinf(own.thresholds({"rule": "madd_tabii", "tier": 1, "family": "madd"}).t_reject)
    assert math.isinf(own.thresholds({"rule": "madd_muttasil", "tier": 1, "family": "madd"}).t_reject)  # never seen
    fam = MondrianConformal(0.01, 0.10, FAMILY_LEVELS).fit(np.linspace(0, 1, 220), np.zeros(220), keys)
    assert fam.thresholds({"rule": "madd_tabii", "tier": 1, "family": "madd"}).level_reject == "family"
    th = fam.thresholds({"rule": "qalqala_kubra", "tier": "-", "family": "qalqala"})
    assert th.level_reject == "none" and math.isinf(th.t_reject)                                     # never across


def test_robust_level_properties():
    for tau in (0.9, 0.99):
        assert g_inv(tau, 0.0) == tau
        prev = tau
        for rho in (0.01, 0.1, 0.5):
            b = g_inv(tau, rho)
            assert b >= prev and g_fn(b, rho) <= tau + 1e-6
            prev = b


def test_shift_radius_grows_with_shift():
    rng = np.random.default_rng(0); spk = np.repeat(np.arange(9), 8)
    none = estimate_radius(rng.uniform(0, 1, 72), spk)
    shifted = estimate_radius(rng.beta(4, 1, 72), spk)               # children's correct scores sit high
    assert shifted.rho > 3 * none.rho and divergence_from_uniform(np.linspace(0.01, .99, 1000)) < 0.01
    assert estimate_radius(np.array([.5, .6]), np.array([1, 1])).note.startswith("too few")


def test_children_get_wider_margins_not_their_own_calibration(sim, judge):
    rows, _ = sim
    assert judge.info["n_calibration"] == int(((rows.age >= 12) & (judge.prepare(rows).gate == "")).sum())
    assert judge.radius.rho > 0 and judge.radius.n_speakers == 9
    pred = judge.predict(rows)
    key = {"rule": "madd_monfasel", "tier": 1, "family": "madd"}
    adult, child = judge.cal.thresholds(key), judge.cal.thresholds(key, judge.radius)
    assert child.q_reject > adult.q_reject and child.t_reject >= adult.t_reject and child.t_accept <= adult.t_accept
    j = pred[pred.verdict != NOT_JUDGED]
    child_unc = (j.verdict[j.band == "child"] == UNCERTAIN).mean()
    adult_unc = (j.verdict[j.band == "adult"] == UNCERTAIN).mean()
    assert child_unc > adult_unc + 0.1                             # still more abstention than adults (0.5: the
    assert not (j.verdict[j.band == "child"] == "reject").any()    # child tier adds accepts, never rejects)
    assert (pred.reason[(pred.band == "child") & (pred.verdict == UNCERTAIN)] != "").all()


def test_no_shift_means_a_small_radius():
    long, clips, meta = simulate_qdat_like(seed=2, child_shift=0.0)
    rows = labelled_rows(long, clips, meta)
    j0 = Judge(CFG).fit(rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())
    long, clips, meta = simulate_qdat_like(seed=2, child_shift=1.5)
    rows = labelled_rows(long, clips, meta)
    j1 = Judge(CFG).fit(rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())
    assert j0.radius.rho_point < j1.radius.rho_point


# ---------------------------------------------------------------- ACI

def test_aci_moves_thresholds_with_reviewer_feedback(sim, judge):
    import copy
    j = copy.deepcopy(judge)
    key = {"rule": "separate_madd", "tier": 1, "family": "madd"}
    row = {"rule": "madd_monfasel", "measure": "duration", "tempo_tier": 1, "verdict": REJECT}
    t0 = j.cal.thresholds(j.stratum(row))
    for _ in range(3):                                              # three false rejects confirmed by a reviewer
        a, _ = j.update_threshold(row, "correct")
    t1 = j.cal.thresholds(j.stratum(row))
    assert a < CFG.alpha and t1.t_reject >= t0.t_reject and t1.q_reject > t0.q_reject
    for _ in range(2000):                                           # long run of right decisions: alpha recovers
        a, _ = j.update_threshold({**row, "verdict": "accept"}, "correct")
    assert a == pytest.approx(CFG.alpha, abs=0.0) or a > CFG.alpha * 0.9
    b0 = j.cal.thresholds(j.stratum(row)).t_accept
    for _ in range(5):                                              # wrong readings that were accepted
        _, b = j.update_threshold({**row, "verdict": "accept"}, "error")
    assert b < CFG.beta and j.cal.thresholds(j.stratum(row)).t_accept <= b0
    with pytest.raises(ValueError):
        j.update_threshold(row, "maybe")


# ---------------------------------------------------------------- attribution

def _clip(verdicts, letter=0.9):
    return pd.DataFrame([
        {"id": "c", "slot_id": "aared", "word": 14, "word_text": "ٱلْغُيُوبِ", "rule": "madd_aared", "measure": "duration",
         "group_id": "g57", "verdict": verdicts[0], "word_letter_conf": letter},
        {"id": "c", "slot_id": "qal", "word": 14, "word_text": "ٱلْغُيُوبِ", "rule": "qalqala_kubra", "measure": "sifa",
         "group_id": "g57", "verdict": verdicts[1], "word_letter_conf": letter},
        {"id": "c", "slot_id": "ikhfa", "word": 12, "word_text": "أَنتَ", "rule": "ikhfa", "measure": "identity",
         "group_id": "g47", "verdict": verdicts[2], "word_letter_conf": 0.9}])


def test_upstream_failure_suppresses_downstream_with_one_root_cause():
    out = attribute(_clip(["reject", "reject", "accept"])).set_index("slot_id")
    assert out.verdict["aared"] == SUPPRESSED and out.verdict["qal"] == REJECT and out.verdict["ikhfa"] == "accept"
    assert "qalqala_kubra" in out.root_cause["aared"] and out.verdict_raw["aared"] == "reject"
    out = attribute(_clip(["reject", "accept", "accept"])).set_index("slot_id")
    assert out.verdict["aared"] == REJECT                             # nothing upstream failed: it stands


def test_letter_error_suppresses_the_word_and_keeps_not_judged():
    out = attribute(_clip(["reject", "not_judged", "accept"], letter=0.1)).set_index("slot_id")
    assert out.verdict["aared"] == SUPPRESSED and out.root_cause["aared"] == "lahn_jali:w14"
    assert out.verdict["qal"] == NOT_JUDGED and out.verdict["ikhfa"] == "accept"


# ---------------------------------------------------------------- export, metrics, CV

def test_judge_json_round_trip(sim, judge, tmp_path):
    rows, _ = sim
    judge.save(tmp_path / "judge.json")
    j2 = Judge.load(tmp_path / "judge.json")
    a, b = judge.predict(rows.head(200)), j2.predict(rows.head(200))
    assert (a.verdict == b.verdict).all() and np.allclose(a.score.fillna(-1), b.score.fillna(-1))


def test_metric_helpers():
    lo, hi = wilson(0, 99)
    assert lo == 0 and 0.03 < hi < 0.045
    assert auc(np.array([0, 0, 1, 1], bool), np.array([.1, .2, .8, .9])) == 1.0
    deff, icc, ess = design_effect(np.r_[np.ones(10), np.zeros(10)], np.r_[np.zeros(10), np.ones(10)])
    assert icc > 0.9 and ess < 3


def test_cross_validation_report_and_regression(sim):
    rows, _ = sim
    oof = cross_validate(rows, k=5, seeds=1, config=CFG, progress=False)
    assert len(oof) == len(rows) and oof.groupby("speaker").fold.nunique().max() == 1
    rep = report(oof)
    allrow = rep[(rep.label == "ALL") & (rep.band == "all")].iloc[0]
    assert allrow.FR_lo <= allrow.FR <= allrow.FR_hi and allrow.FR < 0.03
    assert set(rep.band) == {"all", "adult", "child"}
    q = oof[(oof.label == "qalqalah") & oof.score.notna()]
    fused = auc(~q.correct.to_numpy(bool), q.score)
    single = max(max(auc(~q.correct.to_numpy(bool), q[f]), auc(~q.correct.to_numpy(bool), -q[f]))
                 for f in ("qal_frac", "dll_none", "burst_jump_db"))
    assert fused > single + 0.05                                       # the fused scorer beats every single cue
    reg = compare(rep, clip_false_alarm_rate(oof))
    assert len(reg) == len(BASELINES) and reg.result.str.match("pass|FAIL|missing").all()


# ---------------------------------------------------------------- assess() on synthetic audio

@pytest.fixture(scope="module")
def audio_judge():
    from tajweed_eval.runner.demo import demo_judge
    return demo_judge()


def _read(aared=4, qalqala="yes"):
    from tajweed_eval.runner.demo import read
    return read(aared, qalqala)


def test_assess_end_to_end(audio_judge, tmp_path):
    import tajweed_eval
    from tajweed_eval.runner.demo import DEMO_85_1
    by = lambda a: a.verdicts.set_index("rule").verdict
    ok = tajweed_eval.assess(_read(4).wave, DEMO_85_1, judge=audio_judge, posteriors=_read(4), age=40)
    assert by(ok)["madd_aared"] == "accept" and by(ok)["qalqala_kubra"] == "accept"
    assert by(ok)["tashdeed"] == UNCERTAIN                     # no calibration data for that family: no guess
    long6 = tajweed_eval.assess(_read(6).wave, DEMO_85_1, judge=audio_judge, posteriors=_read(6), age=40)
    assert by(long6)["madd_aared"] == REJECT and any("madd aared" in f for f in long6.feedback())
    noq = tajweed_eval.assess(_read(4, "no").wave, DEMO_85_1, judge=audio_judge, posteriors=_read(4, "no"), age=40)
    assert by(noq)["qalqala_kubra"] == REJECT and by(noq)["madd_aared"] == SUPPRESSED
    child = tajweed_eval.assess(_read(6).wave, DEMO_85_1, judge=audio_judge, posteriors=_read(6), age=8)
    assert by(child)["madd_aared"] == UNCERTAIN


def test_assess_cache_and_no_judge(audio_judge, tmp_path):
    import tajweed_eval
    from tajweed_eval.runner.demo import DEMO_85_1
    post, calls = _read(6), []
    fn = lambda w: calls.append(1) or post
    a = tajweed_eval.assess(post.wave, DEMO_85_1, judge=audio_judge, posteriors=fn, cache_dir=tmp_path)
    b = tajweed_eval.assess(post.wave, DEMO_85_1, judge=audio_judge, posteriors=fn, cache_dir=tmp_path)
    assert len(calls) == 1 and not a.cached and b.cached and (a.verdicts.verdict == b.verdicts.verdict).all()
    assert "age unknown" in b.notes[0]
    bare = tajweed_eval.assess(post.wave, DEMO_85_1, posteriors=post)
    assert set(bare.verdicts.verdict) <= {UNCERTAIN, NOT_JUDGED} and bare.notes


def test_run_stage3_from_stage2_csvs(tmp_path):
    """The Colab path: Stage 2 CSVs on disk -> run_stage3 -> exported judge that assess() can load."""
    from tajweed_eval.runner.stage3 import load_stage2, run_stage3
    long, clips, meta = simulate_qdat_like(seed=3)
    long.to_csv(tmp_path / "stage2_long.csv", index=False); clips.to_csv(tmp_path / "stage2_clips.csv", index=False)
    meta.to_csv(tmp_path / "stage2_meta.csv", index=False)
    res = run_stage3(*load_stage2(tmp_path), out_dir=tmp_path / "s3", k=5, seeds=1, progress=False)
    assert {"judge.json", "stage3_oof.csv", "stage3_report.csv", "stage3_regression.csv", "stage3_summary.txt"} <= \
        {p.name for p in (tmp_path / "s3").iterdir()}
    s = res["summary"].iloc[0]
    assert abs(s.tier2_scale_final - TRUE_TIER2_SCALE) < 0.05 and s.children == 9 and s.speaker_column == "speaker"
    j = Judge.load(tmp_path / "s3" / "judge.json")
    assert j.info["benchmark"] == "qdat_bench 5:109" and "Wilson" in res["text"]
