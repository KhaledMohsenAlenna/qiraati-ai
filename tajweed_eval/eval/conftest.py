"""Test tiers.

    fast   unmarked tests only: the default on a local machine (Windows), meant to finish in a couple of minutes
    slow   fast + @pytest.mark.slow (whole-Quran sweeps, cross-validated calibration, end-to-end script runs)
    all    slow + @pytest.mark.colab (needs a GPU, the acoustic model or downloaded datasets): the default on Colab

Choose with `pytest --tier slow` or QIRAATI_TEST_TIER=all. Skipped tests are reported, never silently dropped.

Existing tests are tiered from SLOW_EXISTING below rather than by editing their files, so the Hafs test modules stay
byte-for-byte as frozen; new tests use the decorators. A stale entry (a test that no longer exists) is an error."""
import os
import sys

import pytest

TIERS = ("fast", "slow", "all")
# Measured 2026-12-18 on the full 338-test baseline (Windows, Python 3.14, 65 min 56 s, all passed). Threshold: call
# or fixture setup >= ~20 s. Tests sharing an expensive module fixture are tiered together: marking only the first
# user would just move the setup cost to the next one. Kept fast on purpose: the Hafs guards (golden API response,
# schema v1 / no red for children, golden rules, the 10 s whole-Quran tagging sweep).
SLOW_EXISTING = {
    # test_fixes: module fixture sim_compare (705 s setup)
    "test_fixes.py::test_rule_level_thresholds_fix_pooled_false_rejects_and_zero_catch",
    # test_guards: cross-validation over `rows` (612 / 304 / 152 / 18 s); fixture `judge` (42 s setup)
    "test_guards.py::test_no_speaker_is_in_its_own_training_fold_for_any_seed",
    "test_guards.py::test_cv_is_deterministic",
    "test_guards.py::test_consistency_guard_reports_every_label_and_flags_a_drop",
    "test_guards.py::test_feature_choice_is_made_inside_training_data",
    "test_guards.py::test_api_adult_child_and_uncalibrated_rules",
    "test_guards.py::test_api_recommends_rerecording_a_cut_clip",
    # test_stage3: full Stage 3 runs (324 / 166 / 63 s); fixtures sim+judge (28 s) and audio_judge (44 s)
    "test_stage3.py::test_run_stage3_from_stage2_csvs",
    "test_stage3.py::test_cross_validation_report_and_regression",
    "test_stage3.py::test_no_shift_means_a_small_radius",
    "test_stage3.py::test_gated_slots_are_not_judged_and_never_reach_calibration",
    "test_stage3.py::test_tempo_prior_blocks_durations_only",
    "test_stage3.py::test_tier2_scale_is_refit_and_fixes_ratios",
    "test_stage3.py::test_children_get_wider_margins_not_their_own_calibration",
    "test_stage3.py::test_aci_moves_thresholds_with_reviewer_feedback",
    "test_stage3.py::test_judge_json_round_trip",
    "test_stage3.py::test_assess_end_to_end",
    "test_stage3.py::test_assess_cache_and_no_judge",
    # test_v1: whole-mushaf sweep with features (291 s), holdout (89 s), integrity splices (20 s)
    "test_v1.py::test_whole_mushaf_is_tagged_without_a_crash",
    "test_v1.py::test_holdout_is_evaluated_once",
    "test_v1.py::test_integrity_gate_on_synthetic_splices",
    # test_m0: gate and holdout runs (226 / 92 / 35 s)
    "test_m0.py::test_m0_gate_end_to_end_on_simulated_rows",
    "test_m0.py::test_run_stage3_uses_dev_readers_only_and_keeps_the_holdout_sealed",
    "test_m0.py::test_unsealing_the_holdout_leaves_a_marker",
    # test_qiraati: Warsh calibration (196 s)
    "test_qiraati.py::test_warsh_calibration_writes_its_own_judge_and_applies_warsh_profile",
    # test_service: modes and hot reload (90 / 32 s)
    "test_service.py::test_modes_move_only_the_accept_side",
    "test_service.py::test_service_handles_an_assessment_and_hot_reloads",
    # test_v05: module fixture `judged` (60 s setup, 66 / 25 s calls) and a calibration check (46 s)
    "test_v05.py::test_child_tier_is_speaker_level_and_counts_children_without_errors",
    "test_v05.py::test_child_tier_switches_off_below_its_minimum_speaker_count",
    "test_v05.py::test_child_tier_survives_export",
    "test_v05.py::test_api_reports_the_per_speaker_guarantee",
    "test_v05.py::test_assess_warns_when_the_judge_was_calibrated_under_other_rules",
}


def _default_tier() -> str:
    env = os.environ.get("QIRAATI_TEST_TIER")
    if env:
        return env
    return "all" if ("COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules) else "fast"


def _short_id(item) -> str:
    nodeid = item.nodeid.replace("\\", "/")
    return nodeid.split("tajweed_eval/eval/", 1)[-1]


def pytest_collection_modifyitems(config, items):
    tier = config.getoption("--tier") or _default_tier()
    if tier not in TIERS:
        raise pytest.UsageError(f"QIRAATI_TEST_TIER={tier!r}; expected one of {TIERS}")
    ids = {_short_id(i) for i in items}
    bases = {i.split("[", 1)[0] for i in ids}
    full_run = not config.args or all(a.rstrip("/\\").endswith(("tajweed_eval/eval", "tajweed_eval\\eval"))
                                      for a in config.args)
    stale = sorted(s for s in SLOW_EXISTING if s not in ids and s not in bases)
    if stale and full_run and not config.getoption("-k") and not config.getoption("-m"):
        raise pytest.UsageError("conftest SLOW_EXISTING names tests that no longer exist: " + ", ".join(stale))
    for item in items:
        sid = _short_id(item)
        if sid in SLOW_EXISTING or sid.split("[", 1)[0] in SLOW_EXISTING:
            item.add_marker(pytest.mark.slow)
        if tier == "fast" and ("slow" in item.keywords or "colab" in item.keywords):
            item.add_marker(pytest.mark.skip(reason=f"{'colab' if 'colab' in item.keywords else 'slow'} tier "
                                                    f"(run with --tier slow / all)"))
        elif tier == "slow" and "colab" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="colab tier (run with --tier all on Colab)"))


def pytest_report_header(config):
    return f"qiraati test tier: {config.getoption('--tier') or _default_tier()}"
