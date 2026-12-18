"""Hafs v1 freeze: the Stage 3 outputs, the Hafs profiles, the golden-ayat slots and the model-free v1 response must
match baselines/hafs_v1/ exactly. A failure here means a change reached Hafs; if it was intended and reviewed,
re-freeze with `python scripts/freeze_hafs.py --force` and commit the baseline diff with the change."""
import json

import pytest

from tajweed_eval.eval import freeze as fz

pytestmark = pytest.mark.skipif(not fz.MANIFEST.exists(), reason="no Hafs baseline: run scripts/freeze_hafs.py")


def _manifest():
    return fz.read_json(fz.MANIFEST)


@pytest.mark.parametrize("rel", fz.FROZEN_FILES)
def test_frozen_file_unchanged(rel):
    assert (fz.REPO / rel).exists(), f"{rel} is missing"
    assert fz.sha256_lf(fz.REPO / rel) == _manifest()["files"][rel], f"{rel} changed since the Hafs freeze"


def test_every_frozen_file_is_in_the_manifest():
    assert set(_manifest()["files"]) == set(fz.FROZEN_FILES)


def test_headline_metrics_unchanged():
    m = _manifest()["headline_metrics"]
    assert fz.headline_metrics() == m
    a = m["all"]                                       # the published Stage 3 numbers, as a readable cross-check
    assert (a["speakers"], a["n_ok"], a["n_err"]) == (159, 1121, 310)
    assert a["AUC"] == pytest.approx(0.9703, abs=5e-5) and a["FR"] == pytest.approx(0.0062, abs=5e-5)


def test_frozen_judge_is_the_hafs_judge():
    """judge.json carries no profile field (it predates judge_info), so tie it to the Hafs run by what it does carry:
    the benchmark and the row count of the Stage 3 summary whose recitation_profile is hafs_shatibiyya."""
    info = json.loads((fz.REPO / "notebooks/stage3_out/judge.json").read_text(encoding="utf-8"))["info"]
    m = _manifest()
    assert m["recitation_profile"] == "hafs_shatibiyya"
    assert info["benchmark"] == "qdat_bench 5:109"
    assert info["n_rows"] == m["headline_metrics"]["all"]["n_ok"] + m["headline_metrics"]["all"]["n_err"]
    assert info.get("recitation_profile", "hafs_shatibiyya") == "hafs_shatibiyya"


def test_hafs_profiles_unchanged():
    assert fz.profile_snapshot() == fz.read_json(fz.PROFILE_SNAPSHOT)


def test_golden_ayat_slots_unchanged():
    want, got = fz.read_json(fz.SLOT_SNAPSHOT), fz.slot_snapshot()
    assert set(got) == set(want)
    for key in want:
        g, w = {s[0]: s for s in got[key]}, {s[0]: s for s in want[key]}
        assert set(g) == set(w), f"{key}: slots added {sorted(set(g) - set(w))}, removed {sorted(set(w) - set(g))}"
        assert g == w, f"{key}: allowed/expected values changed"


def test_model_free_v1_response_unchanged():
    """The synthetic 85:1 reading through Service (no acoustic model) must still give the golden v1 response."""
    from tajweed_eval.eval.test_v1 import _demo_response, _normalise
    golden = fz.REPO / "tajweed_eval/eval/golden/api_v1_demo.json"
    assert json.loads(json.dumps(_normalise(_demo_response()))) == json.loads(golden.read_text(encoding="utf-8"))
