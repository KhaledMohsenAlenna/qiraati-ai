"""Warsh plumbing toward calibration, on synthetic audio: hypothesis / family hooks (Warsh-only; Hafs untouched),
riwayah-scoped cache keys and stop scoring, the AcousticBackend seam with its alignment guard, the Warsh Stage 2
runner, the (recording_id, slot_id) label join, and calibrate_warsh's refusals. Synthetic numbers are never evidence."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qiraati.backends import (MuaalemBackend, SyntheticBackend, alignment_guard, get_backend, min_frames,
                              register_backend)
from qiraati.readings.warsh_azraq import text as wt
from qiraati.readings.warsh_azraq.tagger import register
from tajweed_eval.rules import WARSH_AZRAQ, Rule
from tajweed_eval.rules.extended import tag_all


def _manifest(n_readers=3, ages=(30, 9, 40)):
    rec = [(f"r{2 * i + j}", f"s{i}", key, ages[i % len(ages)]) for i in range(n_readers)
           for j, key in enumerate(("2:5", "23:1"))]
    return pd.DataFrame({"recording_id": [r[0] for r in rec], "speaker_id": [r[1] for r in rec],
                         "ayah_key": [r[2] for r in rec], "audio_path": ["x.wav"] * len(rec),
                         "wajh_badal": [4] * len(rec), "age": [r[3] for r in rec]})


@pytest.fixture(scope="module")
def stage2(tmp_path_factory):
    from qiraati.warsh_stage2 import run_warsh_stage2
    out = tmp_path_factory.mktemp("warsh") / "run"
    man = _manifest()
    res = run_warsh_stage2(man, SyntheticBackend(), out, load_audio=lambda p: np.zeros(1600, np.float32))
    return man, res


# ------------------------------------------------------------------------------------------- hooks
def test_hooks_refuse_core_rules_and_leave_hafs_families_alone():
    from tajweed_eval.judge.scorers import FAMILY_OF, family
    from tajweed_eval.rules.dispatch import register_family, register_hypotheses
    register()
    with pytest.raises(ValueError):
        register_hypotheses("madd_badal", lambda *a: {})
    with pytest.raises(ValueError):
        register_family("ikhfa", "madd")
    with pytest.raises(ValueError):
        register_family("warsh.naql", "no_such_family")
    for r in Rule:                                        # every Hafs rule scores exactly as before
        want = "madd" if r.value.startswith("madd_") else FAMILY_OF.get(r.value, "other")
        assert family(r.value) == want
    assert family("warsh.silat_mim_jam") == family("warsh.leen_mahmuz") == "madd"
    assert family("warsh.naql") == family("warsh.ra") == "other"


def _edits(s, a, rule):
    from tajweed_eval.features.extended import identity_edits
    from tajweed_eval.features.extract import span_in_layer
    from tajweed_eval.features.hypotheses import slot_edits
    ref = wt.build_warsh_drill_reference(s, a, phonetize=True)
    L = ref.phonetic[0]
    x = next(x for x in tag_all(ref, profile=WARSH_AZRAQ) if x.rule.value == rule)
    e = (slot_edits(x, L.phonemes, span_in_layer(ref, L, x.units)) if x.measure.value == "duration"
         else identity_edits(x, ref, L))
    return {k: (L.phonemes[v[0]:v[1]], v[2]) for k, v in e.items()}


def test_warsh_hypotheses_tier_a_and_b():
    e = _edits(2, 5, "warsh.silat_mim_jam")
    assert list(e)[0] == "len_6" and e["len_2"][1] == "ۥ" * 2 and e["len_4"][1] == "ۥ" * 4
    e = _edits(2, 19, "warsh.leen_mahmuz")
    assert list(e)[0] == "len_4" and set(e) == {"len_4", "len_1", "len_6"}
    assert _edits(23, 1, "warsh.naql") == {"naql": ("دَ", "دَ"), "tahqiq": ("دَ", "دءَ")}
    assert _edits(2, 2, "warsh.ibdal") == {"ibdal": ("ۥۥ", "ۥۥ"), "tahqiq": ("ۥۥ", "ء")}


def test_deferred_rules_have_no_hypotheses():
    from tajweed_eval.features.hypotheses import _READING_HYPOTHESES
    register()
    assert not {"warsh.ra", "warsh.lam_taghliz", "warsh.taqlil", "warsh.hamzatain"} & set(_READING_HYPOTHESES)


# ------------------------------------------------------------------------------------------- cache, backends
def test_reading_cache_key_is_scoped_and_hafs_key_unchanged():
    from tajweed_eval.cache import cache_key, reading_cache_key, rules_version
    k = reading_cache_key("ab12", "warsh", "m@1")
    assert k == f"ab12:warsh:m@1:{rules_version()}" and k != cache_key("ab12", "m@1")
    assert cache_key("ab12", "m@1") == f"ab12:m@1:{rules_version()}"           # the Hafs format, as before
    with pytest.raises(ValueError):
        reading_cache_key("ab12", "hafs", "m@1")


def test_backend_seam():
    with pytest.raises(ValueError):
        MuaalemBackend("hafs", model_ref_fn=lambda r, l: None)
    mb = MuaalemBackend("warsh", model_ref_fn=lambda r, l: None, cache_root="stage2_cache")
    assert mb.cache_dir.parts[-2] == "warsh" and "muaalem-model-v3_2" in mb.backend_id     # its own namespace
    with pytest.raises(ValueError):
        register_backend(SyntheticBackend(riwayah="hafs"))
    with pytest.raises(LookupError):
        get_backend("qalun")
    assert min_frames("ab") == 2 and min_frames("ۥۥۥۥۥۥ") == 11


def test_alignment_guard_rejects_a_reader_too_fast_to_align():
    ref = wt.build_warsh_drill_reference(2, 5, phonetize=True)
    L = ref.phonetic[0]
    assert not alignment_guard(SyntheticBackend(frames_per_token=1.0).posteriors(None, ref, L), L.phonemes).ok
    assert alignment_guard(SyntheticBackend().posteriors(None, ref, L), L.phonemes).ok


# ------------------------------------------------------------------------------------------- Stage 2 runner
def test_runner_writes_a_run_folder_with_manifest(stage2):
    man, res = stage2
    folder = res["folder"]
    assert {p.name for p in folder.iterdir()} >= {"MANIFEST.json", "stage2_long.csv", "stage2_clips.csv",
                                                  "stage2_meta.csv", "stage2_summary.json"}
    m = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m["status"] == "ok" and m["profile"] == "warsh_azraq" and m["params"]["backend_id"].startswith("synthetic")
    clips = res["clips"]
    assert (clips["error"] == "").all() and not clips["alignment_rejected"].any()
    assert clips["cache_key"].str.contains(":warsh:synthetic").all()
    assert (clips["waqf_decisions"] == "[]").all()                        # Hafs stops never applied to Warsh


def test_runner_features_per_tier(stage2):
    _, res = stage2
    L = res["long"]
    silah = L[L.rule == "warsh.silat_mim_jam"]
    assert len(silah) == 2 * 3                                             # two silah sites in 2:5, three readers
    assert silah["dll_len_2"].notna().all() and silah["ratio_voiced"].notna().all()
    assert silah["tempo_tier"].notna().all()
    for rule in ("warsh.naql", "warsh.ibdal"):
        assert L[L.rule == rule]["dll_tahqiq"].notna().all()
    for rule in ("warsh.ra", "warsh.lam_taghliz", "warsh.taqlil"):         # tier C: no evidence, never usable
        g = L[L.rule == rule]
        assert g.empty or not g["usable"].any()
    assert (L.riwayah == "warsh").all() and (L.profile == "warsh_azraq").all()


def test_runner_records_alignment_rejections(tmp_path):
    from qiraati.warsh_stage2 import run_warsh_stage2
    res = run_warsh_stage2(_manifest(1).head(1), SyntheticBackend(frames_per_token=1.0), tmp_path / "run",
                           load_audio=lambda p: np.zeros(1600, np.float32))
    assert res["summary"]["alignment_rejected"] == 1 and res["long"].empty
    assert res["clips"]["error"].iloc[0] == "too_fast_for_alignment"


# ------------------------------------------------------------------------------------------- label join, calibration
def _labels(long, rules_extra=()):
    rows = [{"recording_id": r.id, "slot_id": r.slot_id, "rule": r.rule, "label": "correct", "heard": "",
             "annotator": "A", "blind": True} for r in long.itertuples()]
    rows[0] = {**rows[0], "label": "unsure"}
    rows[1] = {**rows[1], "blind": False}
    return pd.DataFrame(rows + list(rules_extra))


def test_join_labels_contract(stage2):
    from qiraati.warsh_stage2 import join_labels
    man, res = stage2
    long = res["long"]
    rows = join_labels(long, res["clips"], man, _labels(long))
    assert len(rows) == len(long[~long.rule.isin({"warsh.ra", "warsh.lam_taghliz", "warsh.taqlil",
                                                   "warsh.hamzatain"})]) - 2      # unsure + not blind dropped
    assert not {"warsh.ra", "warsh.lam_taghliz", "warsh.taqlil", "warsh.hamzatain"} & set(rows.rule)
    assert set(rows.band) == {"adult", "child"} and rows.speaker.nunique() == 3
    assert {"correct", "speaker", "age", "label", "clip_tempo_tier"} <= set(rows.columns)
    bad = man.assign(speaker_id=man.recording_id)
    with pytest.raises(ValueError, match="clip ids"):
        join_labels(long, res["clips"], bad, _labels(long))


def test_calibrate_warsh_refuses_deferred_rules_and_clip_speakers(stage2, tmp_path):
    from qiraati import calibration
    from qiraati.readings.warsh_azraq.calibration_plan import SpeakerLeakError
    from qiraati.warsh_stage2 import join_labels
    man, res = stage2
    rows = join_labels(res["long"], res["clips"], man, _labels(res["long"]))
    meta = res["meta"]
    with pytest.raises(ValueError, match="deferred"):
        calibration.calibrate_warsh(res["long"], res["clips"], meta, out_dir=tmp_path, k=2,
                                    rows=rows.assign(rule="warsh.ra"))
    with pytest.raises(SpeakerLeakError):
        calibration.calibrate_warsh(res["long"], res["clips"], meta, out_dir=tmp_path, k=2,
                                    rows=rows.assign(speaker=rows["id"]))
    assert not any(tmp_path.iterdir())


def test_warsh_split_is_by_reader_and_refuses_clip_ids():
    from qiraati.warsh_stage2 import warsh_split
    from tajweed_eval.eval.split import SplitError
    man = _manifest(10, ages=(30, 35, 9, 41, 50))
    sp = warsh_split(man)
    assert sp["dev"] and not set(sp["dev"]) & set(sp.get("holdout_adults", []))
    with pytest.raises(SplitError):
        warsh_split(man.assign(speaker_id=man.recording_id))
