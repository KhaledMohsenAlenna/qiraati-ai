"""Step 3 / step 4 preparation: the Warsh <-> Hafs ayah numbering map, the strict manifest / labels validator and its
templates, the join / split contract with age groups, and the synthetic dry run of the alignment benchmark."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from qiraati.readings.warsh_azraq import calibration_plan as CP
from qiraati.readings.warsh_azraq import text as wt

REPO = Path(__file__).resolve().parents[2]
EX = REPO / "examples" / "warsh_calibration"


def _csv(name):
    return pd.read_csv(EX / name, dtype=str).fillna("")


def _bench():
    spec = importlib.util.spec_from_file_location("colab_warsh_alignment_bench",
                                                  REPO / "scripts" / "colab_warsh_alignment_bench.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------- numbering
def test_numbering_map_madani_vs_kufan():
    doc = json.loads((REPO / "qiraati/readings/warsh_azraq/sites/warsh_hafs_ayah_map.json").read_text(encoding="utf-8"))
    nmap = doc["map"]
    assert doc["warsh_text_sha256"] == wt.SOURCE["sha256"] and len(nmap) == 6214
    assert nmap["1:1"] == {"hafs": ["1:2"], "same": False}                 # the basmala is not counted
    assert nmap["1:6"]["hafs"] == nmap["1:7"]["hafs"] == ["1:7"]           # Hafs 1:7 is two Warsh ayat
    assert nmap["2:1"]["hafs"] == ["2:1", "2:2"] and nmap["20:1"]["hafs"] == ["20:1", "20:2"]
    assert nmap["23:1"] == {"hafs": ["23:1"], "same": True}
    assert CP.numbering_check("23:1", "23:1") is None and CP.numbering_check("2:5", "2:6") is None
    assert "not the file" in CP.numbering_check("2:5", "2:5")              # same number, different words
    assert "spans" in CP.numbering_check("2:1", "2:1")                     # one Kufan file is not the Warsh ayah
    assert "Madani" in CP.numbering_check("1:8", "1:8")


# ------------------------------------------------------------------------------------------- strict validator
def test_templates_are_valid_only_as_templates():
    man, lab = _csv("manifest_template.csv"), _csv("labels_template.csv")
    assert CP.validate_collection(man, lab, allow_placeholders=True) == []
    assert any("placeholder" in p for p in CP.validate_collection(man, lab))


def _row(**kw):
    base = {"recording_id": "rec001", "speaker_id": "spk_a1", "ayah_key": "23:1", "audio_path": "a.wav",
            "wajh_badal": "4", "age_group": "adult", "source": "natural", "provenance": "own_recording",
            "consent_id": "c-17", "consent_scope": "research;calibration", "license_status": "consented"}
    return {**base, **kw}


def _problems(*rows, labels=None):
    return CP.validate_collection(pd.DataFrame(list(rows)), labels)


@pytest.mark.parametrize("row,expect", [
    (dict(speaker_id="rec001"), "recording_id"),
    (dict(speaker_id="Ahmed Mohamed"), "pseudonymous"),
    (dict(age_group="teen"), "age_group"),
    (dict(source="tts"), "source"),
    (dict(consent_id=""), "own recordings need"),
    (dict(consent_scope="research"), "own recordings need"),
    (dict(provenance="everyayah", license_status="internal_research_only", consent_id="", kufan_file_key="23:1"), None),
    (dict(provenance="everyayah", license_status="internal_research_only", consent_id="x", kufan_file_key="23:1"),
     "never invent"),
    (dict(provenance="mp3quran", license_status="consented", consent_id=""), "internal_research_only"),
    (dict(provenance="everyayah", license_status="internal_research_only", consent_id=""), "kufan_file_key"),
    (dict(provenance="everyayah", license_status="internal_research_only", consent_id="", ayah_key="2:5",
          kufan_file_key="2:5"), "not the file"),
    (dict(ayah_key="2:2-3"), "one Warsh ayah per file"),
    (dict(ayah_key="1:8"), "Madani"),
    (dict(wajh_badal="3"), "wajh_badal"),
    (dict(pace="fast"), "pace"),
])
def test_collection_rules(row, expect):
    probs = _problems(_row(**row), _row(recording_id="rec002", speaker_id="spk_b2"))
    if expect is None:
        assert probs == []
    else:
        assert any(expect in p for p in probs), probs


def test_age_must_agree_with_age_group():
    assert any("age disagrees" in p for p in _problems(_row(age="9", age_group="adult"), _row(recording_id="r2")))
    assert _problems(_row(age="9", age_group="child"), _row(recording_id="r2")) == []


def test_label_slot_ids_must_belong_to_their_recording():
    lab = pd.DataFrame([{"recording_id": "rec001", "slot_id": "warsh:23:1:w0:u1:warsh.naql", "rule": "warsh.naql",
                         "label": "correct", "heard": "", "annotator": "A", "blind": "true"}])
    assert _problems(_row(), labels=lab) == []
    assert any("does not belong" in p for p in _problems(_row(), labels=lab.assign(slot_id="warsh:2:5:w0:u1:warsh.naql")))
    assert any("does not belong" in p for p in _problems(_row(), labels=lab.assign(rule="warsh.ibdal")))
    assert any("not a Warsh slot" in p for p in _problems(_row(), labels=lab.assign(slot_id="hafs:1:1:w0:u0:x")))


def test_calibration_eligible_and_joined_rows():
    lab = _csv("labels_template.csv")
    keep = CP.calibration_eligible(lab)
    kept = lab[keep]
    assert "unsure" not in set(kept.label) and "warsh.ra" not in set(kept.rule)
    assert kept.blind.str.lower().eq("true").all() and len(kept) == 3
    rows = pd.DataFrame({"id": ["r1"], "speaker": ["s1"], "rule": ["madd_muttasil"], "band": ["adult"],
                         "clip_tempo_tier": [2]})
    assert CP.validate_joined(rows) == []
    assert any("tempo_tier" in p for p in CP.validate_joined(rows.assign(clip_tempo_tier=[None])))
    assert any("band" in p for p in CP.validate_joined(rows.assign(band=["unknown"])))
    assert any("deferred" in p for p in CP.validate_joined(rows.assign(rule=["warsh.taqlil"])))


def test_age_group_drives_band_and_split_when_no_age_is_recorded():
    from qiraati.warsh_stage2 import warsh_split
    man = pd.DataFrame([_row(recording_id=f"r{i}", speaker_id=f"spk_{i:02d}",
                             age_group="child" if i < 2 else "adult") for i in range(8)])
    sp = warsh_split(man)
    assert set(sp["holdout_children"]) == {"spk_00", "spk_01"}               # never in dev, never as adults
    children = {"spk_00", "spk_01"}
    assert not children & set(sp["dev"]) and not children & set(sp["holdout_adults"])


# ------------------------------------------------------------------------------------------- benchmark
def test_bench_template_passes_the_bench_and_numbering_checks():
    mod = _bench()
    man = _csv("alignment_bench_everyayah.csv")
    assert mod.validate_bench(man) == [] and mod.numbering_report(man) == []
    wrong = man.assign(kufan_file_key=man.ayah_key)                       # files assumed on the Madani grid
    assert {r["recording_id"] for r in mod.numbering_report(wrong)} >= {"ea_yassin_001002", "ea_dosary_002006"}
    assert any("internal_research_only" in p for p in mod.validate_bench(man.assign(license_status="consented")))


def test_bench_empty_summary_and_decision_do_not_crash():
    """Regression: decision() read summary.age_group on an empty / column-less summary (AttributeError)."""
    mod = _bench()
    empty = mod.summarise(pd.DataFrame(), pd.DataFrame())
    assert list(empty.columns) == list(mod.SUMMARY_COLUMNS) and empty.empty
    assert mod.summarise(pd.DataFrame({"recording_id": ["r1"]}), None).empty           # missing columns
    for summary in (empty, pd.DataFrame()):
        d = mod.decision(summary, [], None, "b", failures=[{"recording_id": "r1", "error": "HTTPError: 404"}],
                         attempted=1)
        assert d["status"] == "no_data" and d["measured"] == 0 and d["failed"] == 1 and d["cohorts"] == []
        assert any("FAILED" in n and "404" in n for n in d["notes"])
        assert any("NO CLIP WAS MEASURED" in n for n in d["notes"])


def _failing(mod, monkeypatch, pattern):
    real = mod.measure_clip

    def measure(rec, *a, **k):
        if pattern in rec["recording_id"]:
            raise ConnectionError(f"could not fetch {rec['recording_id']}")
        return real(rec, *a, **k)
    monkeypatch.setattr(mod, "measure_clip", measure)


def test_bench_all_clips_failing_is_reported_not_empty(tmp_path, monkeypatch):
    mod = _bench()
    _failing(mod, monkeypatch, "syn_")                                     # every clip fails to fetch
    res = mod.main(["--synthetic", "--out", str(tmp_path / "bench")])
    d = res["decision"]
    assert d["status"] == "no_data" and d["measured"] == 0 and d["failed"] == d["attempted"] == 12
    assert res["summary"].empty and list(res["summary"].columns) == list(mod.SUMMARY_COLUMNS)
    md = (res["folder"] / "decision.md").read_text(encoding="utf-8")
    assert "no_data" in md and "## Failures" in md and "ConnectionError" in md
    assert json.loads((res["folder"] / "decision.json").read_text(encoding="utf-8"))["failed"] == 12


def test_bench_partial_failures_keep_the_rest(tmp_path, monkeypatch):
    mod = _bench()
    _failing(mod, monkeypatch, "syn_child_2")                              # one reader's clips fail
    res = mod.main(["--synthetic", "--out", str(tmp_path / "bench")])
    d = res["decision"]
    assert d["status"] == "partial" and d["failed"] == 2 and d["measured"] > 0
    assert set(res["summary"].age_group) == {"adult", "child"}             # the other child still reported


def test_bench_synthetic_dry_run(tmp_path):
    mod = _bench()
    res = mod.main(["--synthetic", "--out", str(tmp_path / "bench")])
    s, folder = res["summary"], res["folder"]
    assert set(s.age_group) == {"adult", "child"}                          # cohorts reported apart
    rej = res["clips"][res["clips"].alignment_rejected.astype(bool)]
    assert list(rej.recording_id) == ["syn_fast_1_2_5"]                    # the fast reader on the long ayah (23:1
    assert int(s.rejected.sum()) == 1 and "too fast" in " ".join(res["decision"]["notes"])   # still fits its frames)
    ok = s[s.tempo_tier != "rejected"]
    assert ok.boundary_mae_s_median.notna().all() and ok.align_ll_per_frame_median.notna().all()
    assert (res["clips"].dropna(subset=["cache_key"]).cache_key.str.contains(":warsh:synthetic")).all()
    assert {p.name for p in folder.iterdir()} >= {"bench_clips.csv", "bench_madd.csv", "bench_summary.csv",
                                                  "decision.md", "decision.json", "MANIFEST.json"}
    assert json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["status"] == "ok"
    madd = res["madd"]
    assert {"warsh.silat_mim_jam"} <= set(madd.rule) and madd.harakat.notna().all()
