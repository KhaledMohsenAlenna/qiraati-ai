"""The product layer added on top of the pipeline: GoP, the integrity / pause fixes, the Shu'bah plugin, the
reading-aware engine (synthetic posteriors: no model) and the web API."""
from __future__ import annotations

import io
import json
import math
import wave as wavmod

import numpy as np
import pandas as pd
import pytest

# ------------------------------------------------------------------------------------------------ GoP

def test_token_gop_is_zero_for_the_best_token_and_negative_otherwise():
    from tajweed_eval.acoustic.gop import gop_score, token_gop
    lp = np.log(np.array([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.1, 0.3, 0.6]]))     # blank = 0
    path = np.array([1, 0, 3])                                                       # token 0 at t0, token 1 at t2
    g = token_gop(lp, path, [1, 1], blank=0)
    assert g[0] == pytest.approx(0.0) and g[1] == pytest.approx(math.log(0.3 / 0.6))
    assert gop_score(0.0) == 100.0 and gop_score(math.log(0.5)) == pytest.approx(50.0)
    assert math.isnan(gop_score(float("nan"))) and np.isnan(token_gop(lp, path, [1, 1, 2], 0)[2])


# ------------------------------------------------------------------------------------------------ integrity / pauses

def test_strip_bleed_drops_only_the_neighbours_sound():
    from tajweed_eval.features.integrity import strip_bleed
    exp = "وَمَاااااا"
    assert strip_bleed("وَمَااااء", exp, prev_tail="نَ", next_head="ءُ") == "وَمَاااا"      # next word's hamza
    assert strip_bleed("نوَمَااا", exp, prev_tail="ِن", next_head="ءُ") == "وَمَااا"        # previous word's noon
    assert strip_bleed("وَمَااااء", exp, prev_tail="نَ", next_head="بِ") is None              # not the neighbour
    assert strip_bleed("وَنَااا", exp, prev_tail="نَ", next_head="ءُ") is None                # a real substitution


def test_assign_pauses_takes_a_word_whose_end_was_stretched_into_the_pause():
    from tajweed_eval.acoustic.passage import assign_pauses
    ends = {0: 1.0, 1: 2.0, 2: 4.2, 3: 5.0}
    assert assign_pauses([(2.1, 2.6)], ends) == (1,)                 # end near the pause start, as before
    assert assign_pauses([(3.0, 4.1)], ends) == (2,)                 # end inside the pause (+ tolerance)
    assert assign_pauses([(6.0, 7.0)], ends) == ()                   # trailing silence: no word


def test_load_wave_paths_bytes_and_errors(tmp_path):
    from tajweed_eval.runner.stage2 import load_wave
    sr, x = 8000, (0.2 * np.sin(np.linspace(0, 200, 8000))).astype(np.float32)
    buf = io.BytesIO()
    with wavmod.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.repeat((x * 32767).astype("<i2")[:, None], 2, 1).tobytes())
    p = tmp_path / "a.wav"; p.write_bytes(buf.getvalue())
    a, b = load_wave({"bytes": buf.getvalue(), "path": "a.wav"}), load_wave({"bytes": None, "path": str(p)})
    assert a.dtype == np.float32 and a.ndim == 1 and len(a) == 16000 and np.allclose(a, b)
    with pytest.raises(ValueError):
        load_wave({"bytes": None, "path": None})


# ------------------------------------------------------------------------------------------------ ahkam

def test_every_rule_has_a_bilingual_hukm():
    from qiraati import ahkam
    from tajweed_eval.rules import Rule
    for r in Rule:
        h = ahkam.hukm(r.value)
        assert h["name_ar"] and h["name_en"] and h["tip_ar"] and h["tip_en"] and h["category"] in ahkam.CATEGORIES
    for r in ("warsh.naql", "shuba.farsh", "shuba.idraj", "shuba.imala"):
        assert ahkam.hukm(r)["rule"] == r


def test_expected_and_recited_text():
    from qiraati import ahkam
    assert ahkam.expected_text({"measure": "duration", "allowed": "[4, 5]"}) == "4 / 5 counts"
    assert ahkam.expected_text({"measure": "duration", "allowed": "[6]"}, "ar") == "٦ حركات"
    sifa = {"measure": "sifa", "rule": "tafkheem", "p_canonical": 0.1}
    assert ahkam.recited_text(sifa) == "light" and ahkam.recited_text({**sifa, "p_canonical": 0.9}) == "heavy"
    ident = {"measure": "identity", "allowed": '["shuba"]', "dll_hafs": 12.0}
    assert ahkam.recited_text(ident) == "Hafs's form" and ahkam.recited_text({**ident, "dll_hafs": -3.0}) == "Shu'bah's form"


# ------------------------------------------------------------------------------------------------ Shu'bah

def test_shuba_is_registered_drill_only():
    from qiraati import registry
    s = registry.get("shuba")
    assert s.name == "shuba_shatibiyya" and s.maturity == "uncalibrated_drill_only" and s.profile is not None
    keys = {getattr(k, "id", getattr(k, "value", str(k))) for k in s.profile.allowed}
    assert {"shuba.farsh", "shuba.idraj", "shuba.imala"} <= keys, sorted(map(str, keys))[-5:]


def test_farsh_edits_apply_exactly_and_fail_loudly():
    pytest.importorskip("quran_transcript")
    from qiraati.readings.shuba_shatibiyya import farsh
    from qiraati.readings.shuba_shatibiyya.text import hafs_text
    text, edits = farsh.apply(hafs_text(48, 10), 48, 10)
    assert [e.word for e in edits] == [20] and text.split()[20] == "عَلَيْهِ"
    text, _ = farsh.apply(hafs_text(75, 27), 75, 27)
    assert farsh.SAKT_MARK not in text
    with pytest.raises(farsh.FarshMismatch):
        farsh.apply(hafs_text(48, 11), 48, 10)


# ------------------------------------------------------------------------------------------------ engine

def test_canonical_names_and_errors():
    from qiraati.engine import EngineError, canonical
    assert canonical("hafs") == "hafs_shatibiyya" and canonical("Warsh") == "warsh_azraq"
    assert canonical("shuba") == "shuba_shatibiyya" and canonical("AUTO") == "auto"
    with pytest.raises(EngineError):
        canonical("qalun")


def test_condition_offset_trims_and_reports_the_lead():
    from qiraati.engine import condition_offset
    sr = 16000
    x = np.zeros(5 * sr, np.float32); x[2 * sr:3 * sr] = 0.3 * np.sin(np.arange(sr) * 0.05)
    w, off = condition_offset(x)
    assert off == pytest.approx(1.5, abs=0.02) and len(w) == pytest.approx(2 * sr, abs=0.05 * sr)


def test_sifa_hints_need_both_cues_and_overshoot_needs_a_wider_margin():
    from qiraati.engine import _measured_hints
    items = [
        {"slot_id": "a", "measure": "sifa", "hint": "likely_needs_correction", "decision": "practice_hint", "graded": False},
        {"slot_id": "b", "measure": "sifa", "hint": "likely_needs_correction", "decision": "practice_hint", "graded": False},
        {"slot_id": "c", "measure": "duration", "decision": "uncertain", "guarantee_tier": "provisional"},
        {"slot_id": "d", "measure": "duration", "decision": "uncertain", "guarantee_tier": "provisional"},
    ]
    v = pd.DataFrame([
        {"slot_id": "a", "tafkheem_frac": 0.2, "f2_contrast_z": float("nan")},
        {"slot_id": "b", "tafkheem_frac": 0.1, "f2_contrast_z": 1.2},
        {"slot_id": "c", "allowed": "[6]", "measure": "duration"},
        {"slot_id": "d", "allowed": "[2]", "measure": "duration"},
    ])
    import tajweed_eval.service.feedback_ar as fb
    est = {"c": 8.0, "d": 0.4}
    orig = fb.madd_estimate
    fb.madd_estimate = lambda r: est[r["slot_id"]]
    try:
        _measured_hints(items, v)
    finally:
        fb.madd_estimate = orig
    assert items[0]["decision"] == "uncertain" and items[0]["reason_code"] == "single_cue"
    assert items[1]["hint"] == "likely_needs_correction"                          # both cues: kept
    assert items[2]["decision"] == "uncertain"                                    # 6 -> 8: within overshoot margin
    assert items[3]["hint"] == "likely_needs_correction"                          # 2 -> 0.4: undershoot


def test_a_reading_variant_replaces_a_lahn_flag():
    from qiraati.engine import _variation_over_lahn
    api = {"items": [{"slot_id": "f", "rule": "shuba.farsh", "word_index": 20, "reason_code": "lahn_jali",
                      "decision": "not_assessed"},
                     {"slot_id": "g", "rule": "shuba.farsh", "word_index": 7, "reason_code": "lahn_jali",
                      "decision": "not_assessed"}],
           "integrity": [{"word_index": 20}, {"word_index": 7}, {"word_index": 3}]}
    v = pd.DataFrame([{"slot_id": "f", "p_canonical": 0.01}, {"slot_id": "g", "p_canonical": 0.5}])
    _variation_over_lahn(api, v)
    assert api["items"][0]["hint"] == "likely_needs_correction" and api["items"][0]["decision"] == "practice_hint"
    assert api["items"][1]["decision"] == "not_assessed"                          # ambiguous: lahn stays
    assert [x["word_index"] for x in api["integrity"]] == [7, 3]


def _tone(sec=4.0, sr=16000):
    t = np.arange(int(sec * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 140 * t) * ((t > 0.6) & (t < sec - 0.6))
            + 0.001 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


@pytest.fixture(scope="module")
def synth_engine(tmp_path_factory):
    pytest.importorskip("quran_transcript")
    from qiraati.engine import Engine
    return Engine(backend="synthetic", cache_dir=tmp_path_factory.mktemp("qc"))


def test_engine_detects_shuba_and_explains_the_farsh_point(synth_engine):
    r = synth_engine.assess(_tone(), 48, 10, "auto")
    # synthetic posteriors come from the Hafs phonemes (auto starts from Hafs): Hafs must win, and the deciding
    # point is the farsh word
    d = r["detection"]
    assert r["reading_used"] == "hafs_shatibiyya" and d["distinguishable"] and d["posterior"]["hafs_shatibiyya"] > 0.9
    assert any("لَيهُ" in p["best"] and "لَيهِ" in p["other"] for p in d["points"])
    r2 = synth_engine.assess(_tone(), 48, 10, "shuba")
    farsh = [i for i in r2["items"] if i["rule"] == "shuba.farsh"]
    assert farsh and farsh[0]["word_index"] == 20 and farsh[0]["rule_name_en"] and farsh[0]["tip_ar"]
    assert all(i["state"] != "needs_correction" for i in r2["items"] if "." in i["rule"])   # drill-only: never red
    assert r2["notes"][0].startswith("DEMO") and r2["metrics"]["gop_score"] is not None


def test_engine_warsh_numbering_and_response_shape(synth_engine):
    from qiraati.engine import EngineError
    r = synth_engine.assess(_tone(), 2, 3, "warsh")
    assert r["reading_used"] == "warsh_azraq" and r["reading_sura"] == 2 and r["reading_aya"] == 3
    assert {"text", "words", "items", "metrics", "detection", "audio_offset_s", "ayah_mismatch"} <= set(r)
    assert all(set(w) >= {"text", "t_start", "gop_score", "severity"} for w in r["words"])
    assert all(seg["text"] for t in r["text"] for seg in t["segments"])
    with pytest.raises(EngineError):
        synth_engine.assess(_tone(), 2, 286, "warsh")                             # Madani al-Baqarah has 285


# ------------------------------------------------------------------------------------------------ web

@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    pytest.importorskip("fastapi"); pytest.importorskip("quran_transcript"); pytest.importorskip("httpx")
    monkeypatch_module.setenv("QIRAATI_BACKEND", "synthetic")
    monkeypatch_module.setenv("QIRAATI_CACHE", str(tmp_path_factory.mktemp("web")))
    from fastapi.testclient import TestClient
    from qiraati.web.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _wav_bytes(x, sr=16000):
    buf = io.BytesIO()
    with wavmod.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def test_web_read_endpoints(client):
    h = client.get("/api/health").json()
    assert h["ok"] and h["engine"]["model"] == "synthetic"
    assert [r["name"] for r in client.get("/api/readings").json()["readings"]] == \
        ["hafs_shatibiyya", "warsh_azraq", "shuba_shatibiyya"]
    s = client.get("/api/surahs").json()["surahs"]
    assert len(s) == 114 and s[1]["ayat"] == 286 and s[1]["ayat_warsh"] == 285
    a = client.get("/api/ayah", params={"sura": 2, "aya": 3, "reading": "warsh_azraq"}).json()
    assert a["equivalent"] == {"numbering": "kufan", "ayat": [[2, 4]]} and len(a["words"]) == 12
    assert client.get("/api/ayah", params={"sura": 1, "aya": 9}).status_code == 422
    rules = client.get("/api/rules", params={"reading": "warsh"}).json()
    ids = {r["rule"] for r in rules["rules"]}
    assert "warsh.naql" in ids and not any(i.startswith("shuba.") for i in ids) and rules["madd_matrix"]
    page = client.get("/").text
    assert "app.js?v=" in page and client.get("/static/app.css").status_code == 200


def test_web_assess_and_errors(client):
    ok = client.post("/api/assess", data={"sura": 112, "aya": 1, "reading": "auto"},
                     files={"audio": ("r.wav", _wav_bytes(_tone()), "audio/wav")})
    assert ok.status_code == 200, ok.text
    r = ok.json()
    assert r["reading_used"] == "hafs_shatibiyya" and r["audio_duration_s"] == pytest.approx(4.0, abs=0.01)
    json.dumps(r, allow_nan=False)                                                  # strict JSON: no NaN leaks
    bad = client.post("/api/assess", data={"sura": 1, "aya": 1}, files={"audio": ("x.wav", b"not audio", "audio/wav")})
    assert bad.status_code == 415
    short = client.post("/api/assess", data={"sura": 1, "aya": 1}, files={"audio": ("s.wav", _wav_bytes(_tone(0.2)), "audio/wav")})
    assert short.status_code == 422
    wrong = client.post("/api/assess", data={"sura": 1, "aya": 1, "reading": "qalun"},
                        files={"audio": ("r.wav", _wav_bytes(_tone()), "audio/wav")})
    assert wrong.status_code == 422 and "qalun" in wrong.json()["detail"]
