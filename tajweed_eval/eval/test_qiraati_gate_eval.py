"""Calibration gate, expert reciter replay planning, the evaluation kit, and their web endpoints.

No network: reciter downloads are disabled or replaced by local files; the gate reads artifacts from tmp dirs."""
import io
import json
import wave as wavmod
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
STAGE3 = REPO / "notebooks" / "stage3_out"


# ------------------------------------------------------------------------------------------------ gate

def _hafs_artifact(tmp_path):
    from qiraati import gate
    doc = gate.build("hafs_shatibiyya", "hafs", judge=STAGE3 / "judge.json", report=STAGE3 / "stage3_report.csv",
                     summary=STAGE3 / "stage3_summary.txt", source="qdat_bench", scope="5:109", current_rules="r1")
    return gate.write_atomic(gate.cal_path("hafs", tmp_path), doc)


def test_stage3_metrics_are_read_from_the_frozen_report():
    from qiraati import gate
    m = gate.metrics_from_stage3(STAGE3 / "stage3_report.csv", STAGE3 / "stage3_summary.txt")
    assert m["n_speakers"] == 150 and m["n_rows"] == 1350 and m["clip_false_alarm_hi"] == pytest.approx(0.08)
    assert 0.95 < m["red_precision"] < 0.97 and all(c["pass"] for c in gate.checks(m).values())
    assert not any(c["pass"] for c in gate.checks(None).values())                  # no evidence fails every check


def test_gate_states_signature_and_tampering(tmp_path):
    from qiraati import gate
    judge = STAGE3 / "judge.json"
    assert gate.evaluate("hafs_shatibiyya", "hafs", root=tmp_path).status == gate.UNVERIFIED     # no artifact
    p = _hafs_artifact(tmp_path)
    kw = dict(judge_path=judge, judge_rules="r1", current_rules="r1", root=tmp_path)
    st = gate.evaluate("hafs_shatibiyya", "hafs", **kw)
    assert st.status == gate.CALIBRATING and st.reasons == ["awaiting reviewer sign-off"]
    drift = gate.evaluate("hafs_shatibiyya", "hafs", **{**kw, "current_rules": "r2"})
    assert any("rerun Stage 2/3" in r for r in drift.reasons)
    gate.sign(p, "Test Reviewer", "teacher", "checked the out-of-fold report")
    st = gate.evaluate("hafs_shatibiyya", "hafs", **kw)
    assert st.verified and st.signed_by == "Test Reviewer"
    assert gate.evaluate("hafs_shatibiyya", "hafs", **{**kw, "judge_path": STAGE3 / "stage3_summary.txt"}).status \
        == gate.CALIBRATING                                                        # another judge file
    doc = json.loads(p.read_text("utf-8"))
    doc["metrics"]["red_precision"] = 0.999                                       # edited after the signature
    p.write_text(json.dumps(doc), "utf-8")
    st = gate.evaluate("hafs_shatibiyya", "hafs", **kw)
    assert not st.verified and "the artifact changed after it was signed" in st.reasons


def test_a_signature_cannot_override_failing_evidence(tmp_path):
    from qiraati import gate
    doc = gate.build("warsh_azraq", "warsh", judge=None, report=None, summary=None, source="none", scope="",
                     current_rules="r1")
    p = gate.write_atomic(gate.cal_path("warsh", tmp_path), doc)
    with pytest.raises(ValueError, match="failing checks"):
        gate.sign(p, "Someone", "", "looks fine")
    st = gate.evaluate("warsh_azraq", "warsh", root=tmp_path)
    assert st.status == gate.UNVERIFIED and st.reasons[0].startswith("no labelled evidence")


def test_apply_demotes_red_unless_strict_and_verified():
    from qiraati import gate

    def payload():
        items = [{"index": 0, "state": "needs_correction", "decision": "needs_correction", "graded": True},
                 {"index": 1, "state": "likely_needs_correction"}]
        words = [{"index": 0, "severity": 4}, {"index": 1, "severity": 3}]
        text = [{"index": 0, "segments": [{"text": "x", "state": "needs_correction"}]}]
        return items, words, text
    ok = gate.GateStatus("hafs_shatibiyya", "hafs", gate.VERIFIED)
    cal = gate.GateStatus("hafs_shatibiyya", "hafs", gate.CALIBRATING, reasons=["awaiting reviewer sign-off"])
    items, words, text = payload()
    g = gate.apply(items, words, text, "strict", ok)
    assert g["strict_active"] and items[0]["state"] == "needs_correction" and words[0]["severity"] == 4
    for policy, st, reason in (("strict", cal, "calibration_gate"), ("practice", ok, "practice_policy")):
        items, words, text = payload()
        g = gate.apply(items, words, text, policy, st)
        assert not g["strict_active"] and g["demoted"] == 1 and items[0]["reason_code"] == reason
        assert items[0]["state"] == "likely_needs_correction" and not items[0]["graded"]
        assert words[0]["severity"] == 3 and text[0]["segments"][0]["state"] == "likely_needs_correction"
    assert gate.apply(*payload(), "strict", cal)["banner"] == "calibrating"
    with pytest.raises(ValueError):
        gate.apply(*payload(), "zero", ok)


# ------------------------------------------------------------------------------------------------ reciter replay

def test_reference_plan_numbering_fallback_and_switch(monkeypatch):
    pytest.importorskip("quran_transcript")
    from qiraati import reference as R
    assert R.file_key("warsh_azraq", 2, 3) == (2, 4) and R.file_key("warsh_azraq", 55, 63) is None
    p = R.plan("warsh", 55, 63)
    assert not p["available"] and "Warsh ayah" in p["notice_en"]                   # no crash, a notice
    p = R.plan("warsh", 2, 3)
    assert p["available"] and p["matched_reading"] and p["reciter"]["url"].endswith("warsh/warsh_ibrahim_aldosary_128kbps/002004.mp3")
    p = R.plan("shuba", 48, 10)
    assert p["available"] and not p["matched_reading"] and p["source_reading"] == "hafs_shatibiyya"
    assert [i for i, ok in enumerate(p["words_allowed"]) if not ok] == [20]         # عَلَيْهِ: no Hafs clip
    assert all(R.plan("shuba", 112, 1)["words_allowed"])
    monkeypatch.setenv("QIRAATI_REFERENCE_AUDIO", "off")
    assert not R.plan("hafs", 112, 1)["available"]
    with pytest.raises(OSError):
        R.fetch(R.RECITERS["hafs_shatibiyya"][0], 112, 1, Path("does-not-exist"))


# ------------------------------------------------------------------------------------------------ evaluation kit

def test_audio_edits_change_the_length_they_should():
    from qiraati import evalkit as K
    w = np.sin(2 * np.pi * 150 * np.arange(32000) / 16000).astype(np.float32)
    assert len(K.cut(w, 0.5, 1.0)) == pytest.approx(32000 - 8000 - K.XF, abs=2)
    assert len(K.insert_silence(w, 1.0, 0.8)) == pytest.approx(32000 + 12800 - 2 * K.XF, abs=2)
    assert len(K.shorten(w, 0.5, 1.5, 0.2)) == pytest.approx(32000 - 12800 - K.XF, abs=2)
    longer = K.lengthen(w, 0.5, 1.0, 0.6)
    assert len(longer) > 32000 + 0.5 * 16000 and np.isfinite(longer).all()
    seg = w[:1600]
    assert len(K.replace(w, 0.5, 1.0, seg)) == pytest.approx(32000 - 8000 + 1600 - 2 * K.XF, abs=2)


def test_scores_and_summary():
    from qiraati import evalkit as K
    words = lambda flagged, n=5: [{"index": i, "severity": 3 if i in flagged else 0} for i in range(n)]
    rows = [
        {"case": {"id": "c", "kind": "clean", "reading": "hafs_shatibiyya"},
         "res": {"words": words(set()), "metrics": {}, "timings_ms": {"total_ms": 100}}},
        {"case": {"id": "f", "kind": "word_drop", "reading": "hafs_shatibiyya", "target_words": [2], "exclude_words": [1, 3]},
         "res": {"words": words({2, 3}), "metrics": {}, "timings_ms": {"total_ms": 300}}},
        {"case": {"id": "m", "kind": "wrong_ayah", "reading": "hafs_shatibiyya"},
         "res": {"words": words({0, 1}), "ayah_mismatch": True, "timings_ms": {"total_ms": 200}}},
        {"case": {"id": "d", "kind": "detect", "reading": "auto", "base_reading": "warsh_azraq", "expect_reading": "warsh_azraq"},
         "res": {"words": [], "detection": {"distinguishable": False}, "reading_used": "hafs_shatibiyya",
                 "timings_ms": {"total_ms": 50}}},
    ]
    out = [{"case": r["case"], "score": K._score(r["case"], r["res"]), "error": None} for r in rows]
    assert [o["score"]["pass"] for o in out] == [True, True, True, None]
    s = K.summarize(out)
    h = s["per_reading"]["hafs_shatibiyya"]
    assert h["word_tp"] == 1 and h["word_fp"] == 0 and h["word_fn"] == 0 and h["recall"] == 1.0
    assert h["case_accuracy"] == 1.0 and h["latency_ms_p50"] == 200.0 and s["per_reading"]["warsh_azraq"]["n_decided"] == 0


def test_manifest_build_and_run_on_local_clips(tmp_path, monkeypatch):
    pytest.importorskip("quran_transcript")
    from qiraati import evalkit as K, reference as R
    from qiraati.engine import Engine

    def fake_fetch(rec, s, a, root=None):                        # a local "clip" instead of a download
        p = tmp_path / "dl" / f"{rec.key}_{s}_{a}.mp3"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(_wav_bytes(_tone()))                       # WAV bytes; libsndfile sniffs the header
        return p
    monkeypatch.setattr(R, "fetch", fake_fetch)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"clean": [["hafs_shatibiyya", 112, 1], ["warsh_azraq", 55, 63]],
                                "shuba_identical": [[112, 1], [48, 10]], "cross": [], "hafs_extra_reciters": []}))
    man = K.build_manifest(tmp_path / "eval", plan=plan, engine=Engine(backend="synthetic", cache_dir=tmp_path / "c"),
                           faults=False)
    m = json.loads(man.read_text("utf-8"))
    kinds = sorted(c["kind"] for c in m["cases"])
    assert kinds == ["clean", "clean", "detect", "wrong_ayah"] and m["never_tts"]
    assert all(c["license_status"] == "internal_research_only" and c["consent_id"] == "" for c in m["cases"])
    reasons = " ".join(x["reason"] for x in m["skipped"])
    assert "55" in json.dumps(m["skipped"]) and "Hafs-grid" in reasons and "Shu'bah differ" in reasons
    assert {g["rule"] for g in m["needs_recording"]} >= {"letter_kha_qaf", "lam_of_allah", "ghunnah", "qalqalah"}
    out = K.run(man, backend="synthetic", concurrency=False)
    doc = json.loads(out.read_text("utf-8"))
    assert doc["overall"]["n_cases"] == 4 and doc["overall"]["n_errors"] == 0 and doc["backend"] == "synthetic"
    assert doc["overall"]["latency_ms_p50"] is not None and doc["coverage_gaps"]
    assert (tmp_path / "eval" / "eval_cases.jsonl").read_text("utf-8").count("\n") == 4


# ------------------------------------------------------------------------------------------------ web

def _tone(sec=4.0, sr=16000):
    t = np.arange(int(sec * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 140 * t) * ((t > 0.6) & (t < sec - 0.6))
            + 0.001 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


def _wav_bytes(x, sr=16000):
    buf = io.BytesIO()
    with wavmod.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    pytest.importorskip("fastapi"); pytest.importorskip("quran_transcript"); pytest.importorskip("httpx")
    mp = pytest.MonkeyPatch()
    mp.setenv("QIRAATI_BACKEND", "synthetic")
    mp.setenv("QIRAATI_CACHE", str(tmp_path_factory.mktemp("web")))
    mp.setenv("QIRAATI_CAL_DIR", str(tmp_path_factory.mktemp("cal")))
    mp.setenv("QIRAATI_REFERENCE_AUDIO", "off")
    from fastapi.testclient import TestClient
    from qiraati.web.app import app
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_web_gate_reference_and_lan(client):
    g = client.get("/api/gate").json()
    assert set(g["readings"]) == {"hafs_shatibiyya", "warsh_azraq", "shuba_shatibiyya"}
    assert all(v["status"] == "unverified" and not v["verified"] for v in g["readings"].values())
    rd = client.get("/api/readings").json()
    assert rd["policies"] == ["practice", "strict"] and all("gate" in r for r in rd["readings"])
    p = client.get("/api/reference", params={"reading": "warsh", "sura": 55, "aya": 63}).json()
    assert p["available"] is False and p["notice_en"]
    assert client.get("/api/reference/audio", params={"reading": "hafs", "sura": 112, "aya": 1}).status_code == 404
    assert client.get("/api/reference", params={"reading": "auto", "sura": 1, "aya": 1}).status_code == 422
    lan = client.get("/api/lan").json()
    assert {"urls", "https_available", "hint_en", "hint_ar"} <= set(lan)


def test_web_assess_policies(client):
    files = {"audio": ("r.wav", _wav_bytes(_tone()), "audio/wav")}
    for policy in ("practice", "strict"):
        r = client.post("/api/assess", data={"sura": 112, "aya": 1, "reading": "hafs", "policy": policy},
                        files=files).json()
        assert r["policy"] == policy and r["gate"]["policy"] == policy and not r["gate"]["strict_active"]
        assert r["gate"]["banner"] == "unverified"
        assert not any(i["state"] == "needs_correction" for i in r["items"])
        assert all((w.get("severity") or 0) < 4 for w in r["words"])
    bad = client.post("/api/assess", data={"sura": 112, "aya": 1, "policy": "zero"}, files=files)
    assert bad.status_code == 422 and "policy" in bad.json()["detail"]


# ------------------------------------------------------------------------------------------------ recalibration

def test_recal_validates_and_joins_shuba_labels(tmp_path):
    pytest.importorskip("quran_transcript")
    import pandas as pd
    from qiraati import recal
    from qiraati.engine import Engine
    man = pd.DataFrame({"recording_id": [f"r{i}" for i in range(6)], "speaker_id": [f"spk{i}" for i in range(6)],
                        "ayah_key": ["112:1"] * 6, "audio_path": ["x.wav"] * 6, "age_group": ["adult"] * 5 + ["child"],
                        "license_status": ["consented"] * 6, "consent_id": ["c"] * 6})
    assert recal.validate(man) == []
    assert any("reader" in p for p in recal.validate(man.assign(speaker_id=man["recording_id"])))
    assert any("5" in p for p in recal.validate(man.head(3)))
    s2 = recal.stage2("shuba", man, tmp_path / "s2", Engine(backend="synthetic", cache_dir=tmp_path / "c"),
                      load_audio=lambda p: _tone())
    assert s2["summary"]["errors"] == 0 and len(s2["long"]) and (tmp_path / "s2" / "stage2_long.csv").exists()
    slot = s2["long"]["slot_id"].iloc[0]
    rule = s2["long"]["rule"].iloc[0]
    labels = pd.DataFrame({"recording_id": ["r0", "r1", "r2", "r5"], "slot_id": [slot] * 4, "rule": [rule] * 4,
                           "label": ["correct", "error", "unsure", "correct"], "blind": [True, True, True, False]})
    assert recal.validate(man, labels) == []
    rows = recal.join(s2["long"], s2["clips"], man, labels)
    assert sorted(rows["id"]) == ["r0", "r1"] and list(rows["correct"]) == [True, False]   # unsure / non-blind out
    assert set(rows["band"]) == {"adult"} and (rows["label"] == rule).all()
    with pytest.raises(ValueError, match="frozen path"):
        recal.stage3("hafs", None, None, None, rows, tmp_path)
