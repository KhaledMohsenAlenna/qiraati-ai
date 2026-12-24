"""Warsh / Shu'bah data readiness: dataset catalogue and licensing, the intake manifest (reference vs learner vs
synthetic), audio inspection, speaker-disjoint splits, labelled coverage, the blind slot sheet, reference verification,
the registry ceiling of the calibration gate (hints only for uncalibrated readings), the per-speaker madd-style
normaliser and version sync. No network, no model: audio is generated here, the engine runs on synthetic posteriors."""
import json
import re
import wave as wavmod
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
STAGE3 = REPO / "notebooks" / "stage3_out"
TEMPLATES = REPO / "examples" / "datasets"


def _tone(sec=4.0, sr=16000):
    """A voiced tone with silence at both ends (the pre-flight gate needs both)."""
    t = np.arange(int(sec * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 140 * t) * ((t > 0.6) & (t < sec - 0.6))
            + 0.001 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


def _wav(path: Path, seconds=1.0, sr=16000, channels=1):
    x = (np.clip(_tone(seconds, sr), -1, 1) * 32767).astype("<i2") if seconds >= 2 else \
        (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * sr)) / sr) * 32767).astype("<i2")
    x = np.repeat(x[:, None], channels, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wavmod.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(sr); w.writeframes(x.tobytes())
    return path


def _row(**kw):
    base = {"recording_id": "r1", "speaker_id": "spk_001", "reading": "shuba_shatibiyya", "ayah_key": "48:10",
            "audio_path": "a.wav", "source_type": "learner", "dataset_id": "own_recording", "license": "consented",
            "label_status": "labelled", "age_group": "adult", "consent_id": "c_001"}
    return {**base, **kw}


# ------------------------------------------------------------------------------------------------ versions

def test_version_sync():
    import tomllib
    import qiraati
    import tajweed_eval
    py = tomllib.loads((REPO / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    assert qiraati.__version__ == tajweed_eval.__version__ == py
    pytest.importorskip("fastapi")
    from qiraati.web.app import app
    assert app.version == tajweed_eval.__version__


# ------------------------------------------------------------------------------------------------ catalogue

def test_catalog_gates_licences_and_learner_labels():
    from qiraati import datasets as D
    qud = D.CATALOG["QUD-Technologies/quranic-universal-ayahs"]
    assert qud.access == "gated" and qud.verdict == "optional_manual" and "shuba" in qud.riwayat
    for d in D.CATALOG.values():
        if d.license in ("not stated", "unknown") and d.source not in ("own", "everyayah"):
            assert d.verdict == "excluded", d.id                         # no licence -> never used
        if d.verdict == "selected" and d.source in ("huggingface", "kaggle"):
            assert d.access == "open" and d.license in ("apache-2.0", "CC0-1.0"), d.id
    # no audited dataset holds labelled learner errors for Warsh or Shu'bah: only our own consented recordings
    assert D.learner_label_sources("warsh") == ["own_recording"]
    assert D.learner_label_sources("shuba") == ["own_recording"]


# ------------------------------------------------------------------------------------------------ manifest

def test_templates_are_valid_but_refused_as_data():
    pytest.importorskip("quran_transcript")
    from qiraati import datasets as D
    m = D.load_manifest(TEMPLATES / "intake_manifest_template.csv")
    labels = pd.read_csv(TEMPLATES / "labels_template.csv", dtype=str).fillna("")
    assert D.validate_manifest(m, allow_placeholders=True) == []
    assert any("placeholder" in p for p in D.validate_manifest(m))
    assert D.validate_labels(None, m, labels) == []
    # the template's slot ids are real slots of those ayat (text tagger, as annotators see them)
    for reading, key in (("warsh", "23:1"), ("shuba", "48:10")):
        s, a = (int(x) for x in key.split(":"))
        sheet = set(D.slot_sheet(reading, s, a)["slot_id"])
        mine = {x for x in labels["slot_id"] if x.split(":")[1:3] == key.split(":")}
        assert mine and mine <= sheet


def test_label_status_defaults_to_unlabelled():
    from qiraati import datasets as D
    df = pd.DataFrame([_row()]).drop(columns=["label_status"])
    assert D.with_defaults(df)["label_status"].tolist() == ["unlabelled"]
    df = pd.DataFrame([_row(label_status="")])
    assert D.with_defaults(df)["label_status"].tolist() == ["unlabelled"]


@pytest.mark.parametrize("row,needle", [
    (dict(dataset_id="Buraaq/quran-audio-text-dataset", source_type="reference", license="not stated",
          label_status="unlabelled", consent_id=""), "excluded"),
    (dict(dataset_id="QUD-Technologies/quranic-universal-ayahs", source_type="reference", license="qua-dataset-1.0",
          label_status="unlabelled", consent_id=""), "manual research only"),
    (dict(dataset_id="zaibihsn/Quranic-Recitation-Data", license="apache-2.0"), "learner rows must come from own"),
    (dict(dataset_id="zaibihsn/Quranic-Recitation-Data", source_type="reference", license="apache-2.0",
          consent_id=""), "only learner rows can be label_status=labelled"),
    (dict(dataset_id="zaibihsn/Quranic-Recitation-Data", source_type="reference", license="apache-2.0",
          label_status="unlabelled"), "EMPTY consent_id"),
    (dict(dataset_id="zaibihsn/Quranic-Recitation-Data", source_type="reference", license="mit",
          label_status="unlabelled", consent_id=""), "disagrees with the audited"),
    (dict(consent_id=""), "need a consent_id"),
    (dict(source_type="synthetic", label_status="unlabelled", consent_id=""), "synthetic_fixture"),
    (dict(dataset_id="somewhere/unknown"), "not in qiraati.datasets.CATALOG"),
    (dict(speaker_id="r1"), "speakers are readers"),
    (dict(speaker_id="Ahmed Ali"), "pseudonymous"),
    (dict(source_type="teacher"), "source_type must be one of"),
    (dict(ayah_key="48:99"), "not in the shuba_shatibiyya count"),
    (dict(reading="warsh_azraq", ayah_key="23:1"), "wajh_badal"),
    (dict(reading="warsh_azraq", ayah_key="55:63", source_type="reference", dataset_id="everyayah",
          license="not stated", label_status="unlabelled", consent_id="", kufan_file_key="55:63"), "55:63"),
])
def test_manifest_problems(row, needle):
    pytest.importorskip("quran_transcript")
    from qiraati import datasets as D
    probs = D.validate_manifest(pd.DataFrame([_row(**row)]))
    assert any(needle in p for p in probs), probs


def test_gated_dataset_needs_explicit_opt_in():
    pytest.importorskip("quran_transcript")
    from qiraati import datasets as D
    df = pd.DataFrame([_row(dataset_id="QUD-Technologies/quranic-universal-ayahs", source_type="reference",
                            license="qua-dataset-1.0", label_status="unlabelled", consent_id="")])
    assert D.validate_manifest(df, allow_restricted=True) == []


# ------------------------------------------------------------------------------------------------ audio

def test_inspect_audio_flags_rate_channels_duration_and_missing(tmp_path):
    from qiraati import datasets as D
    _wav(tmp_path / "ok.wav"); _wav(tmp_path / "cd.wav", sr=44100, channels=2); _wav(tmp_path / "short.wav", 0.2)
    df = pd.DataFrame([_row(recording_id=n, audio_path=f"{n}.wav") for n in ("ok", "cd", "short", "gone")])
    rep = D.inspect_audio(df, root=tmp_path).set_index("recording_id")
    assert rep.at["ok", "problems"] == "" and rep.at["ok", "sample_rate"] == 16000 and rep.at["ok", "channels"] == 1
    assert "sample_rate 44100" in rep.at["cd", "problems"] and "channels 2" in rep.at["cd", "problems"]
    assert "duration" in rep.at["short", "problems"] and rep.at["gone", "problems"] == "missing"


# ------------------------------------------------------------------------------------------------ splits

def _many(n_speakers=40, per=3, child_every=5, source="learner"):
    rows = []
    for s in range(n_speakers):
        for k in range(per):
            rows.append(_row(recording_id=f"{source}_{s}_{k}", speaker_id=f"spk_{s:03d}", source_type=source,
                             age_group="child" if s % child_every == 0 else "adult"))
    return pd.DataFrame(rows)


def test_speaker_disjoint_split_has_no_leak_and_is_stable():
    from qiraati import datasets as D
    df = pd.concat([_many(), _many(10, 2, 99, "reference")], ignore_index=True)
    split = D.speaker_disjoint_split(df, seed=3)
    D.check_split(df, split)
    assert set(split) == {"train", "dev", "test"}
    # adults, children and source types are split separately: each has its own train/dev/test
    for key, g in df.assign(split=split).groupby(["source_type", "age_group"]):
        assert g.groupby("speaker_id")["split"].nunique().max() == 1
    learners = df.assign(split=split)[df["source_type"] == "learner"]
    share = learners["split"].value_counts(normalize=True)
    assert 0.55 < share["train"] < 0.85
    # adding readers later does not move existing ones (hash order, not shuffle)
    more = pd.concat([df, _many(45, 3, 99)[lambda d: d.speaker_id >= "spk_040"]], ignore_index=True)
    again = D.speaker_disjoint_split(more, seed=3)
    moved = (again.iloc[:len(df)].values != split.values).mean()
    assert moved < 0.25                                    # bounds shift a little; most readers stay put
    with pytest.raises(D.SpeakerLeakError):
        D.check_split(df.iloc[:2], ["train", "test"])      # one reader on two sides
    with pytest.raises(ValueError):
        D.speaker_disjoint_split(df, fractions=(0.5, 0.2, 0.2))


# ------------------------------------------------------------------------------------------------ coverage

def test_coverage_counts_only_blind_learner_labels():
    from qiraati import datasets as D
    m = pd.DataFrame([_row(recording_id="a", speaker_id="spk_a"), _row(recording_id="b", speaker_id="spk_b"),
                      _row(recording_id="c", speaker_id="spk_c", source_type="reference", label_status="unlabelled",
                           dataset_id="QUD-Technologies/quranic-universal-ayahs", consent_id="")])
    lab = pd.DataFrame([
        {"recording_id": "a", "slot_id": "shuba:48:10:w20:u82:shuba.farsh", "rule": "shuba.farsh", "label": "error",
         "error_type": "hafs_interference", "blind": "true", "annotator": "x"},
        {"recording_id": "b", "slot_id": "shuba:48:10:w20:u82:shuba.farsh", "rule": "shuba.farsh", "label": "correct",
         "error_type": "", "blind": "true", "annotator": "x"},
        {"recording_id": "b", "slot_id": "shuba:48:10:w20:u82:shuba.farsh", "rule": "shuba.farsh", "label": "error",
         "error_type": "hafs_interference", "blind": "false", "annotator": "y"},        # not blind: ignored
        {"recording_id": "c", "slot_id": "shuba:48:10:w20:u82:shuba.farsh", "rule": "shuba.farsh", "label": "error",
         "error_type": "other", "blind": "true", "annotator": "x"}])                      # reference: ignored
    cov = D.coverage("shuba", m, lab)
    g = cov["groups"]["farsh (e.g. 48:10 عليهِ)"]
    assert (g["labels"], g["correct"], g["errors"], g["hafs_interference"], g["readers"]) == (2, 1, 1, 1, 2)
    assert not g["meets_planning_target"] and cov["status"] == "labelled evidence below the gate targets"
    assert D.coverage("warsh", m.iloc[:0], None)["status"].startswith("unverified")
    assert set(D.coverage("warsh", m.iloc[:0], None)["groups"]) >= {"badal (2/4/6)", "naql", "taqlil / imalah",
                                                                    "lam taghliz", "ra tarqiq / tafkhim"}


# ------------------------------------------------------------------------------------------------ gate ceiling

def test_registry_maturity_caps_the_gate_for_warsh_and_shuba(tmp_path):
    from qiraati import gate
    for reading, riwayah in (("warsh_azraq", "warsh"), ("shuba_shatibiyya", "shuba")):
        # even a complete, passing, signed artifact cannot open strict mode for an uncalibrated_drill_only reading
        doc = gate.build(reading, riwayah, judge=STAGE3 / "judge.json", report=STAGE3 / "stage3_report.csv",
                         summary=STAGE3 / "stage3_summary.txt", source="test", scope="test", current_rules="r1")
        p = gate.write_atomic(gate.cal_path(riwayah, tmp_path), doc)
        gate.sign(p, "Test Reviewer", "teacher", "signed for the test")
        st = gate.evaluate(reading, riwayah, judge_path=STAGE3 / "judge.json", judge_rules="r1", current_rules="r1",
                           root=tmp_path)
        assert not st.verified and st.status == gate.CALIBRATING
        assert st.reasons == [gate.maturity_ceiling(reading)] and "uncalibrated_drill_only" in st.reasons[0]
        items = [{"index": 0, "state": "needs_correction", "decision": "needs_correction", "graded": True}]
        words = [{"index": 0, "severity": 4}]
        g = gate.apply(items, words, [], "strict", st)
        assert not g["strict_active"] and items[0]["state"] == "likely_needs_correction" and words[0]["severity"] == 3
    assert gate.maturity_ceiling("hafs_shatibiyya") is None


def test_engine_keeps_warsh_and_shuba_hints_only_in_both_policies(tmp_path):
    pytest.importorskip("quran_transcript")
    from qiraati.engine import Engine, EngineError
    eng = Engine(backend="synthetic", cache_dir=tmp_path / "c")
    tone = _tone()
    for reading, s, a in (("warsh", 2, 3), ("shuba", 48, 10)):
        for policy in ("practice", "strict"):
            r = eng.assess(tone, s, a, reading, policy=policy)
            assert r["status"] == "ok", r.get("preflight")
            assert r["gate"]["banner"] == "unverified" and not r["gate"]["strict_active"]
            assert all(i["state"] != "needs_correction" and not i.get("graded") for i in r["items"])
            assert all(w["severity"] < 4 for w in r["words"])
            assert {"clip_scale", "relaxed", "prior"} <= set(r["madd_style"])
    with pytest.raises(EngineError, match="madd_scale"):
        eng.assess(tone, 2, 3, "warsh", madd_scale=9.0)


# ------------------------------------------------------------------------------------------------ madd style

def _madd_rows(ests, allowed=(6,)):
    return [{"slot_id": f"s{i}", "measure": "duration", "est": e, "allowed": json.dumps(list(allowed))}
            for i, e in enumerate(ests)]


def _hint(sid):
    return {"slot_id": sid, "measure": "duration", "graded": False, "hint": "likely_needs_correction",
            "decision": "practice_hint", "guarantee_tier": "provisional"}


def test_madd_style_relaxes_an_even_slow_style_but_not_a_lone_overshoot():
    from qiraati import madd_norm as N
    est = lambda r: r["est"]                                  # noqa: E731
    # a reader who holds every long madd ~10 counts (6 allowed): style, not error
    rows = _madd_rows([10.0, 9.8, 10.2])
    items = [_hint("s0"), _hint("s1"), _hint("s2")]
    out = N.relax(items, rows, est, margin=2.5)
    assert out["relaxed"] == ["s0", "s1", "s2"] and all(i["reason_code"] == N.REASON for i in items)
    assert all(i["decision"] == "uncertain" and i["hint"] is None for i in items)     # never 'likely correct'
    assert out["clip_scale"] == pytest.approx(10.0 / 6, rel=1e-3)
    # one over-long madd among normal ones is still a finding (leave-one-out: it cannot excuse itself)
    rows = _madd_rows([12.0, 6.1, 5.9])
    items = [_hint("s0")]
    assert N.relax(items, rows, est, margin=2.5)["relaxed"] == [] and items[0]["hint"] == "likely_needs_correction"
    # natural madds are never a style reference and never relaxed
    rows = _madd_rows([6.0], allowed=(2,)) + [{**r, "slot_id": "L" + r["slot_id"]} for r in _madd_rows([10, 10])]
    items = [_hint("s0")]
    assert N.relax(items, rows, est, margin=2.5)["relaxed"] == []
    # graded (calibrated Hafs) items are never touched
    items = [{**_hint("s0"), "graded": True}]
    N.relax(items, _madd_rows([10, 10, 10]), est, margin=2.5)
    assert items[0]["hint"] == "likely_needs_correction"


def test_madd_style_prior_and_limits():
    from qiraati import madd_norm as N
    est = lambda r: r["est"]                                  # noqa: E731
    items = [_hint("s0")]                                     # a single long madd: only a speaker prior can explain it
    assert N.relax(items, _madd_rows([10.0]), est, margin=2.5)["relaxed"] == []
    items = [_hint("s0")]
    assert N.relax(items, _madd_rows([10.0]), est, margin=2.5, prior=1.6)["relaxed"] == ["s0"]
    assert N.style_scale({"a": {"ratio": 5.0, "long": True}}, prior=None)[0] == N.SCALE_MAX    # capped
    assert N.style_scale({"a": {"ratio": 0.5, "long": True}})[0] == 1.0                       # never stricter
    items = [_hint("s0")]                                     # far past even a capped style: still a finding
    assert N.relax(items, _madd_rows([30.0, 20.0, 20.0]), est, margin=2.5)["relaxed"] == []
    for bad in ("x", 0.1, 9, float("nan")):
        with pytest.raises(ValueError):
            N.check_prior(bad)
    assert N.check_prior("") is None and N.check_prior(1.4) == 1.4


# ------------------------------------------------------------------------------------------------ references

def test_verify_references_plumbing(tmp_path):
    """Synthetic posteriors read the claimed reading by construction: this checks the harness, not any audio."""
    pytest.importorskip("quran_transcript")
    from qiraati import datasets as D
    from qiraati.engine import Engine
    _wav(tmp_path / "a.wav", 4.0)
    _wav(tmp_path / "silent.wav", 0.6)                        # too short: pre-flight asks for a re-recording
    m = pd.DataFrame([_row(recording_id=f"ref{i}", speaker_id="reciter_x", reading=rd, ayah_key=k, audio_path="a.wav",
                           source_type="reference", dataset_id="QUD-Technologies/quranic-universal-ayahs",
                           license="qua-dataset-1.0", label_status="unlabelled", consent_id="")
                      for i, (rd, k) in enumerate((("shuba_shatibiyya", "48:10"), ("shuba_shatibiyya", "112:1")))]
                     + [_row(recording_id="ref2", speaker_id="reciter_x", audio_path="silent.wav", source_type="reference",
                             dataset_id="QUD-Technologies/quranic-universal-ayahs", license="qua-dataset-1.0",
                             label_status="unlabelled", consent_id=""),
                        _row(recording_id="lrn", audio_path="a.wav")])
    checks = D.verify_references(m, Engine(backend="synthetic", cache_dir=tmp_path / "c"), root=tmp_path)
    by = {c.recording_id: c for c in checks}
    assert set(by) == {"ref0", "ref1", "ref2"}                # learner rows are never "verified" as references
    assert by["ref2"].verdict in ("rerecord", "error")        # never silently "not distinguishable"
    assert by["ref0"].verdict == "confirmed" and by["ref0"].claimed_posterior >= D.CONFIRM_P
    assert by["ref1"].verdict == "not_distinguishable"        # 112:1 reads the same in Hafs and Shu'bah
    rep = D.reference_report(checks)
    assert rep["evidence"].startswith("reference_only") and rep["by_reading"]["shuba_shatibiyya"]["confirmed"] == 1


# ------------------------------------------------------------------------------------------------ CLI

def test_data_cli(tmp_path, capsys):
    pytest.importorskip("quran_transcript")
    from qiraati.cli import main
    assert main(["data", "catalog", "--csv", str(tmp_path / "cat.csv")]) == 0
    assert "QUD-Technologies/quranic-universal-ayahs" in pd.read_csv(tmp_path / "cat.csv")["id"].tolist()
    man = TEMPLATES / "intake_manifest_template.csv"
    assert main(["data", "validate", "--manifest", str(man)]) == 1           # placeholders refused
    good = tmp_path / "m.csv"
    pd.DataFrame([_row(recording_id=f"r{i}", speaker_id=f"spk_{i:03d}") for i in range(6)]).to_csv(good, index=False)
    assert main(["data", "validate", "--manifest", str(good)]) == 0
    assert main(["data", "split", "--manifest", str(good), "--out", str(tmp_path / "s.csv")]) == 0
    assert set(pd.read_csv(tmp_path / "s.csv")["split"]) <= {"train", "dev", "test"}
    assert main(["data", "coverage", "--reading", "shuba", "--manifest", str(good)]) == 0
    assert re.search(r'"status": "unverified', capsys.readouterr().out)
