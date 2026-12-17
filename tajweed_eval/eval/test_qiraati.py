"""Task 5: Qiraati branding, CLI, and the separate Warsh calibration artifact.

Hafs behavior is covered by the existing suite; these tests prove that the branded surface points
at the same implementation and that the Warsh judge is written to its own filename.
"""
import inspect
import json

import qiraati
import tajweed_eval
from qiraati import calibration
from qiraati.cli import main
from tajweed_eval.judge import Judge
from tajweed_eval.runner.stage3 import run_stage3


def test_qiraati_reexports_the_implementation_api():
    assert qiraati.__version__ == tajweed_eval.__version__
    assert qiraati.assess is tajweed_eval.assess
    assert qiraati.assess_v1 is tajweed_eval.assess_v1
    from tajweed_eval.rules import WARSH_AZRAQ
    from tajweed_eval.service import Service
    assert qiraati.WARSH_AZRAQ is WARSH_AZRAQ
    assert qiraati.Service is Service
    assert qiraati.PROFILES["warsh_azraq"].riwayah == "warsh"


def test_qiraati_submodule_aliases_resolve_to_tajweed_eval():
    import qiraati.rules as qrules
    import qiraati.text as qtext
    import tajweed_eval.rules as trules
    import tajweed_eval.text as ttext
    assert qrules is trules and qtext is ttext


def test_judge_artifacts_are_separate_per_riwayah():
    assert calibration.judge_artifact("warsh_azraq") == "judge_warsh_v1.json"
    assert calibration.judge_artifact("hafs_shatibiyyah") == "judge.json"
    assert calibration.judge_artifact("hafs_tayyibah") == "judge.json"


def test_hafs_stage3_default_artifact_is_unchanged():
    assert inspect.signature(run_stage3).parameters["judge_name"].default == "judge.json"
    assert inspect.signature(run_stage3).parameters["judge_info"].default is None


def test_cli_version_and_riwayahs(capsys):
    assert main(["version"]) == 0
    out = capsys.readouterr().out
    assert "Qiraati" in out and tajweed_eval.__version__ in out

    assert main(["riwayahs"]) == 0
    out = capsys.readouterr().out
    assert "warsh_azraq" in out and calibration.WARSH_JUDGE in out
    assert "hafs_shatibiyya" in out and calibration.HAFS_JUDGE in out


def test_cli_calibrate_warsh_passes_the_warsh_artifact(monkeypatch, tmp_path, capsys):
    calls = {}

    def fake(stage2_dir, out_dir, **kwargs):
        calls.update({"stage2": str(stage2_dir), "out": str(out_dir), **kwargs})
        artifact = tmp_path / calibration.WARSH_JUDGE
        artifact.write_text("{}", encoding="utf-8")
        return {"judge_path": artifact, "text": "summary"}

    monkeypatch.setattr("qiraati.cli.calibrate_warsh_from_stage2", fake)
    stage2 = tmp_path / "stage2"
    stage2.mkdir()
    (stage2 / "stage2_meta.csv").write_text("id\n", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["calibrate-warsh", "--stage2", str(stage2), "--out", str(out), "--k", "3", "--seeds", "1"]) == 0
    assert calls["stage2"] == str(stage2) and calls["out"] == str(out)
    assert calls["k"] == 3 and calls["seeds"] == 1
    assert calibration.WARSH_JUDGE in capsys.readouterr().out


def test_warsh_calibration_writes_its_own_judge_and_applies_warsh_profile(tmp_path):
    from tajweed_eval.eval.simulate import simulate_qdat_like

    result = calibration.calibrate_warsh(*simulate_qdat_like(seed=5), out_dir=tmp_path, k=3, seeds=1,
                                         progress=False)
    assert result["judge_path"] == tmp_path / calibration.WARSH_JUDGE
    assert (tmp_path / calibration.WARSH_JUDGE).exists()
    assert not (tmp_path / calibration.HAFS_JUDGE).exists()

    judge = Judge.load(tmp_path / calibration.WARSH_JUDGE)
    assert judge.info["product"] == "qiraati"
    assert judge.info["recitation_profile"] == "warsh_azraq"
    assert result["summary"].iloc[0].recitation_profile == "warsh_azraq"

    monfasel = result["rows"][result["rows"].rule == "madd_monfasel"]
    assert len(monfasel) and all(json.loads(a) == [6] for a in monfasel.allowed)
