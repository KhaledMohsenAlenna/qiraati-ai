"""Step 1 guardrails: profile aliases, judge-artifact ownership per riwayah, frozen output directories, run manifests,
and the Stage 3 script refusing to touch notebooks/stage3_out."""
import json
import subprocess
import sys

import pytest

from qiraati import calibration as cal
from qiraati import runs
from tajweed_eval.eval.freeze import REPO


@pytest.mark.parametrize("alias,canonical", [
    ("hafs_shatibiyya", "hafs_shatibiyya"), ("hafs_shatibiyyah", "hafs_shatibiyya"),
    ("Hafs-Shatibiyyah", "hafs_shatibiyya"), (" hafs_tayyibah ", "hafs_tayyiba"),
    ("hafs_tayyiba_qasr", "hafs_tayyiba_qasr"), ("warsh_azraq", "warsh_azraq"), ("WARSH-AZRAQ", "warsh_azraq")])
def test_profile_aliases_normalise(alias, canonical):
    assert cal.canonical_profile(alias) == canonical


def test_profile_object_and_unknown_name():
    from tajweed_eval.rules import WARSH_AZRAQ
    assert cal.canonical_profile(WARSH_AZRAQ) == "warsh_azraq"
    with pytest.raises(KeyError, match="unknown recitation profile"):
        cal.canonical_profile("qalun")                     # not registered yet: must not fall back to Hafs


@pytest.mark.parametrize("profile,judge", [
    ("hafs_shatibiyya", "judge.json"), ("hafs_shatibiyyah", "judge.json"), ("hafs_tayyibah", "judge.json"),
    ("hafs_tayyiba_qasr", "judge.json"), ("warsh_azraq", "judge_warsh_v1.json"), ("Warsh-Azraq", "judge_warsh_v1.json")])
def test_judge_artifact_by_riwayah(profile, judge):
    assert cal.judge_artifact(profile) == judge


def test_non_hafs_profile_cannot_write_judge_json():
    with pytest.raises(cal.JudgeTargetError, match="reserved for Hafs"):
        cal.check_judge_target("warsh_azraq", "judge.json")
    with pytest.raises(cal.JudgeTargetError):
        cal.check_judge_target("hafs_shatibiyyah", "judge_warsh_v1.json")
    cal.check_judge_target("warsh_azraq", "judge_warsh_v1.json")
    cal.check_judge_target("hafs_tayyibah", "judge.json")


def test_warsh_calibration_refuses_a_directory_holding_the_hafs_judge(tmp_path):
    (tmp_path / "judge.json").write_text("{}")
    with pytest.raises(cal.JudgeTargetError, match="holds a Hafs"):
        cal.calibrate_warsh(None, None, None, out_dir=tmp_path)


@pytest.mark.parametrize("rel", ["notebooks/stage3_out", "notebooks/stage3_out/sub", "notebooks/stage3_out/../stage3_out"])
def test_frozen_output_dirs_are_refused(rel):
    with pytest.raises(runs.FrozenOutputError):
        runs.guard_out_dir(REPO / rel)


def test_other_dirs_are_allowed(tmp_path):
    assert runs.guard_out_dir(tmp_path / "x") == (tmp_path / "x").resolve()
    assert runs.guard_out_dir(REPO / "notebooks" / "stage3_out_new") .name == "stage3_out_new"


def test_default_run_dir_layout(tmp_path):
    d = runs.default_run_dir("warsh_azraq", root=tmp_path)
    assert d.parent == tmp_path / "warsh_azraq" and d.name.endswith(runs.git_state()["commit"][:7])


@pytest.fixture
def quick_env(monkeypatch):
    monkeypatch.setattr(runs, "_environment", lambda: {"python": "x"})     # skip pip freeze / nvidia-smi


def test_run_folder_manifest_ok(tmp_path, quick_env):
    inp = tmp_path / "in.csv"; inp.write_text("a\r\nb\r\n")
    out = tmp_path / "run"
    with runs.run_folder(out, job="t", profile="warsh_azraq", judge_name="judge_warsh_v1.json",
                         params={"k": 3}, inputs=[inp]) as p:
        assert json.loads((p / "MANIFEST.json").read_text())["status"] == "running"
        (p / "result.csv").write_text("x\n")
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["status"] == "ok" and m["finished_utc"] and m["params"] == {"k": 3}
    assert set(m["outputs"]) == {"result.csv"} and str(inp) in m["inputs"]
    with pytest.raises(FileExistsError):                                    # one run per folder
        with runs.run_folder(out, job="t", profile="warsh_azraq"):
            pass


def test_run_folder_records_failure(tmp_path, quick_env):
    out = tmp_path / "run"
    with pytest.raises(ZeroDivisionError):
        with runs.run_folder(out, job="t", profile="hafs_shatibiyya"):
            1 / 0
    m = json.loads((out / "MANIFEST.json").read_text())
    assert m["status"] == "failed" and "ZeroDivisionError" in m["error"]


@pytest.mark.slow
def test_stage3_script_synthetic_run_writes_a_finished_manifest(tmp_path):
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_stage3_colab.py"), "--synthetic", "--k", "3",
                        "--seeds", "1", "--tradeoff", "", "--out", str(out)],
                       capture_output=True, text=True, cwd=REPO, timeout=1800)
    assert r.returncode == 0, r.stderr[-2000:]
    m = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m["status"] == "ok" and m["job"] == "stage3" and m["profile"] == "hafs_shatibiyya"
    assert "judge.json" in m["outputs"] and "stage3_summary.txt" in m["outputs"]
    assert m["git"]["commit"] != "unknown" and m["environment"]["packages"]


def test_stage3_script_refuses_the_frozen_dir_before_doing_any_work():
    frozen = REPO / "notebooks" / "stage3_out"
    before = {f.name: f.stat().st_mtime_ns for f in frozen.iterdir() if f.is_file()}
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_stage3_colab.py"), "--synthetic", "--seeds", "1",
                        "--out", str(frozen)], capture_output=True, text=True, cwd=REPO, timeout=300)
    assert r.returncode != 0 and "FrozenOutputError" in r.stderr
    assert {f.name: f.stat().st_mtime_ns for f in frozen.iterdir() if f.is_file()} == before
    assert not (frozen / "MANIFEST.json").exists()
