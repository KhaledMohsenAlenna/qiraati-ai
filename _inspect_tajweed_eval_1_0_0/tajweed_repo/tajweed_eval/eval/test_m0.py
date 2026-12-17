"""M0 (foundations): reader ids, the frozen split and its seal, library pins."""
import json

import numpy as np
import pandas as pd
import pytest

from tajweed_eval.eval import split as sp
from tajweed_eval.eval.simulate import simulate_qdat_like


def _meta(n_adults=40, n_children=4, takes=2):
    rows = [{"id": f"c{r}_{t}", "original_id": f"s{r}_{t}", "speaker": f"s{r}", "age": 8 if r >= n_adults else 30}
            for r in range(n_adults + n_children) for t in range(takes)]
    return pd.DataFrame(rows)


def test_split_is_deterministic_by_reader_and_holds_out_every_child():
    m = _meta()
    a = sp.make_split(m)
    b = sp.make_split(m.sample(frac=1, random_state=3))             # row order does not matter
    assert a == b
    assert set(a["holdout_children"]) == {"s40", "s41", "s42", "s43"}
    assert len(a["holdout_adults"]) == 8 and len(a["dev"]) == 32        # 20% of 40 adult readers
    assert not set(a["dev"]) & sp.holdout(a)
    # adding a reader never moves an existing reader between parts beyond the boundary shift
    c = sp.make_split(pd.concat([m, _meta(1, 0).assign(speaker="s99", original_id="s99_0", id="x")]))
    assert set(a["holdout_children"]) == set(c["holdout_children"])


def test_split_refuses_clip_ids_and_detects_tampering(tmp_path):
    m = _meta()
    with pytest.raises(sp.SplitError):
        sp.make_split(m.assign(speaker=m.id))
    with pytest.raises(sp.SplitError):
        sp.make_split(m.assign(speaker="clip:" + m.id))
    path = sp.save_split(sp.make_split(m), tmp_path / "split.json")
    good = sp.load_split(path)
    with pytest.raises(sp.SplitError):
        sp.load_split(path, expect_sha256="0" * 64)
    bad = json.loads(path.read_text()); bad["dev"].append(bad["holdout_adults"][0])
    path.write_text(json.dumps(bad))
    with pytest.raises(sp.SplitError):
        sp.load_split(path)
    assert sp.part_of(["s40", good["dev"][0], "nobody"], good).tolist() == ["holdout", "dev", "unknown"]


@pytest.fixture(scope="module")
def sim():
    long, clips, meta = simulate_qdat_like(n_adults=60, n_children=9, seed=4)
    return long, clips, meta, sp.make_split(meta)


def test_run_stage3_uses_dev_readers_only_and_keeps_the_holdout_sealed(sim, tmp_path):
    from tajweed_eval.runner.stage3 import run_stage3
    long, clips, meta, split = sim
    res = run_stage3(long, clips, meta, out_dir=tmp_path / "dev", k=5, seeds=1, progress=False, split=split)
    used = set(res["rows"].speaker)
    assert used <= set(split["dev"]) and not used & sp.holdout(split)
    assert res["summary"].children.iloc[0] == 0                     # children are all held out
    assert res["summary"].split.iloc[0].endswith("part=dev")
    assert res["judge"].child_tier.get("n_speakers", 0) == 0           # the final judge fits without children
    with pytest.raises(sp.SplitError):
        run_stage3(long, clips, meta, out_dir=tmp_path / "h", k=5, seeds=1, progress=False, split=split,
                   part="holdout")
    assert not (tmp_path / "h" / "HOLDOUT_OPENED.txt").exists()


def test_unsealing_the_holdout_leaves_a_marker(sim, tmp_path):
    from tajweed_eval.runner.stage3 import run_stage3
    long, clips, meta, split = sim
    res = run_stage3(long, clips, meta, out_dir=tmp_path, k=3, seeds=1, progress=False, split=split,
                     part="holdout", unseal=True)
    assert set(res["rows"].speaker) <= sp.holdout(split)
    assert (tmp_path / "HOLDOUT_OPENED.txt").read_text().startswith("opened")


def test_unknown_readers_are_refused(sim, tmp_path):
    from tajweed_eval.runner.stage3 import run_stage3
    long, clips, meta, split = sim
    other = dict(split, dev=split["dev"][1:])                           # a split missing one reader
    with pytest.raises(sp.SplitError):
        run_stage3(long, clips, meta, out_dir=tmp_path, k=3, seeds=1, progress=False, split=other)


def test_pins(monkeypatch):
    from tajweed_eval import pins
    monkeypatch.setattr(pins, "installed", lambda names=pins.PINS: {n: "9.9.9" for n in names})
    with pytest.raises(pins.UnpinnedLibrary):
        pins.require("quran-transcript")
    monkeypatch.setenv(pins.ALLOW_ENV, "1")
    pins.require("quran-transcript")                                   # warning only
    assert {r["status"] for r in pins.pin_report()} == {"MISMATCH"}
    monkeypatch.setattr(pins, "installed", lambda names=pins.PINS: {n: None for n in names})
    pins.require("quran-transcript")                                   # missing: the import raises, not this
    assert pins.requirements() == [f"{n}=={v}" for n, v in pins.PINS.items()]


def test_m0_gate_end_to_end_on_simulated_rows(sim, tmp_path, monkeypatch):
    from tajweed_eval import gates
    from tajweed_eval.runner.stage3 import run_stage3
    long, clips, meta, _ = sim
    meta = meta.assign(original_id=[f"s{i}_1" for i in range(len(meta))])   # qdat-shaped ids: one take per reader
    # the reproduction compares against v0.6.1's real numbers; on simulated rows only its plumbing is checked
    before = gates.m0_before_stage3(long, clips, meta, tmp_path, tmp_path / "split.json", k=3, seeds=1,
                                    require_pins=False)
    t = before["table"].set_index("check")
    assert t.at["reader ids from original_id", "result"] == "PASS"
    assert t.at["every child reader held out", "result"] == "PASS"
    assert any(c.startswith("v0.6.1 reproduced") for c in t.index)
    again = gates.m0_before_stage3(long, clips, meta, tmp_path, tmp_path / "split.json", reproduce=False,
                                   require_pins=False)
    assert again["split"] == before["split"]                            # created once, then only loaded
    res3 = run_stage3(long, clips, meta, tmp_path / "s3", k=3, seeds=1, progress=False, split=tmp_path / "split.json")
    after = gates.m0_after_stage3(res3, before, tmp_path)
    t2 = after["table"].set_index("check")
    assert t2.at["Stage 3 ran on development readers only", "result"] == "PASS"
    assert after["baseline"]["split_sha256"] == before["split"]["sha256"]
    assert "ALL|all" in after["baseline"]["per_label"] and (tmp_path / "m0_gate.json").exists()
