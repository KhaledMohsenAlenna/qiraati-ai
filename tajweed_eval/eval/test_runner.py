"""runner/: the Stage 1 preview tables and the whole Stage 2 path on the synthetic 85:1 benchmark (no model)."""
import json

import pytest

from tajweed_eval.eval.test_stage2_acoustic import CANON, buruj
from tajweed_eval.features.quality import TEMPO_PRIOR, TRUNCATED_END
from tajweed_eval.runner import diagnostic_tables, diagnostics_text, preview, run_clips, wide_table
from tajweed_eval.runner.demo import DEMO_85_1, build_85_1, demo_clips
from tajweed_eval.runner.stage2 import candidate_layers


@pytest.fixture(scope="module")
def demo():
    meta, posts = demo_clips()
    long, clips = run_clips([(c, c) for c in meta.id], lambda c, i: posts[c], candidate_layers(DEMO_85_1), DEMO_85_1,
                            progress=False)
    return meta, long, clips.set_index("id")


def test_hand_layer_matches_the_acoustic_fixture():
    _, fixture, _, _ = buruj()
    (layer,) = [l for l in build_85_1((1,)).phonetic if l.first_word == 2]
    assert layer.phonemes == CANON and layer.mappings == fixture.mappings


def test_preview_tables():
    ref, slots, groups = preview(5, 109, pause_after=(10,), phonetize=False)
    lana = slots[(slots.chunk == "0-10") & (slots.word == 10)]
    assert lana.rule.tolist() == ["madd_tabii"] and lana.at_pause.all()      # monfasel becomes tabii at the stop
    g = groups[groups.word_text == ref.words[14]]
    assert g.rules.tolist() == ["madd_aared + qalqala_kubra"] and "plosive_closure" in g.boundaries.iloc[0]


def test_demo_runs_without_errors_and_picks_the_whole_passage(demo):
    _, long, clips = demo
    assert (clips.error == "").all(), clips.error[clips.error != ""].to_dict()
    assert set(zip(clips.first_word, clips.last_word)) == {(0, 2)}


def test_truncation_flags_only_the_cut_clips(demo):
    _, _, clips = demo
    cut = clips.index.str.endswith("_cut")
    assert clips.clip_flags[cut].str.contains(TRUNCATED_END).all()
    assert (clips.clip_flags[~cut] == "").all(), clips.clip_flags[~cut][clips.clip_flags[~cut] != ""].to_dict()


def test_pause_splits_into_chunks_with_stop_rules(demo):
    _, long, clips = demo
    for cid in ("m_pause", "f_pause", "c_pause"):
        assert json.loads(clips.pause_after[cid]) == [1] and clips.n_chunks[cid] == 2
        rows = long[long.id == cid]
        assert set(rows.chunk) == {"0-1", "2-2"}
        # ذَاتْ at the stop: its alif becomes a madd aared; the second chunk starts with its own ibtida
        assert "madd_aared" in rows[(rows.chunk == "0-1") & (rows.word == 1)].rule.tolist()
        tail = rows[(rows.chunk == "2-2") & ~rows.extended.astype(bool)]    # core rows (extended: test_v1)
        assert tail.usable.all() and not tail.quality_flags.str.contains(TEMPO_PRIOR).any()
        assert tail[tail.rule == "qalqala_kubra"].joint_best.iloc[0] == "qalqala"


def test_joint_scoring_on_the_demo(demo):
    _, long, _ = demo
    aared = long[(long.rule == "madd_aared") & (long.chunk == "0-2") & long.usable].set_index("id")
    for n in (2, 4, 6):
        assert (aared.joint_best[aared.index.str.contains(f"_a{n}_")] == f"len_{n}").all()
    vowel = long[(long.rule == "qalqala_kubra") & long.id.str.endswith("_vowel")]
    assert (vowel.joint_best == "full_vowel").all()
    assert (aared.joint_best[aared.index.str.endswith("_vowel")] == "len_4").all()


def test_diagnostic_tables(demo):
    meta, long, clips = demo
    clips = clips.reset_index()
    wide = wide_table(long, meta, clips, DEMO_85_1)
    T = diagnostic_tables(long, clips, wide, DEMO_85_1)
    assert {"overview", "passage", "tempo", "tier2_scale", "f0", "clip_flags", "slots_by_rule", "quick_auc"} <= set(T)
    assert T["overview"].errors.iloc[0] == 0 and T["overview"].clips_split.iloc[0] == 3
    assert set(T["f0"].group) == {"adult", "child (<12)"}
    assert "== quick_auc ==" in diagnostics_text(T)


def test_a_failing_clip_is_recorded_not_fatal():
    def boom(payload, i):
        raise ValueError("bad audio")
    long, clips = run_clips([("x", None)], boom, candidate_layers(DEMO_85_1), DEMO_85_1, progress=False)
    assert len(long) == 0 and clips.error.iloc[0] == "ValueError: bad audio"


def test_run_qdat_glue_with_stand_ins(monkeypatch, tmp_path):
    """run_qdat's wiring (dataset rows, model reference, runner, files) with the dataset, quran_transcript and the
    model replaced by stand-ins that serve the synthetic clips."""
    import sys
    import types

    import tajweed_eval.acoustic as acoustic
    from tajweed_eval.runner import stage2

    meta, posts = demo_clips()
    rows = [{"id": c, "audio": {"bytes": c.encode(), "path": None}, **m}
            for c, m in zip(meta.id, meta.drop(columns="id").to_dict("records"))]

    class DS:
        def cast_column(self, *a): return self
        def remove_columns(self, cols): return types.SimpleNamespace(to_pandas=lambda: meta.copy())
        def __iter__(self): return iter(rows)
        def __len__(self): return len(rows)

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: DS(),
                                                                      Audio=lambda decode: None))
    seen = []
    monkeypatch.setitem(sys.modules, "quran_transcript",
                        types.SimpleNamespace(quran_phonetizer=lambda text, m, remove_spaces: seen.append(text) or text))
    monkeypatch.setattr("tajweed_eval.text.reference.default_moshaf", lambda: None)
    monkeypatch.setattr(stage2, "load_wave", lambda a: a["bytes"].decode())

    built = []

    class Runner:
        def __init__(self, cache_dir, device=None): built.append(device)
        def run(self, wave, ref, seed=0): return posts[wave]
    monkeypatch.setattr(acoustic, "ModelRunner", Runner)

    res = stage2.run_qdat(str(tmp_path), limit=5, bench=DEMO_85_1, model_first=0)
    assert len(res["clips"]) == 5 and (res["clips"].error == "").all()
    assert seen == [build_85_1().uthmani]                                # the model gets the passage text once
    assert {"stage2_long.csv", "stage2_clips.csv", "stage2_wide.csv", "stage2_diagnostics.txt"} <= \
        {p.name for p in tmp_path.iterdir()}
    assert built == [None]                                               # default: the runner picks its device
    mine = Runner("x", device="cpu")                                     # the notebook's runner is reused as is
    res2 = stage2.run_qdat(str(tmp_path / "again"), limit=2, bench=DEMO_85_1, model_first=0, runner=mine)
    assert built == [None, "cpu"] and len(res2["clips"]) == 2
