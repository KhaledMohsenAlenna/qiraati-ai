"""0.6 service layer: exact batched CTC, product modes (FR fixed), pre-flight gate, Arabic tips, Service.handle()
with hot-reloaded judge.json. (The FastAPI wrapper itself is not importable here.)"""
import os
import time

import numpy as np
import pytest


def test_batched_ctc_equals_one_by_one():
    from tajweed_eval.acoustic.ctc import log_likelihood, log_likelihood_batch
    rng = np.random.default_rng(1)
    lp = np.log(rng.dirichlet(np.ones(9) * 0.4, size=120))
    seqs = [list(rng.integers(1, 9, size=n)) for n in (0, 1, 2, 5, 30, 59, 80)] + [[3, 3, 3]]
    one = np.array([log_likelihood(lp, s, 0) for s in seqs])
    both = log_likelihood_batch(lp, seqs, 0)
    fin = np.isfinite(one)
    assert (fin == np.isfinite(both)).all() and np.allclose(one[fin], both[fin], atol=1e-8)


def test_modes_move_only_the_accept_side():
    from tajweed_eval.eval.simulate import simulate_qdat_like
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.stage3 import QDAT_CONFIG, labelled_rows
    rows = labelled_rows(*simulate_qdat_like(seed=4))
    j = Judge(QDAT_CONFIG).fit(rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())
    v = {m: j.predict(rows, mode=m) for m in ("strict", "standard", "gentle")}
    rej = {m: set(p.slot_id[p.verdict_raw == "reject"] + p.id[p.verdict_raw == "reject"]) for m, p in v.items()}
    assert rej["strict"] == rej["standard"] == rej["gentle"]                 # false rejects cannot change
    acc = {m: int((p.verdict_raw == "accept").sum()) for m, p in v.items()}
    assert acc["strict"] <= acc["standard"] <= acc["gentle"] and acc["strict"] < acc["gentle"]


def _speechlike(dur=3.0, sr=16000, tail=0.6, head=0.3, noise=0.002, amp=0.3, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(int(dur * sr)) / sr
    w = rng.normal(0, noise, len(t))
    on = (t > head) & (t < dur - tail)
    w[on] += amp * np.sin(2 * np.pi * 180 * t[on]) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t[on]))
    return w.astype(np.float32)


def test_preflight_gate():
    from tajweed_eval.service.preflight import preflight
    ok = preflight(_speechlike())
    assert ok.ok and not ok.warnings and ok.metrics["snr_db"] > 30
    assert preflight(_speechlike(dur=0.5)).problems == ["too_short"]
    loud = np.clip(_speechlike(amp=3.0), -1, 1)
    assert "clipping" in preflight(loud).problems
    assert "noisy" in preflight(_speechlike(noise=0.2)).problems
    cut = preflight(_speechlike(tail=0.02))
    assert cut.ok and "tail_short" in cut.warnings and "نصف ثانية" in cut.messages("ar")[0]
    trimmed = preflight(_speechlike(tail=0.0, head=0.0))              # no silence at all: never blocked as noisy
    assert trimmed.ok and "snr_unknown" in trimmed.warnings


def test_arabic_tips_follow_the_features():
    from tajweed_eval.service.feedback import madd_direction, tip
    short = {"rule": "madd_monfasel", "word_text": "لَنَآ", "allowed": "[4, 5]", "ratio_voiced_local": 2.1}
    long_ = {**short, "ratio_voiced_local": 6.3}
    assert madd_direction(short) == "short" and madd_direction(long_) == "long"
    assert "أعطِ المدّ" in tip(short) and "أربع حركات أو خمس حركات" in tip(short) and "لا تُطِل" in tip(long_)
    izhar = {"rule": "ikhfa", "word_text": "أَنتَ", "heard_plain": 1.0}
    assert "ولا تُظهرها" in tip(izhar)
    vowel = {"rule": "qalqala_kubra", "word_text": "ٱلْغُيُوبِ", "joint_best": "full_vowel"}
    assert "لا تُحرِّكه" in tip(vowel)


def test_service_handles_an_assessment_and_hot_reloads(tmp_path):
    from tajweed_eval.judge import Judge
    from tajweed_eval.runner.demo import DEMO_85_1, demo_judge, read
    from tajweed_eval.service.core import Service
    j = demo_judge(); path = tmp_path / "judge.json"; j.save(path)
    svc = Service(path)
    post = read(6)
    wave = np.r_[np.zeros(4000, np.float32), post.wave, np.zeros(8000, np.float32)]     # room for pre-flight
    out = svc.handle(wave, DEMO_85_1, age=40, posteriors=post)
    by = {i["rule"]: i for i in out["items"]}
    assert out["status"] == "ok" and out["schema_version"] == "1.0" and out["preflight"]["ok"]   # v1.0: frozen schema
    assert by["madd_aared"]["decision"] == "needs_correction" and by["madd_aared"]["color"] == "red"
    assert by["madd_aared"]["feedback_ar"].startswith("مددتَ") and "٤ حركات" in by["madd_aared"]["feedback_ar"]
    assert all(i["color"] is None for i in out["items"] if i["decision"] not in ("correct", "needs_correction"))
    assert by["madd_muttasil"]["guarantee_tier"] == "provisional" and by["madd_muttasil"]["color"] != "red"
    first = svc.judge()
    time.sleep(0.01); j.info["note"] = "v2"; j.save(path); os.utime(path, None)
    assert svc.judge() is not first and svc.judge().info["note"] == "v2"         # hot reload on change
    with pytest.raises(ValueError):
        svc.handle(wave, DEMO_85_1, posteriors=post, mode="lenient")
    bad = svc.handle(np.zeros(8000, np.float32), DEMO_85_1, posteriors=post)
    assert bad["status"] == "rerecord" and bad["items"] == []                    # no GPU work on rejected audio
