"""Feature-level simulator in Stage 2's output schema (long rows, clip table, labels), shaped like qdat_bench on
5:109: about 150 adult readers and 9 children, the same labels and slots. It is for testing Stage 3's plumbing and
statistics (gating, tier-2 refit, cross-validation, child shift); its numbers say nothing about the real model.

Built-in truths the tests check: the true tier-2 scale is 2.0 (Stage 2 assumed 1.6); children's features are noisier
and shifted; 4% of clips are cut at the end and carry garbage features under a truncated_end flag; the aared madd
is measured less cleanly than the natural madds (as at a stop, where the voiced tail is ambiguous), so pooling it
with them inflates its false rejects; 20% of readers stop at the pause mark after لَنَآ, where the munfasil becomes a
natural madd at a stop (2 is then correct)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..runner.stage2 import QDAT_5_109
from ..text import build_reference

TRUE_TIER2_SCALE = 2.0
# label -> (rule, measure, allowed, expected, unit0) ; unit0 orders two slots in one word
SLOTS = {"qalo_alif_len": ("madd_tabii", "duration", [2], 2, 40), "qalo_waw_len": ("madd_tabii", "duration", [2], 2, 42),
         "laa_alif_len": ("madd_tabii", "duration", [2], 2, 45), "separate_madd": ("madd_monfasel", "duration", [4, 5], 4, 52),
         "noon_moshaddadah_len": ("noon_moshaddadah", "sifa", [True], True, 55), "noon_mokhfah_len": ("ikhfa", "identity", [True], True, 59),
         "allam_alif_len": ("madd_tabii", "duration", [2], 2, 64), "madd_aared_len": ("madd_aared", "duration", [2, 4, 6], 4, 72),
         "qalqalah": ("qalqala_kubra", "sifa", [True], True, 73)}
LABEL_DIST = {"natural": ([2, 1, 3, 4], [.88, .04, .05, .03]), "separate_madd": ([2, 4, 5, 6], [.25, .6, .1, .05]),
              "madd_aared_len": ([2, 4, 6], [.25, .55, .2]), "noon_moshaddadah_len": ([1, 0], [.85, .15]),
              "noon_mokhfah_len": ([2, 1, 0], [.7, .2, .1]), "qalqalah": ([1, 0], [.75, .25])}


def _softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def simulate_qdat_like(n_adults: int = 150, n_children: int = 9, seed: int = 0, child_shift: float = 1.0,
                       aared_extra_noise: float = 0.5, pause_share: float = 0.2):
    rng = np.random.default_rng(seed)
    words = build_reference(5, 109, phonetize=False).words
    long, clips, meta = [], [], []
    for i in range(n_adults + n_children):
        child = i >= n_adults
        cid, spk = f"sim{i:03d}", f"spk{i:03d}"
        age = int(rng.integers(5, 12)) if child else int(rng.integers(12, 69))
        tier = int(rng.choice([1, 2, 3], p=[.7, .25, .05]))
        unit = float(rng.uniform(0.15, 0.30)); vi = unit / TRUE_TIER2_SCALE
        est = unit * (1 + rng.normal(0, .05)) if tier == 1 else vi * 1.6 if tier == 2 else 0.19
        conf = 0.8 if tier == 1 else 0.5 if tier == 2 else 0.0
        cut = rng.random() < 0.04
        sh = child_shift if child else 0.0
        labels = {}
        stops_at_lana = rng.random() < pause_share       # the pause mark after لَنَآ: munfasil becomes tabii at a stop
        for lab, (rule, measure, allowed, expected, unit0) in SLOTS.items():
            vals, p = LABEL_DIST.get(lab, LABEL_DIST["natural"])
            if lab == "separate_madd" and stops_at_lana:
                rule, allowed, expected = "madd_tabii", [2], 2
                vals, p = [2, 4], [.9, .1]
            y = int(rng.choice(vals, p=p)); labels[lab] = y
            word = QDAT_5_109.slot_map[lab][0]
            flags = set()
            v = {}
            if measure == "duration":
                noise = 0.5 + 0.3 * sh + (aared_extra_noise if lab == "madd_aared_len" else 0.0)
                r = y * unit / est + rng.normal(0.25 * sh, noise)
                v.update(ratio_bounded=r, ratio_soft=r + rng.normal(0, .15), ratio_voiced=r + rng.normal(0, .15),
                         dur_bounded_s=r * est)
                for n in range(1, 7):
                    if n != expected:
                        v[f"dll_len_{n}"] = -1.5 * (abs(n - y) - abs(expected - y)) + rng.normal(0, 1.5 + .6 * sh)
                if lab == "madd_aared_len":
                    jp = _softmax(np.array([-1.5 * abs(n - y) for n in (2, 4, 6)]) + rng.normal(0, .8, 3))
                    v.update({f"jp_len_{n}": float(q) for n, q in zip((2, 4, 6), jp)})
                if tier == 3:
                    flags.add("tempo_prior_only")
            elif lab == "noon_moshaddadah_len":
                ok = y == 1
                v.update(ghunna_frac=rng.beta(7, 3) if ok else rng.beta(4, 4), run_ratio=rng.normal(2 if ok else 1.1, .4),
                         dll_ghunna_partial=rng.normal(-1.5 if ok else .5, 1.6), dll_no_ghunna=rng.normal(-2.5 if ok else .5, 1.6))
                v["ghunna_frac"] = float(np.clip(v["ghunna_frac"] - .1 * sh, 0, 1))
            elif lab == "noon_mokhfah_len":
                v.update(ghunna_frac=rng.beta(*{2: (7, 3), 1: (4, 4), 0: (2, 6)}[y]),
                         run_ratio=rng.normal({2: 2.0, 1: 1.4, 0: 0.9}[y], .4),
                         dll_izhar=rng.normal({2: -2, 1: -.5, 0: 1.5}[y], 1.6 + .5 * sh))
            else:                                                    # qalqala
                ok = y == 1
                v.update(qal_frac=float(rng.beta(5, 3) if ok else rng.beta(3, 4)) * (1 - .2 * sh),
                         burst_jump_db=rng.normal(12 if ok else 8, 5), burst_peak_rel_noise_db=rng.normal(22 if ok else 16, 7),
                         burst_peak_rel_voiced_db=rng.normal(-6 if ok else -14, 5), closure_ms=rng.normal(60, 20),
                         release_ms=rng.normal(22 if ok else 14, 10), release_periodic_ms=rng.normal(8 if ok else 18, 6),
                         burst_centroid_rel=rng.normal(1.3 if ok else 1.0, .3), tail_ms=rng.normal(40, 15),
                         dll_none=rng.normal(-1 if ok else .5, 1.8), dll_full_vowel=rng.normal(-3 if ok else -1, 1.5))
                v["jp_qalqala"] = float(1 / (1 + np.exp(v["dll_none"])))
                v["jp_none"] = 1 - v["jp_qalqala"]
            if cut and word == 14:                                   # cut ending: features are garbage
                flags.add("truncated_end")
                v = {k: (rng.normal(0, 30) if isinstance(x, float) else x) for k, x in v.items()}
            if rng.random() < 0.02:
                flags.add("low_alignment_conf")
            group = "hafs:5:109:g57" if word == 14 else f"hafs:5:109:g{unit0}"
            long.append({"id": cid, "chunk": "7-14", "slot_id": f"hafs:5:109:{rule}:u{unit0}", "word": word,
                         "word_text": words[word], "rule": rule, "measure": measure, "unit0": unit0, "unit1": unit0 + 1,
                         "group_id": group, "allowed": json.dumps(allowed), "expected": json.dumps(expected),
                         "at_pause": word == 14 or (lab == "separate_madd" and stops_at_lana), "profile": "hafs_shatibiyya", "quality_flags": ",".join(sorted(flags)),
                         "usable": not flags, "word_letter_conf": 0.2 if rng.random() < 0.01 else float(np.clip(rng.normal(.9, .05), 0, 1)),
                         "tempo_unit_s": est, "tempo_tier": tier, "tempo_conf": conf, **{k: float(x) for k, x in v.items()}})
        clips.append({"id": cid, "first_word": 7, "last_word": 14, "tempo_tier": tier, "tempo_unit_s": est,
                      "tempo_conf": conf, "median_vowel_interval_s": vi * (1 + rng.normal(0, .03)), "n_chunks": 1,
                      "clip_flags": "truncated_end" if cut else "", "error": "",
                      "median_f0": float(rng.uniform(250, 400) if child else rng.uniform(90, 250))})
        meta.append({"id": cid, "speaker": spk, "age": age, **labels})
    return pd.DataFrame(long), pd.DataFrame(clips), pd.DataFrame(meta)
