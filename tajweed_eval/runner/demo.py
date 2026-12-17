"""A synthetic benchmark on 85:1 (وَٱلسَّمَآءِ ذَاتِ ٱلْبُرُوجِ) that runs the same Stage 2 path as qdat_bench without
the model or quran-transcript: hand-written phonetic layers, synthetic posteriors, known labels.
It checks plumbing (passage choice, pauses and chunking, tempo, flags, tables). Its AUCs are not evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..acoustic.model import Posteriors
from ..acoustic.synth import FPS, make_vocab, synthesize
from ..acoustic.vocab import HARAKAT, MADD_TOKENS, QALQALA
from ..text import PhoneticLayer, Reference, build_reference
from .stage2 import Benchmark

WAW = "ۥ"
# Phonemes per Uthmani character, in quran-transcript's conventions (madd of n harakat = n tokens).
_W0 = ["و", "َ", "", "", "س", "س", "َ", "م", "َ", "اااا", "", "ء", "ِ"]       # وَٱلسَّمَآءِ: muttasil 4
_W1 = ["ذ", "َ", "اا", "ت", "ِ"]                                               # ذَاتِ
_W2 = ["", "ل", "", "ب", "ُ", "ر", "ُ", WAW * 4, "ج" + QALQALA, ""]            # ٱلْبُرُوجِ at the end: aared 4


def _per_char(first: int, last: int) -> list[list[str]]:
    words = [list(_W0), list(_W1), list(_W2)][first:last + 1]
    if first == 2:
        words[0][0] = "ءَ"                       # ibtida on hamzat al-wasl
    if last == 1:
        words[-1][-1] = ""                      # stop on ذَاتْ: final kasra dropped
    if last == 0:
        words[-1][-1] = ""
    return words


def hand_layer(ref: Reference, first: int, last: int) -> PhoneticLayer:
    a, b = ref.tokens.word_char_spans[first][0], ref.tokens.word_char_spans[last][1]
    chunk = ref.uthmani[a:b]
    flat = []
    for i, w in enumerate(_per_char(first, last)):
        flat += w + ([""] if i < last - first else [])          # the space between words
    assert len(flat) == len(chunk), (len(flat), len(chunk))
    maps, pos = [], 0
    for ph in flat:
        maps.append((pos, pos + len(ph), not ph)); pos += len(ph)
    return PhoneticLayer(first, last, chunk, a, "".join(flat), (), tuple(maps), ())


def build_85_1(pause_after: tuple[int, ...] = ()) -> Reference:
    ref = build_reference(85, 1, pause_after=pause_after, phonetize=False)
    return Reference(ref.sura, ref.aya, ref.riwayah, ref.uthmani, ref.tokens, ref.pause_variants,
                     tuple(hand_layer(ref, v.first_word, v.last_word) for v in ref.pause_variants))


DEMO_85_1 = Benchmark(
    name="synthetic 85:1", sura=85, aya=1, last=2,
    slot_map={"muttasil": (0, "madd_muttasil", 0), "madd_aared_len": (2, ("madd_aared", "madd_tabii"), 0),
              "qalqalah": (2, "qalqala_kubra", 0)},
    checks=(("madd_aared_len", lambda y: y >= 4, ["ratio_bounded", "ratio_soft", "ratio_voiced", "dll_len_2",
                                                   "dll_len_6", "jp_len_2"]),
            ("qalqalah", lambda y: y == 1, ["qal_frac", "dll_none", "dll_full_vowel", "jp_qalqala"])),
    build=build_85_1)


def _frames(tokens: str) -> list[int]:
    """Consonant 2 frames, short vowel 3 (one harakah = 0.2 s), each madd token 5 (0.2 s), qalqala echo 2."""
    return [5 if t in MADD_TOKENS else 3 if t in HARAKAT else 2 for t in tokens]


VOCAB = make_vocab("".join(set("".join(_W0 + _W1 + _W2) + "ءَِ")))


def _concat(a: Posteriors, b: Posteriors) -> Posteriors:
    return Posteriors({k: np.concatenate([a.heads[k], b.heads[k]]) for k in a.heads}, a.vocab, a.fps, a.offset_s,
                      (a.n_frames + b.n_frames) / a.fps - a.offset_s - (b.n_frames / b.fps - b.orig_end_s),
                      np.concatenate([a.wave, b.wave]))


def said(aared: int = 4, qalqala: str = "yes", truncated: bool = False) -> str:
    """What the synthetic reader says for the whole ayah in one breath."""
    toks = "".join("".join(w) for w in _per_char(0, 2)).replace(WAW * 4, WAW * aared)
    if qalqala == "no":
        toks = toks.replace(QALQALA, "")
    elif qalqala == "vowel":
        toks = toks.replace(QALQALA, "ِ")
    if truncated:
        toks = toks[:toks.index("ج")]
    return toks


def demo_clips(seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """(meta with labels, clip id -> Posteriors) for three voices x reading variants, plus pauses and cut endings."""
    meta, posts = [], {}
    speakers = [("m", 110.0, 45), ("f", 220.0, 30), ("c", 320.0, 8)]
    for sp, f0, age in speakers:
        variants = [(f"{sp}_a{n}_q{q}", dict(aared=n, qalqala=q), n, int(q == "yes"))
                    for n in (2, 4, 6) for q in ("yes", "no")]
        variants += [(f"{sp}_vowel", dict(qalqala="vowel"), 4, 0), (f"{sp}_cut", dict(truncated=True), 4, 1)]
        for k, (cid, kw, n, q) in enumerate(variants):
            toks = said(**kw)
            cut = bool(kw.get("truncated"))
            posts[cid] = synthesize(toks, _frames(toks), f0=f0, vocab=VOCAB, seed=seed + k,
                                    trail=2 if cut else 10, fade_end_s=0.0 if cut else 0.03)
            meta.append({"id": cid, "age": age, "madd_aared_len": n, "qalqalah": q, "variant": cid.split("_", 1)[1]})
        # a stop after ذَاتْ, then ٱلْبُرُوجِ started again with its ibtida
        t1 = "".join("".join(w) for w in _per_char(0, 1)); t2 = "".join("".join(w) for w in _per_char(2, 2))
        a = synthesize(t1, _frames(t1), f0=f0, vocab=VOCAB, seed=seed + 50, trail=8)
        b = synthesize(t2, _frames(t2), f0=f0, vocab=VOCAB, seed=seed + 51, lead=8, fade_end_s=0.03)
        posts[f"{sp}_pause"] = _concat(a, b)
        meta.append({"id": f"{sp}_pause", "age": age, "madd_aared_len": 4, "qalqalah": 1, "variant": "pause"})
    return pd.DataFrame(meta), posts


def read(aared: int = 4, qalqala: str = "yes", f0: float = 150.0, seed: int = 99) -> Posteriors:
    """Synthetic posteriors (and wave) for one reading of 85:1."""
    t = said(aared=aared, qalqala=qalqala)
    return synthesize(t, _frames(t), f0=f0, vocab=VOCAB, seed=seed, fade_end_s=0.03)


def demo_judge(n_sets: int = 4, alpha: float = 0.1, beta: float = 0.2):
    """A judge fitted on synthetic 85:1 audio (aared length against the moshaf's 4; qalqala present). Loose targets
    (alpha 0.1, beta 0.2) because ~100 synthetic clips cannot support FR 1%. For demos and tests only."""
    from ..judge import Judge, JudgeConfig
    from .stage2 import candidate_layers, run_clips
    from .stage3 import labelled_rows
    L, M = [], []
    for s in range(n_sets):
        meta, posts = demo_clips(seed=10 * s)
        meta["id"] = meta.id + f"_{s}"; posts = {k + f"_{s}": v for k, v in posts.items()}
        long, clips = run_clips([(c, c) for c in meta.id], lambda c, i: posts[c], candidate_layers(DEMO_85_1),
                                DEMO_85_1, progress=False)
        L.append((long, clips)); M.append(meta)
    meta = pd.concat(M, ignore_index=True); meta["speaker"] = meta.id.str[0] + meta.id.str[-1]
    rows = labelled_rows(pd.concat([l for l, _ in L]), pd.concat([c for _, c in L]), meta, DEMO_85_1,
                         {"madd_aared_len": lambda y: y == 4, "qalqalah": lambda y: y == 1})
    return Judge(JudgeConfig(alpha=alpha, beta=beta, duration_target="expected")).fit(
        rows, ~rows.correct.to_numpy(), rows.speaker.to_numpy())
