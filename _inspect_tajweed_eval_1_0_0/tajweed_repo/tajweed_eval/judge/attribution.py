"""Root-cause attribution: one mistake -> one correction. Uses rules/dependencies.py (letter > identity > sifa >
duration). A rejected upstream slot suppresses every downstream slot of its overlap group; a word whose letters were
not heard as expected (word_letter_conf below LETTER_MIN) suppresses every tajweed verdict in that word."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..rules.dependencies import resolve
from ..rules.types import Measure
from .verdict import NOT_JUDGED, REJECT, SUPPRESSED

LETTER_MIN = 0.35       # uncalibrated screen; tune when letter-error labels exist


def attribute(v: pd.DataFrame, letter_min: float = LETTER_MIN) -> pd.DataFrame:
    """v: one clip's (or many clips') judged rows with id, slot_id, word, measure, group_id, verdict.
    Adds root_cause and turns suppressed verdicts into SUPPRESSED (verdict_raw keeps the original)."""
    out = v.copy()
    out["verdict_raw"] = out["verdict"]
    out["root_cause"] = ""
    for cid, g in out.groupby("id", sort=False):
        groups = []
        for gid, gg in g.groupby("group_id", sort=False):
            groups.append(SimpleNamespace(id=gid, slots=[
                SimpleNamespace(id=r.slot_id, word=int(r.word), measure=Measure(r.measure)) for r in gg.itertuples()]))
        failed = set(g.loc[g.verdict == REJECT, "slot_id"])
        conf = g.get("word_letter_conf", pd.Series(np.nan, index=g.index))
        jali = set(g.loc[conf.astype(float) < letter_min, "word"].astype(int))
        sup = resolve(tuple(groups), failed, jali)
        for idx in g.index:
            s = sup.get(g.at[idx, "slot_id"])
            if s is not None and g.at[idx, "verdict"] != NOT_JUDGED:
                out.at[idx, "verdict"] = SUPPRESSED
                root = s.root_cause
                if not root.startswith("lahn_jali"):
                    r = g[g.slot_id == root].iloc[0]
                    root = f"{r['rule']} on {r.get('word_text', 'w' + str(r['word']))} ({root})"
                out.at[idx, "root_cause"] = root
    return out
