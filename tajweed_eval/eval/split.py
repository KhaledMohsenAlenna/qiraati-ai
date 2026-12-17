"""The frozen development / held-out split (decided 2026-12-11).

Every child reader and ~20% of adult readers are held out, chosen by a salted hash of the reader id: the choice
does not depend on row order, on which other readers exist, or on any label, so rebuilding it from the same data
gives the same file. Milestones M0-M3 are developed and reported on the development readers only; the held-out
readers are evaluated once, at M4 (run_stage3(part="holdout", unseal=True)).

The file carries a checksum over its content, so an edited or regenerated split is detected on load."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SALT = "tajweed-eval/holdout/v1"
HOLDOUT_FRAC = 0.20
CHILD_AGE = 12.0
FORMAT = "tajweed-split/1"


class SplitError(ValueError):
    pass


def _rank(speaker: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{speaker}".encode()).hexdigest()


def checksum(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def make_split(meta: pd.DataFrame, holdout_frac: float = HOLDOUT_FRAC, salt: str = SALT,
               child_age: float = CHILD_AGE, source: str = "obadx/qdat_bench") -> dict:
    """meta: one row per clip with `speaker` (the reader, not the clip) and `age`. Refuses clip-id speakers, since a
    split by clip would leak a reader across the two parts."""
    if "speaker" not in meta or "age" not in meta:
        raise SplitError("meta needs `speaker` and `age` columns")
    spk = meta["speaker"].astype(str)
    if spk.str.startswith("clip:").any() or ("id" in meta and (spk == meta["id"].astype(str)).all()):
        raise SplitError("speakers are clip ids, not readers: fix reader ids before freezing a split")
    age = pd.to_numeric(meta["age"], errors="coerce")
    child = pd.Series((age < child_age).to_numpy(), index=spk).groupby(level=0).any()
    children = sorted(child[child].index)
    adults = sorted(child[~child].index, key=lambda s: _rank(s, salt))
    n_hold = int(round(holdout_frac * len(adults)))
    payload = {"format": FORMAT, "source": source, "salt": salt, "holdout_frac": holdout_frac, "child_age": child_age,
               "n_clips": int(len(meta)),
               "holdout_adults": sorted(adults[:n_hold]), "holdout_children": children,
               "dev": sorted(adults[n_hold:])}
    payload["sha256"] = checksum(payload)
    return payload


def save_split(split: dict, path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def load_split(path, expect_sha256: str | None = None) -> dict:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if split.get("format") != FORMAT:
        raise SplitError(f"{path}: not a {FORMAT} file")
    if checksum(split) != split.get("sha256"):
        raise SplitError(f"{path}: content does not match its checksum (edited or corrupted)")
    if expect_sha256 and split["sha256"] != expect_sha256:
        raise SplitError(f"{path}: checksum {split['sha256'][:12]} is not the frozen {expect_sha256[:12]}")
    return split


def holdout(split: dict) -> set:
    return set(split["holdout_adults"]) | set(split["holdout_children"])


def part_of(speakers, split: dict) -> np.ndarray:
    """'dev', 'holdout' or 'unknown' (a reader the split never saw) for each speaker."""
    dev, hold = set(split["dev"]), holdout(split)
    return np.array(["dev" if s in dev else "holdout" if s in hold else "unknown" for s in map(str, speakers)])


def summary(split: dict, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Readers per part; with labelled rows, slots and errors per label and part (to see the held-out part is not
    starved of any error type)."""
    if rows is None:
        return pd.DataFrame([{"part": "dev", "readers": len(split["dev"])},
                             {"part": "holdout (adults)", "readers": len(split["holdout_adults"])},
                             {"part": "holdout (children)", "readers": len(split["holdout_children"])}])
    r = rows.assign(part=part_of(rows.speaker, split), wrong=~rows.correct.astype(bool))
    t = r.groupby(["label", "part"]).agg(slots=("wrong", "size"), errors=("wrong", "sum"), readers=("speaker", "nunique"))
    return t.unstack("part").fillna(0).astype(int)
