"""Hafs v1 freeze: what is frozen, how it is fingerprinted, and the snapshots the freeze test compares against.

`scripts/freeze_hafs.py` writes `baselines/hafs_v1/` once; `test_hafs_freeze.py` re-derives everything here and
compares. Both sides call the same functions, so the script and the test cannot drift apart.

Hashes are taken over the file's bytes with CRLF folded to LF (`sha256_lf`). With `core.autocrlf=true` a Windows
checkout holds CRLF text where a Colab (Linux) checkout of the same commit holds LF, and the freeze must agree on
both machines. Binary files are unaffected (they do not contain CRLF pairs that git would convert)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASELINE_DIR = Path(__file__).resolve().parent / "baselines" / "hafs_v1"
MANIFEST = BASELINE_DIR / "MANIFEST.json"
PROFILE_SNAPSHOT = BASELINE_DIR / "profiles_hafs.json"
SLOT_SNAPSHOT = BASELINE_DIR / "slots_golden_ayat.json"

# repo-relative paths, '/' separated
FROZEN_FILES = (
    "notebooks/stage3_out/judge.json",
    "notebooks/stage3_out/stage3_report.csv",
    "notebooks/stage3_out/stage3_thresholds.csv",
    "notebooks/stage3_out/stage3_summary.txt",
    "tajweed_eval/eval/golden/api_v1_demo.json",
)
HAFS_PROFILES = ("hafs_shatibiyya", "hafs_tayyiba", "hafs_tayyiba_qasr")
HEADLINE_COLUMNS = ("speakers", "n_ok", "n_err", "FR", "FA", "caught", "coverage", "uncertain", "not_judged",
                    "suppressed", "AUC", "AUC_lo", "AUC_hi", "macro_F1_decided", "forced_F1")


def sha256_lf(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_hashes(repo: Path = REPO) -> dict:
    return {rel: sha256_lf(repo / rel) for rel in FROZEN_FILES}


def headline_metrics(repo: Path = REPO) -> dict:
    """The `ALL` rows of stage3_report.csv, one per band (all / adult / child)."""
    import pandas as pd
    rep = pd.read_csv(repo / "notebooks/stage3_out/stage3_report.csv")
    out = {}
    for _, r in rep[rep.label == "ALL"].iterrows():
        out[str(r.band)] = {c: (None if pd.isna(r[c]) else (int(r[c]) if c in ("speakers", "n_ok", "n_err")
                                                             else round(float(r[c]), 6)))
                            for c in HEADLINE_COLUMNS if c in rep.columns}
    return out


def _key(k) -> str:
    return f"{k[0].value}@{k[1]}" if isinstance(k, tuple) else k.value


def _val(v):
    return v if isinstance(v, (bool, int, float, type(None))) else str(v)


def profile_snapshot(names: tuple = HAFS_PROFILES) -> dict:
    """Profiles as plain JSON: every allowed set and expected value, keyed `rule` or `rule@pause`."""
    from tajweed_eval.rules import PROFILES
    out = {}
    for n in names:
        p = PROFILES[n]
        out[n] = {"name": p.name, "riwayah": p.riwayah, "constraints": list(p.constraints),
                  "allowed": {_key(k): sorted((_val(x) for x in v), key=str)
                              for k, v in sorted(p.allowed.items(), key=lambda kv: _key(kv[0]))},
                  "expected": {_key(k): _val(v) for k, v in sorted(p.expected.items(), key=lambda kv: _key(kv[0]))}}
    return out


def slot_snapshot() -> dict:
    """Every golden ayah read whole and stopped at its end (Uthmani layer only, so no quran_transcript version
    can move it): the `tag_all()` slot ids with their allowed and expected values under hafs_shatibiyya."""
    from tajweed_eval.rules.extended import tag_all
    from tajweed_eval.text import build_reference
    ayat = json.loads((REPO / "tajweed_eval/eval/golden/ayat.json").read_text(encoding="utf-8"))["ayat"]
    out = {}
    for key in sorted(ayat, key=lambda k: tuple(int(x) for x in k.split(":"))):
        sura, aya = (int(x) for x in key.split(":"))
        ref = build_reference(sura, aya, phonetize=False)
        out[key] = [[s.id, sorted((_val(x) for x in s.allowed), key=str), _val(s.expected)] for s in tag_all(ref)]
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False) + "\n", encoding="utf-8",
                    newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
