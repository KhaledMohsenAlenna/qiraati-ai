"""Warsh 'an Nafi' (al-Azraq) text: the verbatim KFGQPC Warsh data, verified by SHA-256 on first use.

* Ayah numbers are Warsh's (Madani count, 6214 ayat), never Hafs numbers.
* The stored file is never modified. `aya_text()` removes only layout: the trailing ayah number (and the no-break
  space before it), hizb and sajda signs, and directional marks. Letters and every dabt mark are kept as published.
* There is no Hafs fallback anywhere: a Warsh reference is always built from this text.
* The KFGQPC dabt does not mean what the core's Tanzil conventions mean (see ../DABT.md). Until a reviewer signs the
  mapping, `build_warsh_reference()` builds the Uthmani layer for inspection only and refuses to phonetize; nothing
  tags Warsh text (no Warsh tagger is registered), so the core cannot misread it.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from tajweed_eval.text import Reference, build_reference

DATA = Path(__file__).resolve().parent / "data"
SOURCE = json.loads((DATA / "source.json").read_text(encoding="utf-8"))
N_AYAT = 6214
DABT_SIGNED = False          # flips only with the reviewer-signed mapping in DABT.md, implemented as dabt.py

_LAYOUT = re.compile(r"[  ]*[٠-٩]+\s*$")     # the ayah number at the end
_DROP = str.maketrans({"۞": None, "۩": None, "‏": None, "‎": None})   # ۞ ۩ and RLM/LRM


class WarshTextIntegrityError(RuntimeError):
    """The vendored text does not match its recorded checksum: it was altered (or converted) after vendoring."""


class WarshDabtNotSigned(RuntimeError):
    """Warsh text cannot go to the core tagger/phonetizer before the dabt mapping is reviewer-signed."""


def verify() -> str:
    """SHA-256 of the vendored file; raises unless it equals the recorded one."""
    path = DATA / SOURCE["text_file"]
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != SOURCE["sha256"]:
        raise WarshTextIntegrityError(f"{path.name}: sha256 {got} != recorded {SOURCE['sha256']} (a checkout that "
                                      "converted line endings? see /.gitattributes)")
    return got


@lru_cache(maxsize=1)
def _ayat() -> dict[tuple[int, int], str]:
    verify()
    rows = json.loads((DATA / SOURCE["text_file"]).read_text(encoding="utf-8-sig"))
    out = {(int(r["sura_no"]), int(r["aya_no"])): r["aya_text"] for r in rows}
    if len(out) != N_AYAT:
        raise WarshTextIntegrityError(f"expected {N_AYAT} ayat (Madani count), found {len(out)}")
    return out


def raw_aya_text(sura: int, aya: int) -> str:
    """The ayah exactly as published (with its number and layout marks). Warsh numbering."""
    try:
        return _ayat()[(sura, aya)]
    except KeyError:
        raise LookupError(f"{sura}:{aya} is not an ayah in the Warsh (Madani) count") from None


def aya_text(sura: int, aya: int) -> str:
    """The ayah's words and dabt, without its number, hizb / sajda signs or directional marks."""
    return " ".join(_LAYOUT.sub("", raw_aya_text(sura, aya)).translate(_DROP).split())


def ayat() -> tuple[tuple[int, int], ...]:
    return tuple(sorted(_ayat()))


def build_warsh_reference(sura: int, aya: int, pause_after: tuple[int, ...] = (), *, phonetizer=None) -> Reference:
    """A Reference(riwayah="warsh") on the Warsh text, Uthmani layer only, for inspection and drills display.
    Phonetizing (and hence tagging and scoring) waits for the signed dabt mapping."""
    if not DABT_SIGNED and phonetizer is not None:
        raise WarshDabtNotSigned("the KFGQPC Warsh dabt mapping (DABT.md) is not signed: no phonetic layer yet")
    return build_reference(sura, aya, uthmani=aya_text(sura, aya), riwayah="warsh", pause_after=pause_after,
                           phonetize=False if phonetizer is None else True, phonetizer=phonetizer)


def naql_hints(sura: int, aya: int) -> dict[int, str]:
    """Word index -> "naql_badal" for this ayah, from the derived sites table (dabt R10d)."""
    from .tagger import sites
    return {s["w"]: "naql_badal" for s in sites().get(f"{sura}:{aya}", []) if s["kind"] == "naql_badal"}


def build_warsh_drill_reference(sura: int, aya: int, pause_after: tuple[int, ...] = (), *,
                                phonetize: bool = False) -> Reference:
    """EXPLICIT WARSH DRILL MODE: the ayah's KFGQPC text mapped by dabt.py (hints from the sites table), as a
    Reference(riwayah="warsh") the registered Warsh tagger accepts. phonetize=True adds the WarshPhonetizer's
    expected phoneme sequence per pause variant (for forced alignment); it changes nothing about judging: while
    dabt.SIGNED is False and no Warsh judge is calibrated, every slot stays drill-only. Nothing here touches Hafs.
    The mapped text keeps a character map back to the verbatim text (`normalised(sura, aya).src`)."""
    from . import tagger
    tagger.register()
    norm = normalised(sura, aya)
    phon = None
    if phonetize:
        from .phonetizer import WarshPhonetizer
        phon = WarshPhonetizer(sura, aya, norm, pause_after=pause_after)
    ref = build_reference(sura, aya, uthmani=norm.text, riwayah="warsh", pause_after=pause_after,
                          phonetize=bool(phonetize), phonetizer=phon)
    tagger.remember(ref, norm)
    return ref


@lru_cache(maxsize=None)
def normalised(sura: int, aya: int):
    from . import dabt
    return dabt.normalise(aya_text(sura, aya), naql_hints(sura, aya))


def drill_ayat() -> dict:
    """The drill list (drills/drill_ayat.json). Every item is reviewer-pending until signed."""
    doc = json.loads((Path(__file__).resolve().parent / "drills" / "drill_ayat.json").read_text(encoding="utf-8"))
    if doc["text_sha256"] != SOURCE["sha256"]:
        raise WarshTextIntegrityError("the drill list was made against a different Warsh text")
    return doc


__all__ = ["DABT_SIGNED", "N_AYAT", "WarshDabtNotSigned", "WarshTextIntegrityError", "aya_text", "ayat",
           "build_warsh_reference", "drill_ayat", "raw_aya_text", "verify"]
