"""Shu'bah's text: the Tanzil Hafs text (same mushaf rasm, same Kufan count) with the farsh edits applied."""
from __future__ import annotations

from functools import lru_cache

from tajweed_eval.text import Reference, build_reference

from . import farsh


@lru_cache(maxsize=4096)
def hafs_text(sura: int, aya: int) -> str:
    from quran_transcript import Aya  # type: ignore
    return Aya(sura, aya).get().uthmani


@lru_cache(maxsize=4096)
def shuba_text(sura: int, aya: int) -> str:
    """The ayah as Shu'bah reads it (Kufan numbering, identical to Hafs)."""
    return farsh.apply(hafs_text(sura, aya), sura, aya)[0]


def build_shuba_reference(sura: int, aya: int, pause_after: tuple[int, ...] = (), *, phonetize: bool = True) -> Reference:
    """A Reference(riwayah="shuba") on Shu'bah's text, tagged by the Shu'bah tagger and (phonetize=True) phonetized by
    ShubaPhonetizer. Every Shu'bah slot is drill-only until the farsh table is reviewed (registry)."""
    from . import tagger
    tagger.register()
    phon = None
    if phonetize:
        from .phonetizer import ShubaPhonetizer
        phon = ShubaPhonetizer(sura, aya, hafs_text(sura, aya))
    return build_reference(sura, aya, uthmani=shuba_text(sura, aya), riwayah="shuba", pause_after=pause_after,
                           phonetize=bool(phonetize), phonetizer=phon)


__all__ = ["build_shuba_reference", "hafs_text", "shuba_text"]
