"""Phonetizer: turns one chunk of a reading's text into a PhoneticLayer (phonemes + per-character mappings).

`build_reference(..., phonetizer=None)` keeps the Hafs path exactly as it was (quran_transcript with the default
Hafs moshaf, or the `moshaf` passed in). A non-Hafs reading supplies its own Phonetizer: quran_transcript only
phonetizes Hafs (its MoshafAttributes.rewaya is Literal['hafs']), so every other reading brings its own.

A phonetizer must return mappings for every character of the chunk, (ph_start, ph_end, deleted), in the same shape
`text.mapping_check.check_mappings` validates, because slot -> phoneme spans are built from them."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from .pauses import PauseVariant
from .reference import PhoneticLayer
from .uthmani import Tokens


@runtime_checkable
class Phonetizer(Protocol):
    riwayah: str

    def phonetize(self, text: str, tokens: Tokens, variant: PauseVariant) -> PhoneticLayer:
        """The layer for words [variant.first_word, variant.last_word] of `text`, with that variant's stop/start."""
        ...


class QuranTranscriptHafs:
    """The existing Hafs phonetizer (quran_transcript) as a Phonetizer. With moshaf=None it uses the same default
    Hafs moshaf as build_reference; ImportError propagates when quran_transcript is not installed."""
    riwayah = "hafs"

    def __init__(self, moshaf=None):
        self.moshaf = moshaf

    def phonetize(self, text: str, tokens: Tokens, variant: PauseVariant) -> PhoneticLayer:
        from .reference import _phonetize, default_moshaf
        return _phonetize(text, tokens, variant, self.moshaf if self.moshaf is not None else default_moshaf())


__all__ = ["Phonetizer", "QuranTranscriptHafs"]
