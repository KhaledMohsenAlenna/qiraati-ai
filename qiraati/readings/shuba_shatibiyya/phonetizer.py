"""ShubaPhonetizer: Shu'bah's expected phonemes, from quran_transcript's own phonetizer.

quran_transcript phonetizes Hafs only (MoshafAttributes.rewaya is Literal['hafs']), but every usul choice Shu'bah
shares with Hafs is a Hafs moshaf choice, and what differs is either text (farsh.py edits the words, so the
phonetizer reads Shu'bah's harakat) or a moshaf option (the four saktat: `idraj`). So the Shu'bah layer is the
phonetizer's output on the farsh-edited text under the Shu'bah moshaf. Two things are added on top:

* imala of letter names in the muqatta'at: the fatha / alif run of the letter's name becomes FATHA_MOMALA /
  ALIF_MOMALA, token for token (lengths and character mappings do not move);
* the Hafs alternative at every variation point: the same chunk is phonetized as Hafs reads it, and the differences
  (difflib opcodes) are kept per Shu'bah phoneme string, for the hypotheses (hypotheses.py) to ask the audio which of
  the two it heard.
"""
from __future__ import annotations

import difflib
from collections import OrderedDict
from dataclasses import replace

from tajweed_eval.text import tokenize
from tajweed_eval.text.phonetizer import QuranTranscriptHafs

from . import farsh

FATHA, FATHA_MOMALA, ALIF, ALIF_MOMALA = "َ", "۪", "ا", "ـ"
_ALT_MAX = 2048
_ALT: "OrderedDict[str, tuple]" = OrderedDict()   # Shu'bah chunk phonemes -> ((i1, i2, hafs_text), ...)


def shuba_moshaf():
    from quran_transcript import MoshafAttributes  # type: ignore
    return MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4,
                            madd_aared_len=4, sakt_iwaja="idraj", sakt_marqdena="idraj", sakt_man_raq="idraj",
                            sakt_bal_ran="idraj")


def hafs_moshaf():
    """Hafs as the ALTERNATIVE at Shu'bah's variation points: the core's default Hafs moshaf with Hafs's saktat read
    as sakt (the default `waqf` for عِوَجًا / مَرْقَدِنَا assumes a stop, which leaves no sakt to contrast in wasl)."""
    from quran_transcript import MoshafAttributes  # type: ignore
    return MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4,
                            madd_aared_len=4, sakt_iwaja="sakt", sakt_marqdena="sakt", sakt_man_raq="sakt",
                            sakt_bal_ran="sakt")


def alternatives(phonemes: str) -> tuple:
    """The Hafs alternative edits recorded for a Shu'bah chunk phoneme string (empty when none / unknown)."""
    return _ALT.get(phonemes, ())


def _remember(shuba_ph: str, hafs_ph: str) -> None:
    ops = tuple((i1, i2, hafs_ph[j1:j2]) for tag, i1, i2, j1, j2
                in difflib.SequenceMatcher(None, shuba_ph, hafs_ph, autojunk=False).get_opcodes() if tag != "equal")
    _ALT[shuba_ph] = ops
    _ALT.move_to_end(shuba_ph)
    while len(_ALT) > _ALT_MAX:
        _ALT.popitem(last=False)


def _imala(layer, tokens, sura: int, aya: int):
    """Apply muqatta'at imala to the layer of a chunk that contains the ayah's first word."""
    letters = farsh.MUQATTAAT_IMALA.get((sura, aya))
    if not letters or layer.first_word != 0:
        return layer
    ph = list(layer.phonemes)
    a, b = tokens.word_spans[0]
    for u in tokens.units[a:b]:
        if u.char not in letters:
            continue
        k = u.char_span[0] - layer.char_offset
        if not 0 <= k < len(layer.mappings):
            continue
        s, e, deleted = layer.mappings[k]
        if deleted or e <= s:
            continue
        for j in range(s, e):
            if ph[j] == FATHA:
                ph[j] = FATHA_MOMALA
            elif ph[j] == ALIF:
                ph[j] = ALIF_MOMALA
    return replace(layer, phonemes="".join(ph))


class ShubaPhonetizer:
    """Phonetizer protocol for riwayah "shuba" (text.phonetizer.Phonetizer)."""
    riwayah = "shuba"

    def __init__(self, sura: int, aya: int, hafs_text: str):
        self.sura, self.aya, self.hafs_text = sura, aya, hafs_text
        self._shuba = QuranTranscriptHafs(shuba_moshaf())
        self._hafs = QuranTranscriptHafs(hafs_moshaf())

    def phonetize(self, text, tokens, variant):
        layer = _imala(self._shuba.phonetize(text, tokens, variant), tokens, self.sura, self.aya)
        try:                                       # the Hafs reading of the same chunk, for the hypotheses
            h_tokens = tokenize(self.hafs_text)
            if len(h_tokens.words) == len(tokens.words):
                _remember(layer.phonemes, self._hafs.phonetize(self.hafs_text, h_tokens, variant).phonemes)
        except Exception:                          # no alternative: the variation slots stay unscored, not wrong
            _ALT.pop(layer.phonemes, None)
        return layer

    def model_ref(self, layer):
        """quran_transcript output for the model's sifa input (its phoneme head ignores it)."""
        from quran_transcript import quran_phonetizer  # type: ignore
        return quran_phonetizer(layer.text, shuba_moshaf(), remove_spaces=True)


__all__ = ["ShubaPhonetizer", "alternatives", "hafs_moshaf", "shuba_moshaf"]
