"""quran-muaalem phoneme symbols (the phonetic alphabet of quran_transcript): one character per CTC token."""
from __future__ import annotations

from dataclasses import dataclass, field

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
DAMMA_MOKHTALASA, FATHA_MOMALA = "ؙ", "۪"
QALQALA = "ڇ"          # ڇ
NOON_MOKHFAH = "ں"     # ں  hidden noon (ikhfa)
MEEM_MOKHFAH = "۾"     # ۾  hidden meem (iqlab, ikhfa shafawi)
ALIF, WAW_MADD, YAA_MADD, ALIF_MOMALA = "ا", "ۥ", "ۦ", "ـ"
HAMZA_MOSAHALA = "ٲ"
SAKT = "ۜ"

HARAKAT = {FATHA, DAMMA, KASRA, DAMMA_MOKHTALASA, FATHA_MOMALA}
MADD_TOKENS = {ALIF, WAW_MADD, YAA_MADD, ALIF_MOMALA}
RESIDUALS = HARAKAT | {QALQALA, SAKT}
PLOSIVE_TOKENS = set("ءبتدطقكج")
GHUNNA_TOKENS = {"ن", "م", NOON_MOKHFAH, MEEM_MOKHFAH, "ي", "و"}


def is_consonant(tok: str) -> bool:
    return tok not in MADD_TOKENS and tok not in RESIDUALS


@dataclass(frozen=True)
class Vocab:
    """Token <-> id for the phoneme head, blank id, and (positive, negative) class ids per sifa head."""
    tok2id: dict
    blank: int
    sifa: dict = field(default_factory=dict)       # level -> (pos_id, neg_id), e.g. "ghonna" -> (1, 2)

    @property
    def id2tok(self) -> dict:
        return {i: t for t, i in self.tok2id.items()}

    def ids(self, tokens: str) -> list[int]:
        missing = {t for t in tokens if t not in self.tok2id}
        if missing:
            raise KeyError(f"tokens not in the model vocabulary: {sorted(missing)}")
        return [self.tok2id[t] for t in tokens]
