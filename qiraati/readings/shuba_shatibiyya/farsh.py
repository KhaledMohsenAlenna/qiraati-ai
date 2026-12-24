"""Where Shu'bah 'an 'Asim (by way of ash-Shatibiyyah) reads differently from Hafs 'an 'Asim, as edits of the Tanzil
Hafs text that quran_transcript phonetizes.

Both narrators transmit from 'Asim and share the Kufan count (6236 ayat), the mushaf rasm, and the usul of the
madd (tawassut of muttasil and munfasil), noon / meem, ghunna and qalqala. What differs is a finite farsh list and a
few usul points. Only the points below are encoded; each one is reported as its own slot so the reader sees exactly
where the two narrations part. Every entry is checked against the Hafs word it replaces: if the Hafs text ever
differs, building the reference fails instead of guessing.

Status: (verify) every entry with a qualified teacher of the Ten before any of it is calibrated. Until then the
registry keeps Shu'bah `uncalibrated_drill_only`: its slots are measured and hinted, never graded, never red.

Sources the list follows (standard references of the Shatibiyyah): the matn (abyat on ha al-kinaya, the saktat of
Hafs, imala of the muqatta'at) and its usual commentaries. Kinds:

  farsh   a word read with other harakat (ha al-kinaya, مَجْرَاهَا, the two hamzas of ءَأَعْجَمِيٌّ)
  idraj   Hafs's saktat are Hafs's own: Shu'bah reads on (idraj), with idgham where the sakt kept two letters apart
          (مَن رَّاقٍ ، بَل رَّانَ)
  imala   the imala (idja') of letter names in the muqatta'at (الر ، طه ، يس ، حم ، كهيعص) (verify)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SHADDA = "ّ"
_VOWEL_THEN_SHADDA = re.compile("([ًٌٍَُِْ])" + SHADDA)


def tanzil_order(s: str) -> str:
    """Tanzil writes shadda BEFORE the vowel on the same letter (دِّ is D, SHADDA, KASRA); editors and Unicode
    normalisation often store the vowel first. The tokenizer does not care, but the farsh check compares words
    exactly and quran_transcript reads the text as written, so every table string is put in Tanzil's order."""
    return _VOWEL_THEN_SHADDA.sub(lambda m: SHADDA + m.group(1), s)


@dataclass(frozen=True)
class FarshEdit:
    sura: int
    aya: int
    word: int                    # 0-based word index in the Tanzil Hafs ayah
    hafs: str                    # the exact Hafs word (checked)
    shuba: str                   # the word as Shu'bah reads it (written in Tanzil conventions)
    kind: str                    # farsh | idraj
    note_en: str
    note_ar: str

    def __post_init__(self):
        object.__setattr__(self, "hafs", tanzil_order(self.hafs))
        object.__setattr__(self, "shuba", tanzil_order(self.shuba))


# Tanzil text carries small dabt marks (open tanween ۭ, iqlab mim ۢ): the Hafs strings are copied verbatim.
FARSH: tuple[FarshEdit, ...] = (
    FarshEdit(48, 10, 20, "عَلَيْهُ", "عَلَيْهِ", "farsh",
              "ha al-kinaya with kasra (Hafs alone reads it with damma); the lam of the Name after it is then light",
              "هاء الكناية مكسورة (ضمّها حفصٌ وحده)، فتُرقَّق لام لفظ الجلالة بعدها"),
    FarshEdit(18, 63, 10, "أَنسَىٰنِيهُ", "أَنسَىٰنِيهِ", "farsh",
              "ha al-kinaya with kasra (Hafs alone reads it with damma)",
              "هاء الكناية مكسورة (ضمّها حفصٌ وحده)"),
    FarshEdit(25, 69, 6, "فِيهِۦ", "فِيهِ", "farsh",
              "no silah on the ha (the silah of فِيهِۦ مُهَانًا is Hafs's and Ibn Kathir's)",
              "بلا صلة للهاء (الصلة في «فيهِۦ مهانًا» لحفص وابن كثير)"),
    FarshEdit(3, 75, 7, "يُؤَدِّهِۦٓ", "يُؤَدِّهْ", "farsh",
              "the ha of يُؤَدِّهْ is read sakin (iskan), without silah",
              "إسكان هاء «يُؤَدِّهْ» بلا صلة"),
    FarshEdit(3, 75, 15, "يُؤَدِّهِۦٓ", "يُؤَدِّهْ", "farsh",
              "the ha of يُؤَدِّهْ is read sakin (iskan), without silah",
              "إسكان هاء «يُؤَدِّهْ» بلا صلة"),
    FarshEdit(11, 41, 5, "مَجْر۪ىٰهَا", "مُجْرَىٰهَا", "farsh",
              "مُجْرَاهَا with damma on the mim and no imala (the imala is Hafs's)",
              "«مُجْراها» بضمّ الميم ولا إمالة (الإمالة لحفص)"),
    FarshEdit(41, 44, 8, "ءَا۬عْجَمِىٌّۭ", "ءَأَعْجَمِىٌّۭ", "farsh",
              "both hamzas said in full (tahqiq); Hafs eases the second (tasheel)",
              "تحقيق الهمزتين (وحفصٌ يُسهّل الثانية)"),
    FarshEdit(75, 27, 1, "مَنْ", "مَن", "idraj",
              "no sakt: the noon is merged into the ra (مَرَّاقٍ)",
              "بلا سكت، مع إدغام النون في الراء «مَرَّاق»"),
    FarshEdit(75, 27, 2, "رَاقٍۢ", "رَّاقٍۢ", "idraj",
              "the ra receives the merged noon (doubled)", "الراء مشدّدة بالإدغام"),
    FarshEdit(83, 14, 1, "بَلْ", "بَل", "idraj",
              "no sakt: the lam is merged into the ra (بَرَّانَ)",
              "بلا سكت، مع إدغام اللام في الراء «بَرَّان»"),
    FarshEdit(83, 14, 2, "رَانَ", "رَّانَ", "idraj",
              "the ra receives the merged lam (doubled)", "الراء مشدّدة بالإدغام"),
)

# Hafs's saktat where nothing in the text changes for Shu'bah (no letter meets across them): the reading simply
# goes on. Hafs's text has the small sin (ۜ) only in 36:52 inside the ayah; 18:1 is the end of the ayah.
SAKT_MARK = "ۜ"
IDRAJ_AYAT = {(18, 1), (36, 52), (75, 27), (83, 14)}

# Imala of letter names in the muqatta'at for Shu'bah (verify): (sura, aya) -> letters whose name is inclined.
# The phonetizer spells a letter name as consonant + fatha + alif(s); imala replaces that fatha / alif with the model's
# FATHA_MOMALA / ALIF_MOMALA tokens (same length, so the character mappings do not move).
MUQATTAAT_IMALA = {
    **{(s, 1): ("ر",) for s in (10, 11, 12, 14, 15)},            # الر
    (13, 1): ("ر",),                                              # المر
    (19, 1): ("ه", "ي"),                                          # كهيعص
    (20, 1): ("ط", "ه"),                                          # طه
    (36, 1): ("ي",),                                              # يس
    **{(s, 1): ("ح",) for s in range(40, 47)},                    # حم (40-46)
}


def edits_for(sura: int, aya: int) -> tuple[FarshEdit, ...]:
    return tuple(e for e in FARSH if (e.sura, e.aya) == (sura, aya))


class FarshMismatch(RuntimeError):
    """The Hafs text no longer has the word a farsh entry replaces: the table must be re-checked, not guessed."""


def apply(hafs_text: str, sura: int, aya: int) -> tuple[str, tuple[FarshEdit, ...]]:
    """(Shu'bah text, the edits applied). The word count never changes; a sakt sign is removed where Shu'bah reads
    on (idraj)."""
    words = hafs_text.split(" ")
    done = []
    for e in edits_for(sura, aya):
        if e.word >= len(words) or words[e.word] != e.hafs:
            got = words[e.word] if e.word < len(words) else None
            raise FarshMismatch(f"{sura}:{aya} word {e.word}: expected {e.hafs!r}, the Hafs text has {got!r}")
        words[e.word] = e.shuba
        done.append(e)
    text = " ".join(words)
    if (sura, aya) in IDRAJ_AYAT:
        text = text.replace(SAKT_MARK, "")
    return text, tuple(done)


__all__ = ["FARSH", "FarshEdit", "FarshMismatch", "IDRAJ_AYAT", "MUQATTAAT_IMALA", "apply", "edits_for"]
