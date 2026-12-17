"""Split Uthmani text into letter units with their marks and exact character offsets."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from .alphabet import (DAGGER_ALIF, HAMZA_ABOVE, HAMZA_LETTERS, KASHEEDA, MADDAH, PAUSE_MARKS, SHADDA, SILENT,
                       SILENT_IN_WASL, SUKUN, TASHEEL, VOWEL_OF)


@dataclass(frozen=True)
class Unit:
    """One written letter with its marks. `char` is the base letter as read: a dagger alif carried by a kasheeda
    becomes DAGGER_ALIF, a hamza carried by a kasheeda becomes 'ء'."""
    idx: int
    word: int
    pos: int
    char: str
    marks: str
    char_span: tuple[int, int]

    @property
    def vowel(self) -> str | None:
        """'a', 'u', 'i', 'an', 'un', 'in', 'sukun', or None for a bare letter."""
        for m in self.marks:
            if m in VOWEL_OF:
                return VOWEL_OF[m]
        return "sukun" if SUKUN in self.marks else None

    @property
    def shadda(self) -> bool: return SHADDA in self.marks
    @property
    def silent(self) -> bool: return SILENT in self.marks
    @property
    def silent_in_wasl(self) -> bool: return SILENT_IN_WASL in self.marks
    @property
    def maddah(self) -> bool: return MADDAH in self.marks
    @property
    def dagger(self) -> bool: return self.char == DAGGER_ALIF or DAGGER_ALIF in self.marks
    @property
    def is_hamza(self) -> bool: return self.char in HAMZA_LETTERS or TASHEEL in self.marks
    @property
    def bare(self) -> bool:
        """No haraka, tanween, sukun or shadda (madd letters; assimilated or hidden sakin letters)."""
        return self.vowel is None and not self.shadda


@dataclass(frozen=True)
class Tokens:
    units: tuple[Unit, ...]
    words: tuple[str, ...]
    word_spans: tuple[tuple[int, int], ...]        # unit index range [start, end) per word
    word_char_spans: tuple[tuple[int, int], ...]   # character range per word
    pause_marks: tuple[tuple[int, str], ...]       # (word index, mark) as written after that word


def tokenize(text: str) -> Tokens:
    units: list[Unit] = []
    cur: dict | None = None
    word, pos, w_start_u, w_start_c = 0, 0, 0, 0
    words, wspans, wcspans, pmarks = [], [], [], []

    def flush():
        nonlocal cur, pos
        if cur is not None and cur["char"] != KASHEEDA:          # a bare kasheeda is only stretching
            units.append(Unit(len(units), word, pos, cur["char"], cur["marks"], (cur["start"], cur["end"])))
            pos += 1
        cur = None

    def close_word(end_c):
        nonlocal word, pos, w_start_u, w_start_c
        if len(units) > w_start_u:
            words.append(text[w_start_c:end_c]); wspans.append((w_start_u, len(units))); wcspans.append((w_start_c, end_c))
            word += 1
        pos, w_start_u, w_start_c = 0, len(units), end_c + 1

    for i, ch in enumerate(text):
        if ch == " ":
            flush(); close_word(i)
        elif ch in PAUSE_MARKS:
            flush(); pmarks.append((max(word - (1 if len(units) == w_start_u else 0), 0), ch))
        elif ch == DAGGER_ALIF:
            if cur is not None and cur["char"] == KASHEEDA:
                cur["char"] = DAGGER_ALIF; cur["end"] = i + 1
            elif cur is not None and cur["char"] == "ى":
                cur["marks"] += ch; cur["end"] = i + 1
            else:
                flush(); cur = {"char": DAGGER_ALIF, "marks": "", "start": i, "end": i + 1}
        elif ch == HAMZA_ABOVE and cur is not None and cur["char"] == KASHEEDA:
            cur["char"] = "ء"; cur["end"] = i + 1
        elif unicodedata.category(ch).startswith("M"):
            if cur is not None:
                cur["marks"] += ch; cur["end"] = i + 1
        else:
            flush(); cur = {"char": ch, "marks": "", "start": i, "end": i + 1}
    flush(); close_word(len(text))
    return Tokens(tuple(units), tuple(words), tuple(wspans), tuple(wcspans), tuple(pmarks))
