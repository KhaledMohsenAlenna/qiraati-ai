"""Navigation over a chunk of an ayah as it is read: which units are pronounced, what comes next, what a stop changes."""
from __future__ import annotations

from ..text.alphabet import HAMZAT_WASL, SMALL_WAW, SMALL_YAA
from ..text.reference import Reference
from ..text.uthmani import Unit


class ChunkContext:
    def __init__(self, ref: Reference, first_word: int, last_word: int, stop: bool = True):
        self.ref, self.U, self.ws = ref, ref.units, ref.word_spans
        self.first, self.last, self.stop = first_word, last_word, stop
        self.lo, self.hi = self.ws[first_word][0], self.ws[last_word][1]

    # --- what is said -------------------------------------------------------------------------------------------
    def is_tanween_carrier(self, i: int) -> bool:
        """An alif or alif maqsura written after tanween fath: silent in wasl (it becomes madd iwad at a stop)."""
        u = self.U[i]
        return (u.char in "اى" and u.bare and not u.dagger and i > 0 and self.U[i - 1].word == u.word
                and self.U[i - 1].vowel == "an")

    def assimilated(self, i: int) -> bool:
        """A bare consonant swallowed by a following doubled letter (the lam of a sun letter, د in قد تّ)."""
        u = self.U[i]
        if not u.bare or u.char in "اويى" or u.char in (SMALL_WAW, SMALL_YAA, HAMZAT_WASL) or u.dagger:
            return False
        return i + 1 < len(self.U) and self.U[i + 1].shadda and self.U[i + 1].word == u.word

    def pronounced(self, i: int) -> bool:
        u = self.U[i]
        if u.silent or self.is_tanween_carrier(i) or self.assimilated(i):
            return False
        if u.char == HAMZAT_WASL:
            return i == self.lo                   # said only when the chunk starts on it (with the ibtida vowel)
        if u.silent_in_wasl:
            return self.at_pause(u.word)
        return True

    def at_pause(self, word: int) -> bool:
        return self.stop and word == self.last

    # --- moving around ------------------------------------------------------------------------------------------
    def nxt(self, i: int) -> int | None:
        j = i + 1
        while j < self.hi and not self.pronounced(j):
            j += 1
        return j if j < self.hi else None

    def prv_in_word(self, i: int) -> int | None:
        w, j = self.U[i].word, i - 1
        while j >= self.ws[w][0] and not self.pronounced(j):
            j -= 1
        return j if j >= self.ws[w][0] else None

    def last_pronounced(self, word: int) -> int | None:
        a, b = self.ws[word]
        for j in range(b - 1, a - 1, -1):
            if self.pronounced(j):
                return j
        return None

    def ends_in_iwad(self, word: int) -> bool:
        """At a stop, tanween fath (not on ta marbuta) is read as an alif of 2."""
        j = self.last_pronounced(word)
        return self.at_pause(word) and j is not None and self.U[j].vowel == "an" and self.U[j].char != "ة"

    def stop_sakin(self, word: int) -> int | None:
        """The unit a stop makes sakin (the last pronounced letter), or None when the word ends in a madd or iwad."""
        if not self.at_pause(word) or self.ends_in_iwad(word):
            return None
        return self.last_pronounced(word)

    def first_of_next_word(self, word: int) -> Unit | None:
        return self.U[self.ws[word + 1][0]] if word < self.last else None

    def units_in_chunk(self):
        return range(self.lo, self.hi)
