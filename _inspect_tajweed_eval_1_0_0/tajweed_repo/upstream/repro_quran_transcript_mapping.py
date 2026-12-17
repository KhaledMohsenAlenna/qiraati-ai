"""Minimal reproduction for quran-transcript: character->phoneme positions drift inside 5:109 (words 7-14).

Standalone: needs only `pip install quran-transcript`. It phonetizes the chunk, checks one invariant, and bisects
the phonetizer's operations to name the first one that breaks it.

Invariant: in the output mapping, the non-deleted spans tile the phoneme string, so every character's start equals
the running sum of the lengths of the characters before it. Observed (quran-transcript 0.7.x): from ك of إِنَّكَ
through عَلَّـٰمُ the starts are 4 too small (an overlap where the block starts, a 4-phoneme gap where it ends),
while every length is right.

    python upstream/repro_quran_transcript_mapping.py
"""
from importlib.metadata import version

from quran_transcript import Aya, MoshafAttributes, quran_phonetizer
from quran_transcript.phonetics.conv_base_operation import init_mappings
from quran_transcript.phonetics.operations import QuranPhonemesPhonetizer

MOSHAF = MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4, madd_mottasel_waqf=4,
                          madd_aared_len=4)


def spans(mappings):
    out = []
    for m in mappings:
        s, e = (m.start, m.end) if hasattr(m, "start") else m.pos
        out.append((int(s), int(e), bool(getattr(m, "deleted", False))))
    return out


def first_break(text, phonemes, sp):
    """(char index, char, mapped start, running-sum start) of the first character violating the invariant."""
    pos = 0
    for i, (s, e, d) in enumerate(sp):
        if s != pos:
            return i, text[i], s, pos
        pos += e - s
    return None if pos == len(phonemes) else (len(sp), "<end>", pos, len(phonemes))


def main():
    words = Aya(5, 109).get().uthmani.split(" ")
    chunk = " ".join(words[7:15])
    print("quran-transcript", version("quran-transcript"))
    print("chunk:", chunk)
    out = quran_phonetizer(chunk, MOSHAF, remove_spaces=True)
    sp = spans(out.mappings)
    print("phonemes:", out.phonemes, f"({len(out.phonemes)})")
    for i, (ch, (s, e, d)) in enumerate(zip(chunk, sp)):
        print(f"  {i:3d} {ch!r:6} {s:3d}-{e:<3d} {'deleted' if d else out.phonemes[s:e]}")
    brk = first_break(chunk, out.phonemes, sp)
    print("invariant:", "holds" if brk is None else f"BROKEN at char {brk[0]} {brk[1]!r}: start {brk[2]}, "
          f"running sum {brk[3]}")

    # bisect the operations (spaces kept here, as in the phonetizer before remove_spaces)
    ph = QuranPhonemesPhonetizer()
    text, mappings = chunk, init_mappings(chunk)
    for op in ph.single_space_ops:
        text, mappings = op.sub(text, mappings)
    for op in ph.ops:
        text, mappings = op.apply(text, MOSHAF, mappings, sura_idx=5)
        b = first_break(chunk, text, spans(mappings))
        if b is not None:
            print(f"first operation that breaks the invariant: {type(op).__name__} "
                  f"(char {b[0]} {b[1]!r}: start {b[2]}, running sum {b[3]})")
            break
    else:
        print("no single operation breaks it before remove_spaces; check remove_spaces")


if __name__ == "__main__":
    main()
