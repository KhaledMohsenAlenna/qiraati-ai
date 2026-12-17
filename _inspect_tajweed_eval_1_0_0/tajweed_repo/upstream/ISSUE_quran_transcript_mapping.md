# Draft issue for quran-transcript: character→phoneme mapping positions drift after a doubled noon (5:109)

**Version:** quran-transcript 0.7.x (please fill in from the script output)

**What happens:** `quran_phonetizer(...).mappings` for 5:109 words 7–14
(`قَالُوا۟ لَا عِلْمَ لَنَآ إِنَّكَ أَنتَ عَلَّـٰمُ ٱلْغُيُوبِ`, Hafs, monfasel/mottasel/aared 4, `remove_spaces=True`)
gives the right *lengths* for every character, but the *start* positions of a block of characters are 4 too
small:

| char | mapped | correct | phonemes at mapped position |
|---|---|---|---|
| ن of إِنَّكَ | 27–31 | 27–31 | ✓ |
| ن of أَنتَ | 32–35 | 36–39 | `كَء` instead of `ںںں` |
| ل of عَلَّـٰمُ | 39–41 | 43–45 | `تَع` instead of `لل` |
| ٰ (dagger alif) of عَلَّـٰمُ | 42–44 | 46–48 | `َل` instead of `اا` |
| و of ٱلْغُيُوبِ | 55–59 | 55–59 | ✓ |

The phoneme string itself (61 symbols) is correct; only positions in the block from ك of إِنَّكَ through عَلَّـٰمُ
are displaced. As a result, the spans overlap at the start of the block and leave a 4-phoneme gap at its end.

**Expected:** the non-deleted spans tile the phoneme string: each start equals the running sum of the
preceding lengths.

**Reproduce:** `python repro_quran_transcript_mapping.py` (attached). It prints the full table, checks that
invariant, and bisects the operations to name the first one that breaks it. Please paste its output here.

**Workaround on our side:** positions rebuilt from the per-character lengths whenever they tile the phoneme
string exactly (`tajweed_eval/text/mapping_check.py`).
