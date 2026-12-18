# Warsh dabt (KFGQPC UthmanicWarsh encoding) vs. the core's Tanzil conventions

**Status: IMPLEMENTED, SWITCHED OFF, UNSIGNED.** The mapping is `dabt.py` (`ENABLED = False`), with golden tests in
`tajweed_eval/eval/test_warsh_dabt.py`. Nothing uses it: `text.build_warsh_reference()` returns the verbatim text,
refuses to phonetize, and no Warsh tagger is registered. It is switched on only after the reviewer signs below.

## Why a mapping is needed

The core text layer (`tajweed_eval/text/alphabet.py`) reads Tanzil's Hafs dabt. The KFGQPC Warsh text uses the
Maghribi dabt of the printed Warsh mushaf, encoded for the UthmanicWarsh font. `tokenize()` accepts all 6214 Warsh
ayat **without an error**, but several marks mean something else in each convention, so the core would misread them
silently: every hamzat al-wasl as a tashil, taqlil as Hafs imala, the Maghribi tanween as no tanween (losing ikhfa /
idgham / iqlab after it), final `ے` as an unknown letter.

## The rules (as implemented; counts over the whole text)

| Rule | Count | Verbatim Warsh | Becomes (Tanzil convention) | Note |
|---|---:|---|---|---|
| R1 wasl_marked | 10709 | اِ۬لْحَمْدُ، اُ۬لْمُفْلِحُونَ، اِ۪سْتَوْقَدَ | ٱلْحَمْدُ … | the vowel with the sila dot is the **linking vowel of the previous word** (1:1 follows the basmala's kasra, 1:2 follows -ينَ), kept as meta `wasl_link`, not a starting vowel |
| R1b wasl_zero | 147 | اُ۟عْبُدُواْ | ٱعْبُدُوا۟ | vowel + U+06DF on a word-initial alif |
| R2 wasl_prefix | 2653 | بِالْغَيْبِ، وَبِالْيَوْمِ، وَادْعُواْ، فَاتَّقُواْ | بِٱلْغَيْبِ … | unmarked alif after 1-2 prefix letters, before lam or a letter with sukun/shadda (a madd alif there always carries the maddah sign); لَا is untouched |
| R3 silent_alif | 3714 | كَفَرُواْ، مِاْئَةَ | كَفَرُوا۟، مِا۟ئَةَ | alif + sukun = never-pronounced alif |
| R3b silent_waw | 220 | أُوْلَٰٓئِكَ | أُو۟لَٰٓئِكَ | waw + sukun after damma (a madd waw is bare in this dabt) |
| R4 tanween | 6666 | قَدِيرٞ، بِسُورَةٖ، مَرَضاٗ | قَدِيرٌ، بِسُورَةٍ … | U+065E / U+0656 / U+0657 -> U+064C / U+064D / U+064B |
| R4b tanween_carrier | 3168 | مَرَضاٗ، هُدىٗ، رَغَداً، سَمِيعاَۢ | مَرَضًا، هُدًى، رَغَدًا، سَمِيعًۢا | tanween written after its alif / alif-maqsura carrier moves before it |
| R5 final_ya | 2996 | فِے، شَےْءٖ | فِى، شَىْءٍ | |
| R6 tashil_dot | 34 | يُوَ۬اخِذُكُمُ | unchanged | U+06EC on a non-alif letter is already the core's TASHEEL mark |
| R7 taqlil_or_imala | 1877 | مُوس۪ىٰٓ، وَأَبْصٰ۪رِهِمُۥٓ، طَه۪ | مُوسَىٰٓ، وَأَبْصَٰرِهِمُۥٓ | the sign is written **in place of the fatha**: the fatha comes back (Tanzil order: shadda, vowel, dagger) and the sign is kept as meta `taqlil_or_imala` for the Warsh rules registry, never as core IMALA |

Every output character maps back to the verbatim text (`Normalised.src`), and word indices never move.

## Unclassified (left unchanged, for the reviewer)

| Id | Count | Example | Likely meaning |
|---|---:|---|---|
| U1 bare_zero_initial_alif | 119 | ا۟وْلَٰٓئِكَ | unclear: a hamza written as a zero sign? |
| U2 vowel_only_initial_alif | 1906 | اَفْلَحَ (in قَدَ اَفْلَحَ)، اِلَىٰ (in خَلَوِ اِلَىٰ) | a naql site: the hamza whose vowel moved to the previous word (meta `naql_site?`) |
| U3 dagger_initial_alif | 177 | اٰتَيْنَا (in وَإِذَ اٰتَيْنَا) | naql onto a badal: ءَا with the hamza dropped |

## Cross-check against Tanzil's Hafs text

`scripts/warsh_dabt_crosscheck.py` aligns each sura's Warsh and Hafs words by skeleton (77,085 word pairs) and counts
identical spellings: **54.5% verbatim -> 76.4% after the mapping**. What remains, largest first:

* Tanzil-only marks the core ignores anyway: U+06ED after tanween (4434), U+06E2 after tanween (1814).
* **Real reading differences, correctly different:** naql (ٱلْأَرْضِ / ٱلَارْضِ 1229, أَلَمْ / أَلَمَ 842, U2/U3 sites),
  silat mim al-jam' (عَلَيْهِمْ / عَلَيْهِمُۥٓ 777), ibdal (يُؤْمِنُونَ / يُومِنُونَ 452), hamza dropped by naql (أَقُل / اَقُل 977,
  إِلَىٰ / اِلَىٰ 601).
* **Known gaps (not implemented, proposals to sign):**
  * R8 lafz al-jalala after a prefix is written without shadda: لِلهِ for Tanzil لِلَّهِ (1676). Pronunciation is the
    same; the core's lam-of-the-Name logic may expect the shadda.
  * R9 idgham dabt: noon sakin before idgham carries sukun and the next letter shadda (مَنْ يَّقُولُ, 695 + 679), where
    Tanzil writes مَن يَقُولُ. **The core reads an explicit sukun on noon as izhar**, so this must be resolved before
    ghunna / idgham rules run on Warsh text.
  * ya with kasra written ي where Tanzil writes ى (يَسْتَحْيِۦٓ / يَسْتَحْىِۦٓ 765): spelling only, to confirm.

The printed dabt also marks **one** wajh where Warsh has two (91:1 وَضُحَيٰهَا has no taqlil sign; 2:50 مُوس۪ىٰ has
one). Allowed sets therefore come from the reviewer-signed rules registry, never from the marks.

## Sign-off

| Item | Reviewer | Date | Decision |
|---|---|---|---|
| Rules R1-R7 (incl. R1b, R3b, R4b) as implemented | | | |
| Unclassified U1-U3: meaning and handling | | | |
| Proposed R8 (lafz al-jalala), R9 (idgham dabt) | | | |
| Drill ayat (`drills/drill_ayat.json`, 37 items / 34 ayat) | | | |
