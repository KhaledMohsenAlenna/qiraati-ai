# Warsh dabt (KFGQPC UthmanicWarsh encoding) vs. the core's Tanzil conventions

**Status: IMPLEMENTED, USED ONLY IN THE EXPLICIT WARSH DRILL MODE, NOT SIGNED** (`dabt.SIGNED = False`).
`text.build_warsh_drill_reference()` maps the text with `dabt.py` and hands it to the Warsh tagger; every slot it
produces is drill-only. `text.build_warsh_reference()` (inspection) still returns the verbatim text, and the Warsh
tagger refuses any reference that was not mapped. Hafs is not touched.

## Why a mapping is needed

The core text layer reads Tanzil's Hafs dabt. The KFGQPC Warsh text uses the Maghribi dabt of the printed Warsh
mushaf. `tokenize()` accepts all 6214 Warsh ayat without an error, but the core would misread them silently: every
hamzat al-wasl as tashil, taqlil as Hafs imala, the Maghribi tanween as no tanween, a hamza written with a combining
mark as no hamza, the silent alif of naql as a madd.

## The rules (counts over the whole text; golden tests in `tajweed_eval/eval/test_warsh_dabt.py`)

| Rule | Count | Verbatim Warsh | Becomes | Note |
|---|---:|---|---|---|
| R1 wasl_marked | 10709 | اِ۬لْحَمْدُ، اِ۪سْتَوْقَدَ | ٱلْحَمْدُ | the vowel with the sila dot is the **linking vowel of the previous word** (meta `wasl_link`) |
| R1b wasl_zero | 147 | اُ۟عْبُدُواْ | ٱعْبُدُوا۟ | |
| R2 wasl_prefix | 2734 | بِالْغَيْبِ، وَبِالْيَوْمِ، وَادْعُواْ، فَاتَّقُواْ، فَانفَجَرَتْ | بِٱلْغَيْبِ … | bare alif after 1-2 prefixes before lam or a sakin / doubled / bare letter |
| R3 silent_alif | 3714 | كَفَرُواْ، مِاْئَةَ | كَفَرُوا۟ | |
| R3b silent_waw | 356 | أُوْلَٰٓئِكَ، كُفَّارٌ ا۟وْلَٰٓئِكَ | أُو۟لَٰٓئِكَ | also after a silent naql carrier |
| R4 tanween | 6666 | قَدِيرٞ، بِسُورَةٖ، مَرَضاٗ | قَدِيرٌ … | |
| R4b tanween_carrier | 3164 | مَرَضاٗ، هُدىٗ، سَمِيعاَۢ | مَرَضًا، هُدًى، سَمِيعًۢا | |
| R4c tanween_iqlab | 233 | صُمُّۢ، كَافِرِۢ | صُمٌّۢ | iqlab tanween written as vowel + meem: without it iqlab is missed |
| R5 final_ya | 2969 | فِے، شَےْءٖ | فِى، شَىْءٍ | |
| R6 tashil_dot | 34 | يُوَ۬اخِذُكُمُ | unchanged | |
| R7 taqlil_or_imala | 1877 | مُوس۪ىٰٓ، وَأَبْصٰ۪رِهِمُۥٓ | مُوسَىٰٓ، وَأَبْصَٰرِهِمُۥٓ | the sign stands for the fatha; kept as meta, never core IMALA |
| R8 doubled_lam | 1685 | اَ۬لذِينَ، اَ۬لتِے، لِلهِ، اَ۬ليْلِ | ٱلَّذِينَ، ٱلَّتِى، لِلَّهِ | pronunciation unchanged; النبيء / النبوءة / لما are Nafi' readings and are NOT touched |
| R10a naql_damma | 102 | فَقَدُ ا۟وتِيَ، كُفَّارٌ ا۟وْلَٰٓئِكَ | carrier alif silent | the former "U1": naql of a damma |
| R10b naql | 1593 | قَدَ اَفْلَحَ، خَلَوِ اِلَىٰ | قَدَ ا۟فْلَحَ | the former "U2" |
| R10c naql_badal | 173 | وَإِذَ اٰتَيْنَا | unchanged, meta | the former "U3": naql then badal |
| R10d naql_article | 1282 | اِ۬لَارْضِ، وَبِالَاخِرَةِ | ٱلَا۟رْضِ / ٱلَاخِرَةِ | carrier silent, or the badal alif kept where `sites/warsh_sites.json` says so (202 sites) |
| R10s naql_ibtida | 332 | ayah-initial اِنَّ (4:57) | إِنَّ | an ayah read alone starts on the hamza |
| R11 hamzatain | 47 | جَآءَ اَجَلُهُمْ، جَآءَ امْرُنَا | unchanged, meta | second of two hamzas across words |
| R12 hamza_compose | 666 | أَنۢبِئْهُم (ي + U+0654) | أَنۢبِئْهُم (ئ) | the core recognises only the precomposed hamza letters |

Every output character maps back to the verbatim text (`Normalised.src`); word indices never move.

## Checks

* **Spelling** (`scripts/warsh_dabt_crosscheck.py`): words with the same skeleton as Tanzil's Hafs word are spelled
  identically 54.5% of the time verbatim, **79.4% after the mapping** (77,085 pairs). The rest: Tanzil-only marks
  the core ignores (U+06ED, U+06E2 after tanween), genuine reading differences (naql, silah, ibdal, ya' al-idafa), and
  spelling variants the core treats alike (ي / ى with kasra).
* **Tagging** (`scripts/warsh_shared_rules_check.py`): on 34,763 words whose spelling and both neighbours are
  identical in the two texts (no ayah edge), the Hafs v1 rules tag Warsh **exactly** as Hafs: 34,763 / 34,763.
* **Idgham convention** (the former blocker): Warsh writes مَنْ يَّقُولُ (sukun on noon + shadda). The core treats a
  noon with sukun as sakin for ikhfa / idgham, and its izhar test does not fire before a doubled ي / و / ل / ر, so
  it tags idgham, not izhar. No mapping is needed; this is a golden test.

## Derived site table

`sites/warsh_sites.json` (`scripts/build_warsh_sites.py`): word alignment with Tanzil Hafs gives what the Warsh text
cannot show by itself: 202 naql_badal sites and 962 ibdal sites. It records the checksums of both texts and stays
reviewer-pending; the Hafs text is never read at runtime.

## Sign-off

| Item | Reviewer | Date | Decision |
|---|---|---|---|
| Rules R1-R12 as implemented | | | |
| Site table (naql_badal, ibdal) | | | |
| Drill ayat (`drills/drill_ayat.json`, 37 items / 34 ayat) | | | |
