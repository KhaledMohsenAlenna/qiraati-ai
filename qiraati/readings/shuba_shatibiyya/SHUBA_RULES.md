# Shu'bah 'an 'Asim (al-Shatibiyya): what this plugin encodes

Status: **uncalibrated_drill_only**. Every Shu'bah-specific finding is a practice hint and never red. Two
things must happen before graded verdicts: a reviewer signs off the entries below, and calibration
recordings with reviewer labels are collected.

Shu'bah and Hafs both transmit 'Asim's reading, so they share the Kufan count, the Hafs Uthmani text
(with the word-level edits below), and every usul rule. This covers noon and meem sakinah, ghunnah,
qalqalah, tafkheem and tarqeeq, lam rules, and madd tabi'i, lazim, 'arid and leen. Shu'bah differs in:

| Area | Hafs | Shu'bah | Where |
|---|---|---|---|
| Madd munfasil / muttasil | 4–5 / 4–5 | 4–5 / 4–5 (same profile; the reference is phonetized at 4) | all |
| Sakt (al-Shatibiyya) | sakt on عِوَجًا ۜ, مَّرْقَدِنَا ۜ, مَنْ ۜ رَاقٍ, بَلْ ۜ رَانَ | no sakt: joined (idraj) | 18:1, 36:52, 75:27, 83:14 |
| Idgham after idraj | — | مَن رَّاقٍ, بَل رَّانَ: idgham without ghunnah | 75:27, 83:14 |
| Farsh (word-level) | عَلَيْهُ ٱللَّهَ | عَلَيْهِ ٱللَّهَ (and the lam of the Name becomes light) | 48:10 |
| | أَنسَىٰنِيهُ | أَنسَىٰنِيهِ | 18:63 |
| | فِيهِۦ مُهَانًا | فِيهِ (no silah) | 25:69 |
| | يُؤَدِّهِۦٓ (×2) | يُؤَدِّهْ (sukun) | 3:75 |
| | مَجْر۪ىٰهَا (imalah) | مُجْرَىٰهَا | 11:41 |
| | ءَا۬عْجَمِىٌّ (tasheel) | ءَأَعْجَمِىٌّ (both hamzas) | 41:44 |
| Imalah of the opening letters | fath | ر in الر / المر (10–15, 13), ها يا in كهيعص (19), طا ها (20), يا in يس (36), حا in حم (40–46) | as listed |

## How it is assessed

- `farsh.py` applies the word edits to the Hafs text, with an exact-match check per word, so a text-source
  change fails loudly (`FarshMismatch`). The sakt mark is removed in the idraj ayat.
- `phonetizer.py` runs quran-transcript's Hafs phonetizer with Shu'bah's moshaf attributes (madd 4, all four
  saktat set to idraj). It applies imalah of the opening letters, and records the Hafs phoneme string as the
  alternative for every variation point.
- `tagger.py` keeps the shared core rules, drops Hafs's sakt slots, and adds three rules:
  - `shuba.farsh`: one slot per edited word.
  - `shuba.idraj`: the join at each sakt site.
  - `shuba.imala`: one slot per opening letter.
  
  Each slot is scored as an identity hypothesis: the CTC likelihood of Shu'bah's form against Hafs's.
- When the reciter uses the Hafs form at one of these points, the result is a practice hint, "Heard:
  Hafs's form", and not a letter error. The engine lets the reading rule settle words that differ between
  readings before the integrity gate can call them lahn jali.

## Open items (verify)

- Madd munfasil / muttasil for Shu'bah via al-Shatibiyya: the profile allows 4–5, as for Hafs. A reviewer
  should confirm this.
- The farsh list covers the well-known Shatibiyya differences that the model's phoneme set can express. It
  is not an exhaustive farsh of Shu'bah.
