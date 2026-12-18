# Warsh 'an Nafi' (al-Azraq) rule coverage

How to read the status columns:

* **Tagged**: the slot is found from the text, deterministically, and pinned by tests. Tagging runs only in the
  explicit drill mode (`text.build_warsh_drill_reference`), on the dabt-mapped KFGQPC text (DABT.md).
* **Judged**: nothing is judged for Warsh. There is no Warsh phonetic layer (quran_transcript is Hafs-only) and no
  Warsh judge (`judge_warsh_v1.json` is not calibrated), so every Warsh slot is `uncalibrated_drill_only`
  (qiraati.schema: no colour, no grade, never red). Warsh-only rules also have no hypotheses, so they are never scored
  even by mistake. No threshold here claims a confidence it does not have.

Counts are slots over the whole Warsh text (6214 ayat, each read whole with a stop at its end).

## Shared rules (Hafs v1 core, unchanged, on the mapped Warsh text)

Verified by `scripts/warsh_shared_rules_check.py`: on 34,763 identical-context words they tag Warsh exactly as Hafs.

| Rule family | Rules (count) | Warsh values | Tagged | Judged |
|---|---|---|---|---|
| Noon sakin & tanween | izhar_halqi 1764, idgham_bighunnah 3929, idgham_bila_ghunnah 1039, iqlab 564, ikhfa 5323 | as Hafs | yes (idgham convention مَنْ يَّقُولُ verified; iqlab tanween via R4c) | drill_only |
| Meem sakin | ikhfa_shafawi 496, idgham_shafawi 832, izhar_shafawi 5224 | as Hafs | yes | drill_only |
| Ghunna | noon_moshaddadah 3787, meem_moshaddadah 1113 | as Hafs | yes | drill_only |
| Qalqala | qalqala_sughra 3301, qalqala_kubra 415, qalqala_akbar 2 | as Hafs | yes | drill_only |
| Shared mudud | tabii 37968, aared 4520 (2/4/6), iwad 907, lazim 165, silah sughra 1812 | as Hafs | yes | drill_only |
| Idgham kinds | mutamathilain 136, mutajanisain 56, mutaqaribain 33, lam_shamsiya 5133 | as Hafs | yes | drill_only |
| Heavy letters, lam of the Name | tafkheem 18784, tarqeeq 543 (ra excluded: Warsh's own rule) | as Hafs | yes | drill_only |
| Wasl, waqf | hamzat_wasl 13590, iltiqaa_sakinain 2712, waqf_change 4072, lam_qamariya 4094 | as Hafs | yes | drill_only |
| Hafs-only, dropped for Warsh | sakt (Hafs's four saktat), tasheel / imalah / ibdal (Hafs patterns) | — | replaced | — |

## Warsh-specific rules

| Rule | Slot rule (count) | Allowed (default) | Tagged from | Judged |
|---|---|---|---|---|
| Naql | warsh.naql 3482 | naql; tahqiq at ibtida / after a stop | dabt R10a-d, R10s meta | drill_only |
| Madd badal | madd_badal 1750 (core rule) | 2/4/6, one per sitting (1631); qasr exceptions 2 (119): إسرائيل، يؤاخذ، sakin sahih before the hamza; khulf sites آلآن، عاداً الأولى kept at 2/4/6 (verify) | core + badal after naql (incl. ٱلُّاولى، اٰتَيْنَا) | drill_only |
| Muttasil / munfasil | madd_muttasil 2260, madd_monfasel 2530 (core) | 6 | core, WARSH_AZRAQ profile | drill_only |
| Silat mim al-jam' | warsh.silat_mim_jam 877 | 6 | ۥٓ after mim before hamzat al-qat' (replaces core's munfasil) | drill_only |
| Leen mahmuz | warsh.leen_mahmuz 227 | 4/6; qasr words مَوْئِلًا، الْمَوْءُودَة (verify) | و / ي sakin after fatha before a hamza in the word | drill_only |
| Lam taghliz | warsh.lam_taghliz 277 | taghliz; both with an alif between, at a stop on the lam, or with taqlil | lam with fatha after ص ط ظ with fatha / sukun | drill_only |
| Ra (Azraq) | warsh.ra 12402 | tarqiq after a fixed kasra / ya sakin; tafkhim with isti'la after, repeated ra, foreign names; khulf words both (verify) | Azraq rules (replaces Hafs ra) | drill_only |
| Taqlil / imala | warsh.taqlil 1956 | dhawat al-ra, alif before ra with kasra, ru'us al-ay: taqlil; dhawat al-ya: fath/taqlil; طه: imala | dabt R7 meta + unmarked alif maqsura | drill_only |
| Single-hamza ibdal | warsh.ibdal 962 | ibdal | derived site table (alignment with Tanzil Hafs) | drill_only |
| Two hamzas | warsh.hamzatain 77 | tashil / ibdal (no isqat for Warsh) | in-word ءَآ / أَئِ; across words dabt R11 | drill_only |
| Warsh idgham | warsh.idgham_farshi 20 | idgham | bare letter + doubled first letter of the next word not covered by core (فَقَد ضَّلَّ) | drill_only |
| Ya'at al-idafa, zawa'id, farsh | — | — | carried by the Warsh reference text itself (e.g. نِعْمَتِيَ، النبيء): what the reader must say is the Warsh text | not a separate slot |

## Open for the reviewer

Everything marked (verify) in `rules_registry.py`; the dabt rules and the site table (DABT.md); the drill ayat. Until
then `dabt.SIGNED` stays False and nothing about Warsh can become `calibrated`.
