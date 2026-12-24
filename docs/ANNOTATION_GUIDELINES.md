# Annotation guidelines: Warsh 'an Nafi' (al-Azraq) and Shu'bah 'an 'Asim

These labels are the only evidence that can ever move a Warsh or Shu'bah rule out of practice hints. Bad labels
calibrate a judge that tells learners they are wrong when they are right, so this document is strict on purpose.

## Who labels, and how

- **Annotators** are qualified teachers of the reading being labelled. Record their pseudonymous code in
  `annotator`, never their name.
- **Blind labelling.** Annotators hear the learner's audio and see the ayah text plus the slot sheet, and nothing
  else. Above all, they never see the app's output.
  - Generate the slot sheet from the text alone: `qiraati data slots --reading warsh --ayah 23:1 --csv sheet.csv`.
  - A label made after seeing any system output gets `blind=false`. It is kept for analysis but never calibrates.
- **Double labelling.** Two annotators label at least 20% of recordings, chosen per reader, not per clip. Their
  agreement is the ceiling the judge is compared against.
- **`unsure` is a valid answer.** Use it whenever you cannot hear the point clearly (noise, overlap, the reader
  stopped). Unsure rows never calibrate. A forced guess is worse than `unsure`.
- **One row per (recording, slot) you can judge.** Leave out slots the reader did not reach. Do not invent slots: if
  the reader paused mid-ayah and the sheet has no slot for what you heard, write it in the recording's `notes`.

## Columns of `labels.csv`

| Column | Meaning |
|---|---|
| `recording_id` | the recording, as in the intake manifest (`source_type=learner`, `label_status=labelled`) |
| `slot_id` | copied from the slot sheet, e.g. `warsh:23:1:w0:u1:warsh.naql`, `shuba:48:10:w20:u82:shuba.farsh` |
| `rule` | the last part of the slot id |
| `label` | `correct` / `error` / `unsure`, judged against **the reading being taught** and, for Warsh badal, the reader's declared `wajh_badal` |
| `error_type` | on `error` rows: `hafs_interference` (the reader used Hafs's form where this reading differs), `length` (a madd too short or too long), `omission`, `substitution` (a different letter or vowel), `other` |
| `heard` | what you heard, in the rule's own terms (below) |
| `annotator`, `blind` | as above |

The validator (`qiraati data validate --manifest m.csv --labels l.csv`) refuses:
- a slot id that does not belong to its recording's ayah and rule;
- labels on reference or synthetic audio;
- unknown label or error-type values.

## Warsh (al-Azraq)

| Group (coverage report) | Slot rule | `correct` means | Typical `error` (`error_type`) | `heard` |
|---|---|---|---|---|
| badal | `madd_badal` | the length the reader declared for the sitting (`wajh_badal` 2 / 4 / 6), applied consistently | 2 counts when 4 or 6 was declared (`hafs_interference`); mixed lengths in one sitting (`length`) | harakat, e.g. `4` |
| muttasil / munfasil | `madd_muttasil`, `madd_monfasel` | tul: 6 counts | 4–5 counts, as in Hafs (`hafs_interference`); under 4 (`length`) | harakat |
| silat mim al-jam' | `warsh.silat_mim_jam` | the mim of the plural joined with a long waw before a hamza qat' | mim with sukun (`hafs_interference`) | `silah` / `sukun` |
| leen mahmuz | `warsh.leen_mahmuz` | leen before a hamza in the same word held 4 or 6 (شَيْء) | 2 counts, or no leen (`hafs_interference` / `length`) | harakat |
| naql | `warsh.naql` | the hamza's vowel moved onto the preceding sakin, hamza dropped (قَدَ اَفْلَحَ) | the hamza pronounced with a sukun before it (`hafs_interference`) | `naql` / `tahqiq` |
| ibdal | `warsh.ibdal` | hamza sakinah read as its madd letter (يُومِنُونَ) | the hamza pronounced (`hafs_interference`) | `ibdal` / `hamza` |
| tashil (two hamzas) | `warsh.hamzatain` | the second hamza eased between hamza and alif | both hamzas fully pronounced (`hafs_interference`) | `tashil` / `tahqiq` / `ibdal` |
| taqlil / imalah | `warsh.taqlil` | what the slot sheet's `allowed` column lists. Ru'us al-ay in the listed suras: taqlil (bayna bayna) only. Other dhawat al-ya: fath **or** taqlil (khulf), both correct; record which one in `heard` | plain fath where only taqlil is allowed (`hafs_interference`); full imalah (`substitution`) | `taqlil` / `fath` / `imala` |
| ra | `warsh.ra` | the ra light (tarqiq) or heavy as the slot expects | the Hafs-style heavy ra after a kasra or ya sakinah (`hafs_interference`) | `tarqiq` / `tafkhim` |
| lam taghliz | `warsh.lam_taghliz` | the lam heavy after ص ط ظ with fatha (ٱلصَّلَوٰة) | a light lam (`hafs_interference`) | `taghliz` / `tarqiq` |
| idgham farshi | `warsh.idgham_farshi` | the word-specific idgham listed in `DABT.md` | the letters read apart (`hafs_interference`) | `idgham` / `izhar` |

Tashil, taqlil, ra and lam taghliz are labelled now, but none of them calibrates in v1:
- **Tier C (taqlil, ra, lam taghliz):** spectral evidence that is deferred.
- **Two-hamza tashil:** excluded from v1 (`calibration_plan.DEFERRED_IN_V1`).

Collect them anyway: they are the next tier's evidence.

**Clean versus interference.** For every group, aim for both clean readings (`correct`) and the Hafs-interference
error, read naturally or elicited.
- If a teacher reads a requested mistake, the recording is `source=elicited` in the Warsh collection manifest.
- Natural readings are worth more than elicited ones. The coverage report counts `hafs_interference` separately.

## Shu'bah

| Group | Slot rule | `correct` | Typical `error` | `heard` |
|---|---|---|---|---|
| farsh | `shuba.farsh` | Shu'bah's word form (عَلَيْهِ ٱللَّهَ 48:10, أَنسَىٰنِيهِ 18:63, فِيهِ 25:69, يُؤَدِّهْ 3:75, مُجْرَىٰهَا 11:41, ءَأَعْجَمِىٌّ 41:44) | Hafs's form (`hafs_interference`) | the form heard, e.g. `عَلَيْهُ` |
| idraj | `shuba.idraj` | read on without the Hafs sakt (36:52, 75:27, 83:14; 18:1 only when joined to 18:2) | a sakt (`hafs_interference`) | `idraj` / `sakt` |
| imala | `shuba.imala` | imalah of the opening letter (ر in الر / المر, ها يا in كهيعص, طا ها, يا in يس, حا in حم) | fath (`hafs_interference`) | `imala` / `fath` |
| muttasil / munfasil | `madd_muttasil`, `madd_monfasel` | 4–5 counts (same profile as Hafs, awaiting review) | under 4 or over 5 (`length`) | harakat |

All other rules (ghunnah, qalqalah, noon and meem sakinah, ...) are shared with Hafs. Label them exactly as for Hafs.

## What is never a label

- **Reference recitations** (EveryAyah, the Apache-2.0 Quranic-Recitation-Data, QUD): they are expert audio for
  alignment and replay, and `qiraati data verify-refs` checks that they read the claimed reading.
- **Synthetic or edited audio** (`source_type=synthetic`): plumbing only.
- **Anything a model produced.** Pseudo-labels from the app, or from any other model, are not labels.
