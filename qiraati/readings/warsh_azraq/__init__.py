"""Warsh 'an Nafi' by way of al-Azraq.

  text.py            verified KFGQPC Warsh text; build_warsh_reference (verbatim, inspection only) and
                     build_warsh_drill_reference (EXPLICIT WARSH DRILL MODE: dabt-mapped, tagged by the Warsh tagger)
  dabt.py            KFGQPC Maghribi dabt -> the core's Tanzil conventions (DABT.md); not signed
  sites/             derived site table (naql_badal, ibdal) from alignment with Tanzil Hafs; reviewer-pending
  rules_registry.py  Warsh-only ReadingRules, allowed values, exception lists, judging status
  tagger.py          registered for riwayah "warsh" when the drill mode is first used; refuses unmapped text
  phonetizer.py      WarshPhonetizer: expected phoneme sequences for alignment (naql, ibdal, silat mim, Warsh
                     lengths); taqlil / lam / ra / tashil deferred; opt-in: build_warsh_drill_reference(phonetize=True)
  calibration_plan.py, CALIBRATION.md   rule tiers A/B/C, dataset schema, speaker-independent folds (no thresholds)
  drills/            drill ayat, reviewer-pending
  WARSH_RULES.md     coverage: what is tagged, and that nothing is judged (every Warsh slot is drill-only)

Hafs is never touched: the tagger is registered for riwayah "warsh" only, and only by the drill mode."""
