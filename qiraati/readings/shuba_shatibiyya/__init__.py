"""Shu'bah 'an 'Asim by way of ash-Shatibiyyah: the third assessable reading.

Chosen because it integrates with the least new machinery and the least new risk: it shares 'Asim's usul, the
mushaf rasm and the Kufan ayah count with Hafs, so the Tanzil text, quran_transcript's phonetizer (under a Shu'bah
moshaf) and the frozen acoustic model all apply unchanged. What differs is a finite farsh list and Hafs's saktat.

  farsh.py       the variation points: farsh words, idraj (no sakt), muqatta'at imala; each checked against Hafs
  rules.py       shuba.farsh / shuba.idraj / shuba.imala reading rules and the SHUBA_SHATIBIYYA profile
  text.py        build_shuba_reference(sura, aya, ...)
  phonetizer.py  ShubaPhonetizer (quran_transcript + idraj + imala) and the Hafs alternative per variation point
  tagger.py      shared taggers minus Hafs's saktat, plus one slot per variation point; hypotheses: Shu'bah vs Hafs
  SHUBA_RULES.md coverage and what awaits a reviewer

Registered as uncalibrated_drill_only: measured and hinted, never graded, never red (qiraati.schema)."""
from .rules import PROFILE_NAME, SHUBA_SHATIBIYYA  # noqa: F401
