"""Shu'bah's own reading rules and its profile.

The profile copies Hafs (Shatibiyyah) for every shared rule: both narrators read 'Asim's usul with tawassut of the
muttasil and munfasil (allowed 4-5, chosen 4), the same leen, aared, lazim and badal. The differences are carried by
the text (farsh.py) and by three namespaced reading rules, which are never core `Rule`s:

  shuba.farsh   a word whose harakat differ from Hafs (identity: shuba vs hafs)
  shuba.idraj   reading on where Hafs makes a sakt (identity: idraj vs sakt)
  shuba.imala   imala of a letter name in the muqatta'at (identity: imala vs fath) (verify)
"""
from __future__ import annotations

from tajweed_eval.rules import HAFS_SHATIBIYYA, Measure, Profile
from tajweed_eval.rules.reading_rules import ReadingRule, register_reading_rule

RIWAYAH = "shuba"
PROFILE_NAME = "shuba_shatibiyya"

FARSH = ReadingRule("shuba.farsh", RIWAYAH, Measure.IDENTITY, "فرش الحروف (رواية شعبة)",
                    alternatives=("shuba", "hafs"), category="farsh", phoneme_identity=True)
IDRAJ = ReadingRule("shuba.idraj", RIWAYAH, Measure.IDENTITY, "ترك السكت (الإدراج)",
                    alternatives=("idraj", "sakt"), category="sakt", phoneme_identity=True)
IMALA = ReadingRule("shuba.imala", RIWAYAH, Measure.IDENTITY, "إمالة الحروف المقطّعة",
                    alternatives=("imala", "fath"), category="imala", phoneme_identity=True)
RULES = (FARSH, IDRAJ, IMALA)

SHUBA_SHATIBIYYA = Profile(
    name=PROFILE_NAME, riwayah=RIWAYAH,
    allowed={**HAFS_SHATIBIYYA.allowed,
             FARSH: frozenset({"shuba"}), IDRAJ: frozenset({"idraj"}), IMALA: frozenset({"imala"})},
    expected={**HAFS_SHATIBIYYA.expected, FARSH: "shuba", IDRAJ: "idraj", IMALA: "imala"},
    constraints=HAFS_SHATIBIYYA.constraints,
)


def register_all() -> None:
    for r in RULES:
        register_reading_rule(r)


__all__ = ["FARSH", "IDRAJ", "IMALA", "PROFILE_NAME", "RIWAYAH", "RULES", "SHUBA_SHATIBIYYA", "register_all"]
