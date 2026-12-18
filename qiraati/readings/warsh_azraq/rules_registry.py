"""Warsh 'an Nafi' (al-Azraq, Shatibiyya) rules: the Warsh-only ReadingRules, their allowed / expected values, the
exception word lists, and the judging status of every rule.

Everything here is a design default for the reviewer to sign off ("(verify)" marks the less settled ones). Nothing is
calibrated for Warsh: there is no Warsh judge and no Warsh phonetic layer, so every Warsh slot is
`uncalibrated_drill_only` (qiraati.schema: no colour, no grade, never red). Tagging is deterministic and golden-tested;
judging waits for a phonetic layer (2c) and labelled data (2h).

Core rules keep their core identity on Warsh text (madd lengths come from tajweed_eval.rules.WARSH_AZRAQ: monfasel,
muttasil and silah kubra 6, badal 2/4/6 one choice per sitting). The rules below are Warsh-only, or Warsh's own
version of a rule whose Hafs logic does not apply (ra, lam, hamza), so their pools never mix with Hafs pools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from tajweed_eval.rules.reading_rules import ReadingRule, register_reading_rule
from tajweed_eval.rules.types import Measure

M = Measure


def _r(name, measure, name_ar, alternatives=()):
    return ReadingRule(f"warsh.{name}", "warsh", measure, name_ar, alternatives=alternatives)


NAQL = _r("naql", M.IDENTITY, "النقل", ("naql", "tahqiq"))
TAQLIL = _r("taqlil", M.IDENTITY, "التقليل والإمالة", ("fath", "taqlil", "imala"))
LAM_TAGHLIZ = _r("lam_taghliz", M.SIFA, "تغليظ اللام", ("taghliz", "tarqiq"))
RA = _r("ra", M.SIFA, "ترقيق الراء وتفخيمها", ("tarqiq", "tafkhim"))
SILAT_MIM_JAM = _r("silat_mim_jam", M.DURATION, "صلة ميم الجمع")
LEEN_MAHMUZ = _r("leen_mahmuz", M.DURATION, "مد اللين المهموز")
IBDAL = _r("ibdal", M.IDENTITY, "إبدال الهمز", ("ibdal", "tahqiq"))
HAMZATAIN = _r("hamzatain", M.IDENTITY, "الهمزتان", ("tashil", "ibdal", "isqat", "tahqiq"))
IDGHAM_FARSHI = _r("idgham_farshi", M.IDENTITY, "إدغام ورش", ("idgham", "izhar"))

READING_RULES = (NAQL, TAQLIL, LAM_TAGHLIZ, RA, SILAT_MIM_JAM, LEEN_MAHMUZ, IBDAL, HAMZATAIN, IDGHAM_FARSHI)


@dataclass(frozen=True)
class Spec:
    allowed: frozenset
    expected: object
    note: str = ""


# default allowed / expected per rule; the tagger narrows or widens them per site (classes and exceptions below)
DEFAULTS = {
    NAQL: Spec(frozenset({"naql"}), "naql", "hamza dropped, its vowel on the preceding sakin; restored at ibtida"),
    TAQLIL: Spec(frozenset({"fath", "taqlil"}), "taqlil", "dhawat al-ya: both (khulf) (verify)"),
    LAM_TAGHLIZ: Spec(frozenset({"taghliz"}), "taghliz", "lam with fatha after ص ط ظ with fatha or sukun"),
    RA: Spec(frozenset({"tarqiq"}), "tarqiq", "Azraq: ra with fatha / damma after a fixed kasra or ya sakina"),
    SILAT_MIM_JAM: Spec(frozenset({6}), 6, "mim al-jam' joined with a waw before hamzat al-qat': 6 like munfasil"),
    LEEN_MAHMUZ: Spec(frozenset({4, 6}), 4, "waw / ya sakin after fatha before a hamza in the word (shay', saw')"),
    IBDAL: Spec(frozenset({"ibdal"}), "ibdal", "single hamza changed into a madd letter (sites table)"),
    HAMZATAIN: Spec(frozenset({"tashil", "ibdal"}), "tashil", "second hamza eased or changed; no isqat for Warsh"),
    IDGHAM_FARSHI: Spec(frozenset({"idgham"}), "idgham", "Warsh's own idgham (qad, ta' al-ta'nith ...), from the text"),
}

# ---------------------------------------------------------------------------------------------------- exceptions
def skeleton(word: str) -> str:
    """Letters only, hamza carriers and alif forms folded (for word lists)."""
    t = re.sub(r"[ً-ٰٟۖ-ۭـ]", "", word)
    return t.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ء": ""}))


# madd badal read with qasr only (2) (verify)
BADAL_QASR_WORDS = ("اسرايل", "يواخذ", "تواخذ", "يواخذكم", "تواخذنا")
# آلآن (Yunus 51, 91) and عادا الأولى (al-Najm): khulf, kept at the full badal range for the reviewer (verify).
# Keyed by (sura, aya, word skeleton): only that word, not every badal of the ayah (10:51 also has ءَامَنتُم).
BADAL_KHULF_SITES = {(10, 51, "الن"), (10, 91, "الن"), (53, 49, "الاولي")}
# leen mahmuz read with qasr (verify)
LEEN_QASR_WORDS = ("مويلا", "الموودة")
# ra read heavy whatever precedes it: foreign names (verify)
RA_HEAVY_WORDS = ("ابرهيم", "اسرايل", "عمرن", "ابرهم")
# ra with both readings (khulf) (verify)
RA_BOTH_WORDS = ("ذكرا", "سترا", "امرا", "وزرا", "حجرا", "صهرا", "اصرا")
# words whose alif maqsura is never inclined (particles), also with a conjunction prefix (وَعَلَىٰ، فَإِلَىٰ)
NO_TAQLIL_WORDS = ("علي", "الي", "حتي", "لدي")


def is_no_taqlil_particle(sk: str) -> bool:
    """The particle itself, or the particle after و / ف (skeletons as from `skeleton`)."""
    return sk in NO_TAQLIL_WORDS or (len(sk) > 1 and sk[0] in "وف" and sk[1:] in NO_TAQLIL_WORDS)
# suras whose verse-endings take taqlil (ru'us al-ay) (verify: endings in ها)
RUUS_AL_AY_SURAS = frozenset({20, 53, 70, 75, 79, 80, 87, 91, 92, 93, 96})
ISTILA = set("خصضغطقظ")
TAGHLIZ_BEFORE = set("صطظ")


def register_all() -> tuple[ReadingRule, ...]:
    """Register the Warsh reading rules with the core table (idempotent)."""
    for r in READING_RULES:
        register_reading_rule(r)
    return READING_RULES


STATUS = {  # rule id -> (how it is tagged, how it is judged)
    **{r.value: ("tagged from the mapped Warsh text", "unjudged: drill_only") for r in READING_RULES},
}

__all__ = ["BADAL_KHULF_SITES", "BADAL_QASR_WORDS", "DEFAULTS", "HAMZATAIN", "IBDAL", "IDGHAM_FARSHI",
           "LAM_TAGHLIZ", "LEEN_MAHMUZ", "LEEN_QASR_WORDS", "NAQL", "NO_TAQLIL_WORDS", "RA", "RA_BOTH_WORDS",
           "RA_HEAVY_WORDS", "READING_RULES", "RUUS_AL_AY_SURAS", "SILAT_MIM_JAM", "Spec", "TAQLIL", "register_all",
           "skeleton"]
