"""Rule identities and the slot / boundary / group objects every later layer consumes."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:                                  # annotation only: reading_rules imports this module
    from .reading_rules import ReadingRule


class Measure(str, Enum):
    DURATION = "duration"     # length in harakat
    IDENTITY = "identity"     # which sound was produced (ikhfa vs izhar, idgham vs izhar, ...)
    SIFA = "sifa"             # a quality: ghunna present and complete, qalqala release
    NONE = "none"             # not audible (ishmam): never judged


class Rule(str, Enum):
    # madd
    MADD_TABII = "madd_tabii"
    MADD_BADAL = "madd_badal"
    MADD_IWAD = "madd_iwad"
    MADD_SILAH_SUGHRA = "madd_silah_sughra"
    MADD_SILAH_KUBRA = "madd_silah_kubra"
    MADD_MONFASEL = "madd_monfasel"
    MADD_MUTTASIL = "madd_muttasil"
    MADD_AARED = "madd_aared"
    MADD_LEEN = "madd_leen"
    MADD_LAZIM_KALIMI_MUTHAQQAL = "madd_lazim_kalimi_muthaqqal"
    MADD_LAZIM_KALIMI_MUKHAFFAF = "madd_lazim_kalimi_mukhaffaf"
    MADD_LAZIM_HARFI_MUTHAQQAL = "madd_lazim_harfi_muthaqqal"
    MADD_LAZIM_HARFI_MUKHAFFAF = "madd_lazim_harfi_mukhaffaf"
    MADD_HARFI_TABII = "madd_harfi_tabii"          # the letters of حي طهر in the muqatta'at
    MADD_LEEN_HARFI = "madd_leen_harfi"            # the ع of كهيعص and عسق
    # ghunna
    NOON_MOSHADDADAH = "noon_moshaddadah"
    MEEM_MOSHADDADAH = "meem_moshaddadah"
    IKHFA = "ikhfa"
    IDGHAM_GHUNNA = "idgham_bighunnah"
    IQLAB = "iqlab"
    IKHFA_SHAFAWI = "ikhfa_shafawi"
    IDGHAM_SHAFAWI = "idgham_shafawi"
    # qalqala, gemination
    QALQALA_SUGHRA = "qalqala_sughra"
    QALQALA_KUBRA = "qalqala_kubra"
    TASHDEED = "tashdeed"
    # ---- v1.0 extended rules (M1): tagged by rules/extended.py, kept out of the core overlap groups
    IZHAR_HALQI = "izhar_halqi"                    # noon sakin / tanween before a throat letter
    IZHAR_SHAFAWI = "izhar_shafawi"                # meem sakin before anything but م / ب
    IDGHAM_BILA_GHUNNAH = "idgham_bila_ghunnah"    # noon sakin / tanween into ل / ر
    IDGHAM_MUTAMATHILAIN = "idgham_mutamathilain"  # same letter: sakin into voweled (اضرب بعصاك)
    IDGHAM_MUTAJANISAIN = "idgham_mutajanisain"    # same makhraj (قد تبين، إذ ظلموا، يلهث ذلك)
    IDGHAM_MUTAQARIBAIN = "idgham_mutaqaribain"    # close makhraj (قل رب، ألم نخلقكم)
    LAM_SHAMSIYA = "lam_shamsiya"                  # the article's lam assimilated into a sun letter
    LAM_QAMARIYA = "lam_qamariya"                  # the article's lam pronounced before a moon letter
    HAMZAT_WASL = "hamzat_wasl"                    # dropped in wasl, voweled when starting on it
    ILTIQAA_SAKINAIN = "iltiqaa_sakinain"          # two sakins meet: tahreek (kasra) or dropping the first
    WAQF_CHANGE = "waqf_change"                    # stop forms: ة -> ه, ending sakin, alif of أنا at a stop
    SAKT = "sakt"                                  # Hafs' four saktat (18:1, 36:52, 75:27, 83:14)
    TASHEEL = "tasheel"                            # ءَا۬عْجَمِىٌّ (41:44)
    IMALAH = "imalah"                              # مَجْر۪ىٰهَا (11:41)
    IBDAL = "ibdal"                                # ءَآلذَّكَرَيْنِ / ءَآلْـَٔـٰنَ / ءَآللَّهُ: ibdal (madd 6) or tasheel
    TAFKHEEM = "tafkheem"                          # heavy: ra (fath/damm), lam of the Name after fath/damm, isti'la letters
    TARQEEQ = "tarqeeq"                            # light: ra (kasr), lam of the Name after kasr
    QALQALA_AKBAR = "qalqala_akbar"                # doubled qalqala letter at a stop (ٱلْحَقُّ، وَتَبَّ)
    ISHMAM = "ishmam"                              # تَأْمَ۫نَّا (12:11): lip rounding only, not audible


MADD_RULES = {r for r in Rule if r.value.startswith("madd_")}
GHUNNA_RULES = {Rule.NOON_MOSHADDADAH, Rule.MEEM_MOSHADDADAH, Rule.IKHFA, Rule.IDGHAM_GHUNNA, Rule.IQLAB,
                Rule.IKHFA_SHAFAWI, Rule.IDGHAM_SHAFAWI}
QALQALA_RULES = {Rule.QALQALA_SUGHRA, Rule.QALQALA_KUBRA}   # (akbar is extended: scored by M3 features)

MEASURE: dict[Rule, Measure] = {
    **{r: Measure.DURATION for r in MADD_RULES}, Rule.TASHDEED: Measure.DURATION,
    Rule.NOON_MOSHADDADAH: Measure.SIFA, Rule.MEEM_MOSHADDADAH: Measure.SIFA,
    Rule.IKHFA: Measure.IDENTITY, Rule.IDGHAM_GHUNNA: Measure.IDENTITY, Rule.IQLAB: Measure.IDENTITY,
    Rule.IKHFA_SHAFAWI: Measure.IDENTITY, Rule.IDGHAM_SHAFAWI: Measure.IDENTITY,
    Rule.QALQALA_SUGHRA: Measure.SIFA, Rule.QALQALA_KUBRA: Measure.SIFA,
}
EXTENDED_RULES = frozenset({
    Rule.IZHAR_HALQI, Rule.IZHAR_SHAFAWI, Rule.IDGHAM_BILA_GHUNNAH, Rule.IDGHAM_MUTAMATHILAIN,
    Rule.IDGHAM_MUTAJANISAIN, Rule.IDGHAM_MUTAQARIBAIN, Rule.LAM_SHAMSIYA, Rule.LAM_QAMARIYA, Rule.HAMZAT_WASL,
    Rule.ILTIQAA_SAKINAIN, Rule.WAQF_CHANGE, Rule.SAKT, Rule.TASHEEL, Rule.IMALAH, Rule.IBDAL, Rule.TAFKHEEM,
    Rule.TARQEEQ, Rule.QALQALA_AKBAR, Rule.ISHMAM})
CORE_RULES = frozenset(Rule) - EXTENDED_RULES
MEASURE.update({r: Measure.IDENTITY for r in EXTENDED_RULES})
MEASURE.update({Rule.TAFKHEEM: Measure.SIFA, Rule.TARQEEQ: Measure.SIFA, Rule.QALQALA_AKBAR: Measure.SIFA,
                Rule.ISHMAM: Measure.NONE})


@dataclass(frozen=True)
class Slot:
    """One place where a rule applies. `units` is the [start, end) range of Uthmani units it covers;
    `allowed` lists every valid value for this riwayah and profile, `expected` the reader's chosen one."""
    id: str
    rule: Rule | ReadingRule                       # ReadingRule: a non-Hafs reading's own rule (rules.reading_rules)
    measure: Measure
    sura: int
    aya: int
    word: int
    units: tuple[int, int]
    allowed: frozenset
    expected: object
    at_pause: bool = False
    note: str = ""


@dataclass(frozen=True)
class Boundary:
    """A sound boundary estimated once and shared by every slot that touches it."""
    id: str
    unit: int                  # the boundary sits just before this unit
    kind: str                  # "plosive_closure" | "sonorant" | "vowel_onset" | "frication_onset"
    left: str                  # slot id on the left
    right: str                 # slot id on the right


@dataclass(frozen=True)
class SlotGroup:
    id: str
    slots: tuple[Slot, ...]
    boundaries: tuple[Boundary, ...] = field(default=())

    @property
    def overlapping(self) -> bool: return len(self.slots) > 1
    @property
    def rules(self) -> tuple[Rule, ...]: return tuple(s.rule for s in self.slots)


@dataclass(frozen=True)
class Hypothesis:
    """One alternative a later layer scores: a length in harakat, or a named realisation."""
    slot_id: str
    label: str
    value: object
    valid: bool
