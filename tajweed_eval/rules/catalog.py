"""The 44 Hafs (Shatibiyya) rules of v1.0: Arabic name, measure, family, guarantee tier, the hypotheses scored for
it, and the quran-transcript 0.7.2 rule types that cover it. One table that tagging, judging, the API and the
Arabic feedback all read from.

Guarantee tiers (M4):
  calibrated      a rule with its own conformal pools on labelled data: may emit red (needs_correction) and green;
  provisional     tagged and scored, but not calibrated on labelled errors: green (correct) or practice_hint only,
                  never red;
  not_assessable  not audible (ishmam): reported, never judged.
The tier in this table is the ceiling; a rule is reported `calibrated` only when the loaded judge actually holds
pools for it (api.guarantee_tier)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .types import CORE_RULES, MEASURE, Measure, Rule

CALIBRATED, PROVISIONAL, NOT_ASSESSABLE = "calibrated", "provisional", "not_assessable"
TIERS = (CALIBRATED, PROVISIONAL, NOT_ASSESSABLE)


@dataclass(frozen=True)
class RuleInfo:
    rule: Rule
    name_ar: str
    family: str
    upstream: tuple = ()                 # quran_transcript TajweedRuleType names that tag it
    alternatives: tuple = ()             # identity / sifa hypotheses: canonical first
    phoneme_identity: bool = False       # an error changes which phonemes are said (M2 hypotheses)
    tier_ceiling: str = PROVISIONAL

    @property
    def measure(self) -> Measure: return MEASURE[self.rule]


R = Rule
_M = ("NORMAL_MADD",)
CATALOG: dict[Rule, RuleInfo] = {i.rule: i for i in (
    # ---- madd (15)
    RuleInfo(R.MADD_TABII, "المدّ الطبيعي", "madd", _M, tier_ceiling=CALIBRATED),
    RuleInfo(R.MADD_BADAL, "مدّ البدل", "madd", _M),
    RuleInfo(R.MADD_IWAD, "مدّ العِوَض", "madd", ("ELEWAD_MADD", "NORMAL_MADD")),
    RuleInfo(R.MADD_SILAH_SUGHRA, "مدّ الصلة الصغرى", "madd", _M),
    RuleInfo(R.MADD_SILAH_KUBRA, "مدّ الصلة الكبرى", "madd", ("MONFASEL_MADD",)),
    RuleInfo(R.MADD_MONFASEL, "المدّ المنفصل", "madd", ("MONFASEL_MADD",), tier_ceiling=CALIBRATED),
    RuleInfo(R.MADD_MUTTASIL, "المدّ المتّصل", "madd", ("MOTTASEL_MADD",)),
    RuleInfo(R.MADD_AARED, "المدّ العارض للسكون", "madd", ("AARED_MADD",), tier_ceiling=CALIBRATED),
    RuleInfo(R.MADD_LEEN, "مدّ اللين", "madd", ("LEEN_MADD",)),
    RuleInfo(R.MADD_LAZIM_KALIMI_MUTHAQQAL, "المدّ اللازم الكلمي المثقّل", "madd", ("LAZIM_MADD",)),
    RuleInfo(R.MADD_LAZIM_KALIMI_MUKHAFFAF, "المدّ اللازم الكلمي المخفّف", "madd", ("LAZIM_MADD",)),
    RuleInfo(R.MADD_LAZIM_HARFI_MUTHAQQAL, "المدّ اللازم الحرفي المثقّل", "madd", ("LAZIM_MADD",)),
    RuleInfo(R.MADD_LAZIM_HARFI_MUKHAFFAF, "المدّ اللازم الحرفي المخفّف", "madd", ("LAZIM_MADD",)),
    RuleInfo(R.MADD_HARFI_TABII, "المدّ الحرفي الطبيعي", "madd", _M),
    RuleInfo(R.MADD_LEEN_HARFI, "مدّ اللين الحرفي (عين)", "madd", ("LAZIM_MADD", "LEEN_MADD")),
    # ---- ghunna (7)
    RuleInfo(R.NOON_MOSHADDADAH, "النون المشدّدة", "ghunna_sifa", ("MOSHADAD_NOON",),
             ("ghunna_complete", "ghunna_partial", "no_ghunna"), tier_ceiling=CALIBRATED),
    RuleInfo(R.MEEM_MOSHADDADAH, "الميم المشدّدة", "ghunna_sifa", ("MOSHADAD_MEEM", "IDGHAM_MEEM"),
             ("ghunna_complete", "ghunna_partial", "no_ghunna")),
    RuleInfo(R.IKHFA, "الإخفاء الحقيقي", "ghunna_identity", ("IKHFAA_NOON",), ("ikhfa", "izhar"), True, CALIBRATED),
    RuleInfo(R.IDGHAM_GHUNNA, "الإدغام بغنّة", "ghunna_identity", ("IDGHAM_GONNAH_NOON",),
             ("idgham", "izhar", "no_ghunna"), True),
    RuleInfo(R.IQLAB, "الإقلاب", "ghunna_identity", ("IQLAB_NOON",), ("iqlab", "izhar"), True),
    RuleInfo(R.IKHFA_SHAFAWI, "الإخفاء الشفوي", "ghunna_identity", ("IKHFAA_MEEM",), ("ikhfa", "izhar"), True),
    RuleInfo(R.IDGHAM_SHAFAWI, "الإدغام الشفوي", "ghunna_identity", ("IDGHAM_MEEM",), ("idgham", "izhar", "no_ghunna"), True),
    # ---- qalqala, tashdeed (3)
    RuleInfo(R.QALQALA_SUGHRA, "القلقلة الصغرى", "qalqala", ("QALQALAH",), ("qalqala", "none", "full_vowel")),
    RuleInfo(R.QALQALA_KUBRA, "القلقلة الكبرى", "qalqala", ("QALQALAH",), ("qalqala", "none", "full_vowel"),
             tier_ceiling=CALIBRATED),
    RuleInfo(R.TASHDEED, "التشديد", "tashdeed", ("TASHDEED",), ("doubled", "single")),
    # ---- v1.0 extended identity rules (15)
    RuleInfo(R.IZHAR_HALQI, "الإظهار الحلقي", "identity", ("IZHAR_NOON",), ("izhar", "ikhfa"), True),
    RuleInfo(R.IZHAR_SHAFAWI, "الإظهار الشفوي", "identity", ("IZHAR_MEEM",), ("izhar", "ikhfa"), True),
    RuleInfo(R.IDGHAM_BILA_GHUNNAH, "الإدغام بلا غنّة", "identity", ("IDGHAM_KAMEL",), ("idgham", "izhar", "ghunna"), True),
    RuleInfo(R.IDGHAM_MUTAMATHILAIN, "إدغام المتماثلين", "identity", ("IDGHAM_KAMEL",), ("idgham", "izhar"), True),
    RuleInfo(R.IDGHAM_MUTAJANISAIN, "إدغام المتجانسين", "identity", ("IDGHAM_KAMEL",), ("idgham", "izhar"), True),
    RuleInfo(R.IDGHAM_MUTAQARIBAIN, "إدغام المتقاربين", "identity", ("IDGHAM_KAMEL",), ("idgham", "izhar"), True),
    RuleInfo(R.LAM_SHAMSIYA, "اللام الشمسية", "identity", ("IDGHAM_KAMEL",), ("idgham", "izhar"), True),
    RuleInfo(R.LAM_QAMARIYA, "اللام القمرية", "identity", ("IZHAR",), ("izhar", "idgham"), True),
    RuleInfo(R.HAMZAT_WASL, "همزة الوصل", "identity",
             ("HAMZAT_WASL_DELETE", "HAMZAT_WASL_INSERT", "KASR_NOUNS_HAMZAT_WASL", "KASR_VERB_HAMZAT_WASL",
              "DAM_VERB_HAMZAT_WASL", "FATH_ALL_HAMZAT_WASL"), ("canonical", "pronounced_in_wasl"), True),
    RuleInfo(R.ILTIQAA_SAKINAIN, "التقاء الساكنين", "identity",
             ("KASR_TANWEEN_ILTIQAA_SAKENAYN", "DELETE_FIRST_ILTIQAA_SAKENAYN"), ("canonical", "kept_first"), True),
    RuleInfo(R.WAQF_CHANGE, "أحكام الوقف وما يُكتب ولا يُقرأ", "identity",
             ("SKOON_MOSTATEEL_END_ADD", "TANWEEN_FATAH_FOR_HAA_TANEETH_PAUSE", "SKOON_MOSTADEER_DELETE",
              "SKOON_MOSTATEEL_MID_DELETE", "TANWEEN_FATH_MID_DELETE"), ("waqf_form", "wasl_form"), True),
    RuleInfo(R.SAKT, "السكت", "identity", (), ("sakt", "wasl"), True),
    RuleInfo(R.TASHEEL, "التسهيل", "identity", ("TASHEEL",), ("tasheel", "tahqeeq"), True),
    RuleInfo(R.IMALAH, "الإمالة", "identity", ("TASHEEL",), ("imalah", "fath"), True),
    RuleInfo(R.IBDAL, "الإبدال أو التسهيل", "identity",
             ("ILTIQAA_HAMZATAN_SECOND_MADD_YAA", "ILTIQAA_HAMZATAN_SECOND_MADD_WAW", "LAZIM_MADD"),
             ("ibdal", "tasheel", "tahqeeq"), True),
    # ---- v1.0 extended sifa rules (3) and ishmam (1)
    RuleInfo(R.TAFKHEEM, "التفخيم", "sifa", (), ("tafkheem", "tarqeeq")),
    RuleInfo(R.TARQEEQ, "الترقيق", "sifa", (), ("tarqeeq", "tafkheem")),
    RuleInfo(R.QALQALA_AKBAR, "القلقلة الأكبر", "qalqala", ("QALQALAH",), ("qalqala_akbar", "qalqala_kubra", "none")),
    RuleInfo(R.ISHMAM, "الإشمام", "none", (), (), tier_ceiling=NOT_ASSESSABLE),
)}

# a core rule may become calibrated once labelled data gives it pools; extended rules stay provisional in v1.0
CATALOG = {r: (replace(i, tier_ceiling=CALIBRATED) if r in CORE_RULES and i.tier_ceiling == PROVISIONAL else i)
           for r, i in CATALOG.items()}

# Every TajweedRuleType of quran-transcript 0.7.2 maps to at least one of our rules (izhar of identical letters and
# the iltiqaa of hamzas fold into the nearest rule); tested in test_v1_rules.py.
UPSTREAM_TYPES = (
    "NORMAL_MADD", "LAZIM_MADD", "ELEWAD_MADD", "MONFASEL_MADD", "MOTTASEL_MADD", "LEEN_MADD", "AARED_MADD",
    "SKOON_MOSTADEER_DELETE", "SKOON_MOSTATEEL_MID_DELETE", "SKOON_MOSTATEEL_END_ADD", "TANWEEN_FATH_MID_DELETE",
    "TANWEEN_FATAH_FOR_HAA_TANEETH_PAUSE", "IZHAR_NOON", "IDGHAM_GONNAH_NOON", "IQLAB_NOON", "IKHFAA_NOON",
    "IZHAR_MEEM", "IDGHAM_MEEM", "IKHFAA_MEEM", "MOSHADAD_NOON", "MOSHADAD_MEEM", "IDGHAM_KAMEL", "IZHAR",
    "TASHDEED", "KASR_TANWEEN_ILTIQAA_SAKENAYN", "DELETE_FIRST_ILTIQAA_SAKENAYN", "TASHEEL", "QALQALAH",
    "HAMZAT_WASL_DELETE", "HAMZAT_WASL_INSERT", "KASR_NOUNS_HAMZAT_WASL", "KASR_VERB_HAMZAT_WASL",
    "DAM_VERB_HAMZAT_WASL", "FATH_ALL_HAMZAT_WASL", "ILTIQAA_HAMZATAN_SECOND_MADD_YAA",
    "ILTIQAA_HAMZATAN_SECOND_MADD_WAW")


def rules_for_upstream(type_name: str) -> tuple[Rule, ...]:
    return tuple(r for r, i in CATALOG.items() if type_name in i.upstream)


PHONEME_IDENTITY_RULES = frozenset(r for r, i in CATALOG.items() if i.phoneme_identity)


def _reading(rule):
    """The registered ReadingRule for a non-core rule (or its string), else None. Core Rules never get here."""
    from .reading_rules import ReadingRule, _TABLE
    return rule if isinstance(rule, ReadingRule) else _TABLE.get(str(rule))


def info(rule) -> RuleInfo:
    """A core rule's RuleInfo; a registered ReadingRule answers for itself (same fields). Unknown raises."""
    try:
        return CATALOG[Rule(rule)]
    except ValueError:
        r = _reading(rule)
        if r is None:
            raise
        return r


def name_ar(rule) -> str:
    try:
        return CATALOG[Rule(rule)].name_ar
    except (ValueError, KeyError):
        r = _reading(rule)
        return r.name_ar if r is not None else str(rule)


def tier_ceiling(rule) -> str:
    try:
        return CATALOG[Rule(rule)].tier_ceiling
    except (ValueError, KeyError):
        r = _reading(rule)
        return r.tier_ceiling if r is not None else PROVISIONAL
