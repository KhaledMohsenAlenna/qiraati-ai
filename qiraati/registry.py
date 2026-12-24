"""Qira'at & tariq registry: one ReadingSpec per (riwayah, tariq), with its profile, judge artifact, maturity and
per-rule calibration status. Everything product-side (calibration, CLI, API routes, UI pickers) asks this registry;
nothing infers a reading from a string prefix or falls back to Hafs.

Maturity of a reading (and default status of its rules):
    calibrated / partial / uncalibrated_drill_only   assessable, see qiraati.schema for what each allows
    planned                                          listed for the roadmap; no profile, no judge, not assessable

Invariants (checked at import, see `check_registry`): unique names and aliases; every core Profile is registered;
judge.json belongs to Hafs only; a planned reading has neither profile nor judge; statuses are valid."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from types import MappingProxyType

from tajweed_eval.rules import HAFS_SHATIBIYYA, HAFS_TAYYIBA, HAFS_TAYYIBA_QASR, PROFILES, WARSH_AZRAQ, Profile
from tajweed_eval.rules.catalog import CALIBRATED, tier_ceiling

from .readings.shuba_shatibiyya.rules import SHUBA_SHATIBIYYA
from .schema import STATUSES

HAFS_JUDGE = "judge.json"


def judge_filename(riwayah: str, tariq: str, version: int = 1) -> str:
    """Naming convention for readings calibrated from now on (Hafs and Warsh keep their existing names)."""
    return f"judge_{riwayah}_{tariq}_v{version}.json"


def _norm(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class ReadingSpec:
    name: str                                  # canonical profile name, e.g. "warsh_azraq"
    riwayah: str                               # "hafs", "warsh", "qalun", ...
    tariq: str                                 # "shatibiyya", "azraq", "tayyiba", "durra", ...
    qari: str                                  # Arabic: نافع، عاصم، ...
    rawi: str                                  # Arabic: ورش، حفص، ...
    maturity: str
    profile: Profile | None = None
    judge_artifact: str | None = None
    aliases: tuple = ()
    rule_status: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))
    default_status: str | None = None          # status of rules not listed in rule_status (None: by catalog ceiling)
    plugin: str | None = None                  # module that registers this reading's tagger / phonetizer / rules
    notes: str = ""

    @property
    def assessable(self) -> bool:
        return self.maturity != "planned" and self.profile is not None

    def status_of(self, rule) -> str:
        """Calibration status of one rule (a Rule, ReadingRule or their string) in this reading."""
        if not self.assessable:
            raise KeyError(f"{self.name} is planned: its rules have no status yet")
        key = getattr(rule, "value", str(rule))
        if key in self.rule_status:
            return self.rule_status[key]
        if self.default_status is not None:
            return self.default_status
        # Hafs: the catalog ceiling. Core rules have adult conformal pools only (children get adult thresholds at a
        # robust level, never red), hence partial; extended rules were never calibrated.
        return "partial" if tier_ceiling(key) == CALIBRATED else "uncalibrated_drill_only"


_PLANNED = (  # (name, riwayah, tariq, qari, rawi): the Ten via ash-Shatibiyya (seven) and ad-Durra (three)
    ("qalun_shatibiyya", "qalun", "shatibiyya", "نافع", "قالون"),
    ("bazzi_shatibiyya", "bazzi", "shatibiyya", "ابن كثير", "البزي"),
    ("qunbul_shatibiyya", "qunbul", "shatibiyya", "ابن كثير", "قنبل"),
    ("duri_abi_amr_shatibiyya", "duri_abi_amr", "shatibiyya", "أبو عمرو", "الدوري"),
    ("susi_shatibiyya", "susi", "shatibiyya", "أبو عمرو", "السوسي"),
    ("hisham_shatibiyya", "hisham", "shatibiyya", "ابن عامر", "هشام"),
    ("ibn_dhakwan_shatibiyya", "ibn_dhakwan", "shatibiyya", "ابن عامر", "ابن ذكوان"),
    ("khalaf_an_hamza_shatibiyya", "khalaf_an_hamza", "shatibiyya", "حمزة", "خلف"),
    ("khallad_shatibiyya", "khallad", "shatibiyya", "حمزة", "خلاد"),
    ("abu_al_harith_shatibiyya", "abu_al_harith", "shatibiyya", "الكسائي", "أبو الحارث"),
    ("duri_al_kisai_shatibiyya", "duri_al_kisai", "shatibiyya", "الكسائي", "الدوري"),
    ("ibn_wardan_durra", "ibn_wardan", "durra", "أبو جعفر", "ابن وردان"),
    ("ibn_jammaz_durra", "ibn_jammaz", "durra", "أبو جعفر", "ابن جماز"),
    ("ruways_durra", "ruways", "durra", "يعقوب", "رويس"),
    ("rawh_durra", "rawh", "durra", "يعقوب", "روح"),
    ("ishaq_durra", "ishaq", "durra", "خلف العاشر", "إسحاق"),
    ("idris_durra", "idris", "durra", "خلف العاشر", "إدريس"),
)

_SPECS = (
    ReadingSpec("hafs_shatibiyya", "hafs", "shatibiyya", "عاصم", "حفص", "partial", HAFS_SHATIBIYYA, HAFS_JUDGE,
                aliases=("hafs_shatibiyyah",), notes="Stage 3 on qdat_bench 5:109; frozen as baselines/hafs_v1"),
    ReadingSpec("hafs_tayyiba", "hafs", "tayyiba", "عاصم", "حفص", "partial", HAFS_TAYYIBA, HAFS_JUDGE,
                aliases=("hafs_tayyibah",), notes="shares the Hafs judge; only allowed values differ"),
    ReadingSpec("hafs_tayyiba_qasr", "hafs", "tayyiba", "عاصم", "حفص", "partial", HAFS_TAYYIBA_QASR, HAFS_JUDGE,
                notes="qasr al-munfasil; shares the Hafs judge"),
    ReadingSpec("warsh_azraq", "warsh", "azraq", "نافع", "ورش", "uncalibrated_drill_only", WARSH_AZRAQ,
                "judge_warsh_v1.json", default_status="uncalibrated_drill_only", plugin="qiraati.readings.warsh_azraq",
                notes="profile values marked (verify) await reviewer sign-off; no Warsh judge calibrated yet"),
    ReadingSpec("shuba_shatibiyya", "shuba", "shatibiyya", "عاصم", "شعبة", "uncalibrated_drill_only",
                SHUBA_SHATIBIYYA, judge_filename("shuba", "shatibiyya"), aliases=("shubah", "shuba"),
                default_status="uncalibrated_drill_only", plugin="qiraati.readings.shuba_shatibiyya",
                notes="Hafs text + farsh table (verify) + idraj; no Shu'bah judge calibrated yet"),
    *(ReadingSpec(n, r, t, q, w, "planned") for n, r, t, q, w in _PLANNED),
)

READINGS: MappingProxyType = MappingProxyType({s.name: s for s in _SPECS})
_ALIASES = {_norm(a): s.name for s in _SPECS for a in (s.name, *s.aliases)}


def check_registry(specs=_SPECS) -> list[str]:
    problems, seen = [], {}
    for s in specs:
        for a in (s.name, *s.aliases):
            k = _norm(a)
            if k in seen and seen[k] != s.name:
                problems.append(f"alias {a!r} used by {seen[k]} and {s.name}")
            seen[k] = s.name
        if s.maturity not in STATUSES:
            problems.append(f"{s.name}: maturity {s.maturity!r}")
        if s.maturity == "planned":
            if s.profile is not None or s.judge_artifact is not None or s.plugin is not None:
                problems.append(f"{s.name}: a planned reading has no profile, judge or plugin")
        else:
            if s.profile is None or s.profile.name != s.name or s.profile.riwayah != s.riwayah:
                problems.append(f"{s.name}: profile must exist and match name and riwayah")
            if not s.judge_artifact:
                problems.append(f"{s.name}: an assessable reading needs a judge artifact name")
        if s.judge_artifact == HAFS_JUDGE and s.riwayah != "hafs":
            problems.append(f"{s.name}: {HAFS_JUDGE} is reserved for Hafs")
        bad = [v for v in (*s.rule_status.values(), s.default_status) if v is not None
               and (v not in STATUSES or v == "planned")]
        if bad:
            problems.append(f"{s.name}: invalid rule statuses {bad}")
    other = {}
    for s in specs:
        if s.judge_artifact and s.judge_artifact != HAFS_JUDGE:
            if other.setdefault(s.judge_artifact, s.riwayah) != s.riwayah:
                problems.append(f"{s.judge_artifact} shared across riwayat")
    registered = {s.profile.name for s in specs if s.profile is not None}
    missing = {p.name for p in PROFILES.values()} - registered
    if missing:
        problems.append(f"core profiles missing from the registry: {sorted(missing)}")
    return problems


_problems = check_registry()
if _problems:                                                   # pragma: no cover - a broken table must not import
    raise RuntimeError("qiraati registry is inconsistent:\n  " + "\n  ".join(_problems))


def get(name) -> ReadingSpec:
    """The spec for a canonical name, an alias (any case, '-' or '_') or a core Profile. Unknown names raise."""
    if isinstance(name, Profile):
        name = name.name
    key = _ALIASES.get(_norm(name))
    if key is None:
        raise KeyError(f"unknown recitation profile {name!r}; known: {sorted(READINGS)}")
    return READINGS[key]


def canonical_name(name) -> str:
    return get(name).name


def judge_artifact(name) -> str:
    s = get(name)
    if not s.judge_artifact:
        raise LookupError(f"{s.name} is {s.maturity}: no judge artifact is defined for it")
    return s.judge_artifact


def assessable() -> tuple[ReadingSpec, ...]:
    return tuple(s for s in _SPECS if s.assessable)


def planned() -> tuple[ReadingSpec, ...]:
    return tuple(s for s in _SPECS if s.maturity == "planned")


def by_riwayah(riwayah: str) -> tuple[ReadingSpec, ...]:
    return tuple(s for s in _SPECS if s.riwayah == _norm(riwayah))


def load_plugin(name) -> ReadingSpec:
    """Import the reading's plugin module (which registers its tagger / phonetizer / reading rules); a no-op for Hafs
    and for readings whose plugin is not written yet."""
    s = get(name)
    if s.plugin:
        importlib.import_module(s.plugin)
    return s


__all__ = ["HAFS_JUDGE", "READINGS", "ReadingSpec", "assessable", "by_riwayah", "canonical_name", "check_registry",
           "get", "judge_artifact", "judge_filename", "load_plugin", "planned"]
