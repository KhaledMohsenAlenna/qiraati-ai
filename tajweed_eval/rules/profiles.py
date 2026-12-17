"""Riwayah and tariq profiles as data: allowed values per rule, the reader's chosen values, and constraints.
Values marked (verify) are design defaults for the reviewer to sign off, not rulings."""
from __future__ import annotations

from dataclasses import dataclass, field

from .types import Rule

PAUSE = "pause"   # second key for values that change when the slot sits at a stop


@dataclass(frozen=True)
class Profile:
    name: str
    riwayah: str
    allowed: dict                  # Rule or (Rule, PAUSE) -> frozenset of values
    expected: dict                 # same keys -> chosen value
    constraints: tuple = field(default=())   # names of cross-slot constraints the judge enforces

    def allowed_for(self, rule: Rule, at_pause: bool = False) -> frozenset:
        return self.allowed.get((rule, PAUSE) if at_pause and (rule, PAUSE) in self.allowed else rule, frozenset({True}))

    def expected_for(self, rule: Rule, at_pause: bool = False):
        return self.expected.get((rule, PAUSE) if at_pause and (rule, PAUSE) in self.expected else rule, True)


_HAFS_COMMON = {
    Rule.MADD_TABII: frozenset({2}), Rule.MADD_BADAL: frozenset({2}), Rule.MADD_IWAD: frozenset({2}),
    Rule.MADD_SILAH_SUGHRA: frozenset({2}), Rule.MADD_HARFI_TABII: frozenset({2}),
    Rule.MADD_AARED: frozenset({2, 4, 6}), Rule.MADD_LEEN: frozenset({2, 4, 6}),
    Rule.MADD_LAZIM_KALIMI_MUTHAQQAL: frozenset({6}), Rule.MADD_LAZIM_KALIMI_MUKHAFFAF: frozenset({6}),
    Rule.MADD_LAZIM_HARFI_MUTHAQQAL: frozenset({6}), Rule.MADD_LAZIM_HARFI_MUKHAFFAF: frozenset({6}),
}

HAFS_SHATIBIYYA = Profile(
    name="hafs_shatibiyya", riwayah="hafs",
    allowed={**_HAFS_COMMON,
             Rule.MADD_MONFASEL: frozenset({4, 5}), Rule.MADD_SILAH_KUBRA: frozenset({4, 5}),
             Rule.MADD_MUTTASIL: frozenset({4, 5}), (Rule.MADD_MUTTASIL, PAUSE): frozenset({4, 5, 6}),
             Rule.MADD_LEEN_HARFI: frozenset({4, 6})},                       # (verify)
    expected={Rule.MADD_TABII: 2, Rule.MADD_BADAL: 2, Rule.MADD_IWAD: 2, Rule.MADD_SILAH_SUGHRA: 2,
              Rule.MADD_HARFI_TABII: 2, Rule.MADD_MONFASEL: 4, Rule.MADD_SILAH_KUBRA: 4, Rule.MADD_MUTTASIL: 4,
              (Rule.MADD_MUTTASIL, PAUSE): 4, Rule.MADD_AARED: 4, Rule.MADD_LEEN: 4,
              Rule.MADD_LAZIM_KALIMI_MUTHAQQAL: 6, Rule.MADD_LAZIM_KALIMI_MUKHAFFAF: 6,
              Rule.MADD_LAZIM_HARFI_MUTHAQQAL: 6, Rule.MADD_LAZIM_HARFI_MUKHAFFAF: 6, Rule.MADD_LEEN_HARFI: 6},
    constraints=("leen_not_longer_than_aared", "same_length_per_rule_per_sitting"),   # (verify)
)

HAFS_TAYYIBA_QASR = Profile(   # qasr al-munfasil through Tayyiba routes: (verify) the full package with the reviewer
    name="hafs_tayyiba_qasr", riwayah="hafs",
    allowed={**HAFS_SHATIBIYYA.allowed, Rule.MADD_MONFASEL: frozenset({2}), Rule.MADD_SILAH_KUBRA: frozenset({2}),
             Rule.MADD_MUTTASIL: frozenset({4}), (Rule.MADD_MUTTASIL, PAUSE): frozenset({4, 6})},
    expected={**HAFS_SHATIBIYYA.expected, Rule.MADD_MONFASEL: 2, Rule.MADD_SILAH_KUBRA: 2},
    constraints=HAFS_SHATIBIYYA.constraints,
)

HAFS_TAYYIBA = Profile(       # Tayyiba routes of Hafs: qasr (2) of the munfasil is also valid; tawassut 4-5 remains
    name="hafs_tayyiba", riwayah="hafs",
    allowed={**HAFS_SHATIBIYYA.allowed, Rule.MADD_MONFASEL: frozenset({2, 4, 5}),
             Rule.MADD_SILAH_KUBRA: frozenset({2, 4, 5})},                  # (verify) tahrirat with the reviewer
    expected=HAFS_SHATIBIYYA.expected,
    constraints=HAFS_SHATIBIYYA.constraints,
)

WARSH_AZRAQ = Profile(        # Warsh 'an Nafi' by way of al-Azraq (Shatibiyyah); durations (verify) with a reviewer
    name="warsh_azraq", riwayah="warsh",
    allowed={**_HAFS_COMMON,
             Rule.MADD_BADAL: frozenset({2, 4, 6}),
             Rule.MADD_MONFASEL: frozenset({6}),
             Rule.MADD_MUTTASIL: frozenset({6}), (Rule.MADD_MUTTASIL, PAUSE): frozenset({6}),
             Rule.MADD_SILAH_KUBRA: frozenset({6}),
             # Leen mahmooz (where applicable) is 4/6; plain leen remains 2/4/6. The tagger currently emits one
             # MADD_LEEN rule, so the profile allows the full Warsh-safe range and expects tawassut (4).
             Rule.MADD_LEEN: frozenset({2, 4, 6}),
             Rule.MADD_LEEN_HARFI: frozenset({4, 6})},
    expected={Rule.MADD_TABII: 2, Rule.MADD_BADAL: 4, Rule.MADD_IWAD: 2, Rule.MADD_SILAH_SUGHRA: 2,
              Rule.MADD_HARFI_TABII: 2, Rule.MADD_MONFASEL: 6, Rule.MADD_SILAH_KUBRA: 6, Rule.MADD_MUTTASIL: 6,
              (Rule.MADD_MUTTASIL, PAUSE): 6, Rule.MADD_AARED: 4, Rule.MADD_LEEN: 4,
              Rule.MADD_LAZIM_KALIMI_MUTHAQQAL: 6, Rule.MADD_LAZIM_KALIMI_MUKHAFFAF: 6,
              Rule.MADD_LAZIM_HARFI_MUTHAQQAL: 6, Rule.MADD_LAZIM_HARFI_MUKHAFFAF: 6, Rule.MADD_LEEN_HARFI: 4},
    constraints=("same_length_per_rule_per_sitting",),   # (verify): Warsh ishba constraints with the reviewer
)

PROFILES = {p.name: p for p in (HAFS_SHATIBIYYA, HAFS_TAYYIBA_QASR, HAFS_TAYYIBA, WARSH_AZRAQ)}
PROFILES.update({"hafs_shatibiyyah": HAFS_SHATIBIYYA, "hafs_tayyibah": HAFS_TAYYIBA})   # spelling aliases
